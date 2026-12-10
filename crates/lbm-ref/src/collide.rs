//! The collision operator: sections 3 to 6.1 of `docs/spec/collision.md`.
//!
//! The code follows the spec line by line. Two details are fixed here because the spec leaves
//! them open:
//!
//! * The raw moments of section 3 are summed per weight class in the order corners, edges,
//!   faces, rest, each class in increasing direction number, and the class sums are added in
//!   that same order. (The sums of section 6.1 have their order fixed by the spec: increasing
//!   direction number.)
//! * Products with the integer factors 2, 3, 4, 9, 16 are applied to the small operand, so
//!   every intermediate value stays below 4 in magnitude for densities in (0.75, 1.33) and
//!   relaxation rates up to 2. That lets a fixed-point type with 61 fractional bits run the
//!   same code.

use lbm_core::{C, Q};

use crate::force::CellForce;
use crate::gradient::{Gradients, wale};
use crate::lattice::{LINES, Lattice, mi};
use crate::real::Real;

/// Parameters of the operator (section 2 of the spec).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params<R> {
    /// Molecular kinematic viscosity in lattice units.
    pub nu: R,
    /// Bulk-to-shear viscosity ratio `r_zeta = zeta / nu`, a property of the fluid (about
    /// 0.6 for air). It has no default.
    pub bulk_ratio: R,
    /// Bulk relaxation rate. When set it replaces the value derived from `bulk_ratio`.
    pub omega2: Option<R>,
    /// Blend factor `sigma` between the kinetic and the finite-difference non-equilibrium
    /// stress, in `0..=1`.
    pub sigma: R,
    /// WALE constant `C_w`. Zero switches the subgrid model off.
    pub c_wale: R,
    /// Galilean correction of section 4.4. It is always on in production; the required
    /// check of that section compares against the operator without it.
    pub galilean_correction: bool,
    /// Lattice defect terms of the finite-difference stress (second line of `N^FD_aa` in
    /// section 4.3). Always on in production; the required check of that section compares
    /// against the operator without them. As in `tools/check_collision_spec.py`, the terms
    /// are also dropped when `galilean_correction` is off.
    pub fd_defect: bool,
    /// Not in the spec, off by default; kept for the comparison in
    /// `docs/reports/fixedpoint.md`. Closes each pass of the inverse transform on one line,
    /// where `f(+1) - f(-1)` becomes what the other lines leave of the momentum. This was
    /// section 6.1 until 2026-12-06; on a sound wave over a uniform flow it moves the
    /// rounding error of the transverse passes into the momentum along the wave.
    pub momentum_closure: bool,
    /// Not in the spec, off by default; kept for the same comparison. The rest value of every
    /// line is `m0 - f(+1) - f(-1)` instead of the formula of section 6. In exact arithmetic
    /// it changes nothing; in rounded arithmetic each line then returns the sum it was given
    /// to within the rounding of that sum.
    pub rest_from_sum: bool,
    /// Correction after the collision (section 6.1): what the collision changed adds up to
    /// no mass and to the momentum `rho a`. Always on in production; the conservation check
    /// of section 6 runs without it, and in exact arithmetic it changes nothing.
    pub post_correction: bool,
}

impl<R: Real> Params<R> {
    /// Viscosity `nu` and bulk ratio `r_zeta` with the defaults of the spec for the rest:
    /// `sigma = 0.98`, `C_w = 0.325`.
    pub fn new(nu: f64, bulk_ratio: f64) -> Self {
        Params {
            nu: R::from_f64(nu),
            bulk_ratio: R::from_f64(bulk_ratio),
            omega2: None,
            sigma: R::from_f64(0.98),
            c_wale: R::from_f64(0.325),
            galilean_correction: true,
            fd_defect: true,
            momentum_closure: false,
            rest_from_sum: false,
            post_correction: true,
        }
    }

    /// No subgrid model and no gradient blending: the plain cumulant operator.
    pub fn plain(nu: f64, bulk_ratio: f64) -> Self {
        Params {
            sigma: R::one(),
            c_wale: R::zero(),
            ..Self::new(nu, bulk_ratio)
        }
    }

    /// The same parameters in another number type, converted through double-double.
    pub fn convert<S: Real>(&self) -> Params<S> {
        let c = |v: R| S::from_dd(v.to_dd());
        Params {
            nu: c(self.nu),
            bulk_ratio: c(self.bulk_ratio),
            omega2: self.omega2.map(c),
            sigma: c(self.sigma),
            c_wale: c(self.c_wale),
            galilean_correction: self.galilean_correction,
            fd_defect: self.fd_defect,
            momentum_closure: self.momentum_closure,
            rest_from_sum: self.rest_from_sum,
            post_correction: self.post_correction,
        }
    }
}

/// Result of one collision.
#[derive(Clone, Copy, Debug)]
pub struct Collision<R> {
    /// Post-collision deviations.
    pub f: [R; Q],
    /// Density deviation.
    pub drho: R,
    /// The collision velocity `u = kick(w)` (`docs/spec/force.md` 2.1), what M holds.
    pub u: [R; 3],
    /// Post-collision central-moment deviations `m*`, indexed by [`mi`].
    pub moments: [R; Q],
    /// Shear relaxation rate used.
    pub omega1: R,
    /// Bulk relaxation rate used.
    pub omega2: R,
    /// Subgrid viscosity used.
    pub nu_t: R,
}

const fn class_members<const N: usize>(nonzero: usize) -> [usize; N] {
    let mut out = [0usize; N];
    let mut n = 0;
    let mut q = 0;
    while q < Q {
        let k = (C[q][0] != 0) as usize + (C[q][1] != 0) as usize + (C[q][2] != 0) as usize;
        if k == nonzero {
            out[n] = q;
            n += 1;
        }
        q += 1;
    }
    assert!(n == N);
    out
}

const CORNERS: [usize; 8] = class_members(3);
const EDGES: [usize; 12] = class_members(2);
const FACES: [usize; 6] = class_members(1);
const REST: [usize; 1] = class_members(0);

/// `sum_q coef(q) * f[q]` with `coef` in {-1, 0, 1}, summed per weight class so that terms of
/// similar size are added first.
fn class_sum<R: Real>(f: &[R; Q], coef: impl Fn(usize) -> i32) -> R {
    let mut total = R::zero();
    for class in [&CORNERS[..], &EDGES[..], &FACES[..], &REST[..]] {
        let mut s = R::zero();
        for &q in class {
            match coef(q) {
                1 => s = s + f[q],
                -1 => s = s - f[q],
                _ => {}
            }
        }
        total = total + s;
    }
    total
}

/// The raw moments of section 3.
#[derive(Clone, Copy, Debug)]
pub struct RawMoments<R> {
    /// Zeroth moment: `sum f`.
    pub m0: R,
    /// First moments `j`.
    pub j: [R; 3],
    /// Second moments in the order xx, yy, zz, xy, xz, yz.
    pub p: [R; 6],
}

/// Zeroth and first raw moments.
pub fn mass_and_momentum<R: Real>(f: &[R; Q]) -> (R, [R; 3]) {
    let m0 = class_sum(f, |_| 1);
    let j = [0, 1, 2].map(|a| class_sum(f, |q| C[q][a]));
    (m0, j)
}

/// Raw moments up to second order.
pub fn raw_moments<R: Real>(f: &[R; Q]) -> RawMoments<R> {
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
    let (m0, j) = mass_and_momentum(f);
    let p = PAIRS.map(|(a, b)| class_sum(f, |q| C[q][a] * C[q][b]));
    RawMoments { m0, j, p }
}

/// `w = j / rho` and `u = kick(w)` (`docs/spec/force.md` 2.4).
fn velocity<R: Real>(j: &[R; 3], rho: R, force: &CellForce<R>) -> ([R; 3], [R; 3]) {
    let w = [0, 1, 2].map(|a| j[a] / rho);
    (w, force.kick(&w))
}

/// Density deviation and velocity `u` of a cell, as stored by the macroscopic pass. This is
/// the same arithmetic as inside [`collide`], so both give identical bits.
pub fn macroscopic<R: Real>(df: &[R; Q], force: &CellForce<R>) -> (R, [R; 3]) {
    let (drho, _, u) = macroscopic_w(df, force);
    (drho, u)
}

/// [`macroscopic`] with the stored velocity `w = j / rho`: `(drho, w, u)`.
pub fn macroscopic_w<R: Real>(df: &[R; Q], force: &CellForce<R>) -> (R, [R; 3], [R; 3]) {
    let (drho, j) = mass_and_momentum(df);
    let rho = R::one() + drho;
    let (w, u) = velocity(&j, rho, force);
    (drho, w, u)
}

/// Forward transform of one line: populations of velocity -1, 0, +1 to central moments of
/// order 0, 1, 2 (section 6).
fn forward_line<R: Real>(fm: R, f0: R, fp: R, u: R, k: R) -> [R; 3] {
    let s = fm + fp;
    let d = fp - fm;
    let m0 = s + f0;
    let m1 = d - u * (m0 + k);
    let m2 = s - u.mul_int(2) * d + u * u * (m0 + k);
    [m0, m1, m2]
}

/// Inverse transform of one line (section 6). With `rest_from_sum` the rest value is what
/// the other two leave of `m0` (see [`Params::rest_from_sum`]).
fn inverse_line<R: Real>(m0: R, m1: R, m2: R, u: R, k: R, rest_from_sum: bool) -> [R; 3] {
    let one = R::one();
    let two_u = u.mul_int(2);
    let fm = ((m0 + k) * (u * u - u) + m1 * (two_u - one) + m2).half();
    let fp = ((m0 + k) * (u * u + u) + m1 * (two_u + one) + m2).half();
    let f0 = if rest_from_sum {
        m0 - fp - fm
    } else {
        m0 * (one - u * u) - two_u * m1 - m2 - k * u * u
    };
    [fm, f0, fp]
}

/// Forward transform of all 27 values: deviations to central-moment deviations about `u`.
/// Used for checks only; the operator itself never needs it.
pub fn forward<R: Real>(lat: &Lattice<R>, df: &[R; Q], u: &[R; 3]) -> [R; Q] {
    let mut m = *df;
    for axis in [2, 1, 0] {
        for (line, idx) in LINES[axis].iter().enumerate() {
            let out = forward_line(m[idx[0]], m[idx[1]], m[idx[2]], u[axis], lat.k[axis][line]);
            m[idx[0]] = out[0];
            m[idx[1]] = out[1];
            m[idx[2]] = out[2];
        }
    }
    m
}

/// Number of lines, counted from line 0, that carry the momentum of an axis out of its pass:
/// those of order 0 in the axes still to be transformed.
pub const CARRY: [usize; 3] = [1, 3, 9];

/// The line of each pass that [`Params::momentum_closure`] and the integer kernels close.
pub const CLOSE: [usize; 3] = [0, 1, 4];

/// The rest direction, which takes the mass residual of section 6.1.
pub const REST_DIR: usize = 13;

/// The directions `+e` and `-e` of each axis, which take the momentum residual of section
/// 6.1.
pub const AXIS_PAIR: [(usize, usize); 3] = [(14, 12), (16, 10), (22, 4)];

/// Correction after the collision (section 6.1).
///
/// * `df`: the deviations before the collision.
/// * `out`: the result of the inverse transform of section 6.
/// * `rho`: the density of the cell, `k`: the kick `u - w` of the body force
///   (`docs/spec/force.md` 2.2).
///
/// The change `out - df` gets its sum removed on the rest direction and the difference
/// between its first moment and `rho k` removed antisymmetrically on the two axis directions
/// of each axis, which leaves every second moment as it was. Both residuals are sums in
/// increasing direction number, and both come from the uncorrected change: an axis direction
/// has no component along another axis.
pub fn post_correction<R: Real>(df: &[R; Q], out: &[R; Q], rho: R, k: &[R; 3]) -> [R; Q] {
    let mut d = [R::zero(); Q];
    for q in 0..Q {
        d[q] = out[q] - df[q];
    }
    let mut r0 = d[0];
    for &dq in &d[1..] {
        r0 = r0 + dq;
    }
    for (axis, &(plus, minus)) in AXIS_PAIR.iter().enumerate() {
        let mut r: Option<R> = None;
        for q in 0..Q {
            let c = C[q][axis];
            if c == 0 {
                continue;
            }
            r = Some(match (r, c > 0) {
                (None, true) => d[q],
                (None, false) => -d[q],
                (Some(r), true) => r + d[q],
                (Some(r), false) => r - d[q],
            });
        }
        let r = r.unwrap_or_default() - rho * k[axis];
        d[plus] = d[plus] - r.half();
        d[minus] = d[minus] + r.half();
    }
    d[REST_DIR] = d[REST_DIR] - r0;
    let mut f = [R::zero(); Q];
    for q in 0..Q {
        f[q] = df[q] + d[q];
    }
    f
}

/// Inverse transform of section 6: central-moment deviations about `u` to deviations.
///
/// `mom` is not part of the spec. With it, the momentum the passes have to return, each pass
/// is closed on one line as [`Params::momentum_closure`] describes.
pub fn backward<R: Real>(lat: &Lattice<R>, m: &[R; Q], u: &[R; 3], mom: Option<&[R; 3]>) -> [R; Q] {
    backward_with(m, u, |axis, line| lat.k[axis][line], mom, false)
}

fn backward_with<R: Real>(
    m: &[R; Q],
    u: &[R; 3],
    k: impl Fn(usize, usize) -> R,
    mom: Option<&[R; 3]>,
    rest_from_sum: bool,
) -> [R; Q] {
    let mut f = *m;
    for axis in [0, 1, 2] {
        let ua = u[axis];
        for (line, idx) in LINES[axis].iter().enumerate() {
            if mom.is_some() && line == CLOSE[axis] {
                continue;
            }
            let out = inverse_line(
                f[idx[0]],
                f[idx[1]],
                f[idx[2]],
                ua,
                k(axis, line),
                rest_from_sum,
            );
            f[idx[0]] = out[0];
            f[idx[1]] = out[1];
            f[idx[2]] = out[2];
        }
        if let Some(mom) = mom {
            let mut d = mom[axis];
            for (line, idx) in LINES[axis].iter().enumerate().take(CARRY[axis]) {
                if line != CLOSE[axis] {
                    d = d - (f[idx[2]] - f[idx[0]]);
                }
            }
            let idx = LINES[axis][CLOSE[axis]];
            let (m0, m1, m2) = (f[idx[0]], f[idx[1]], f[idx[2]]);
            let s = (m0 + k(axis, CLOSE[axis])) * ua * ua + ua.mul_int(2) * m1 + m2;
            let (fm, fp) = ((s - d).half(), (s + d).half());
            f[idx[0]] = fm;
            f[idx[1]] = if rest_from_sum { m0 - fp - fm } else { m0 - s };
            f[idx[2]] = fp;
        }
    }
    f
}

/// Momentum after the collision, `J = j + rho k` (`k` the kick), when the closure experiment
/// is on.
fn closing_momentum<R: Real>(par: &Params<R>, j: &[R; 3], rho: R, k: &[R; 3]) -> Option<[R; 3]> {
    par.momentum_closure
        .then(|| [0, 1, 2].map(|a| j[a] + rho * k[a]))
}

/// Equilibrium distribution for density `rho` and velocity `u`, as a deviation from the
/// weights: the product of the one-dimensional equilibria.
pub fn equilibrium<R: Real>(lat: &Lattice<R>, rho: R, u: &[R; 3]) -> [R; Q] {
    let phi = u.map(|v| {
        [
            (v * v - v + lat.third).half(),
            lat.two_thirds - v * v,
            (v * v + v + lat.third).half(),
        ]
    });
    let mut f = [R::zero(); Q];
    for (q, fq) in f.iter_mut().enumerate() {
        let c = C[q];
        *fq = rho
            * phi[0][(c[0] + 1) as usize]
            * phi[1][(c[1] + 1) as usize]
            * phi[2][(c[2] + 1) as usize]
            - lat.w[q];
    }
    f
}

/// Output of the second-moment relaxation shared by both forms of the operator.
struct Relaxed<R> {
    /// `N*` in the order xx, yy, zz, xy, xz, yz.
    n: [R; 6],
    omega1: R,
    omega2: R,
    nu_t: R,
}

/// Sections 4.2 to 4.4: relaxation rates, blending with the finite-difference stress,
/// relaxation and Galilean correction of the non-equilibrium second moments `n`.
fn relax_second_moments<R: Real>(
    lat: &Lattice<R>,
    n: [R; 6],
    rho: R,
    u: &[R; 3],
    grad: Option<&Gradients<R>>,
    par: &Params<R>,
) -> Relaxed<R> {
    let one = R::one();
    let third = lat.third;
    let [mut nxx, mut nyy, mut nzz, mut nxy, mut nxz, mut nyz] = n;
    let (ux2, uy2, uz2) = (u[0] * u[0], u[1] * u[1], u[2] * u[2]);

    // 4.2 relaxation rates
    let nu_t = match grad {
        Some(g) if par.c_wale != R::zero() => wale(&g.u, par.c_wale),
        _ => R::zero(),
    };
    let nu_eff = par.nu + nu_t;
    let omega1 = one / (nu_eff.mul_int(3) + lat.half);
    let omega2 = match par.omega2 {
        Some(w) => w,
        None => {
            let zeta = par.bulk_ratio * nu_eff;
            one / (zeta.mul_int(9).half() + lat.half)
        }
    };

    // 4.3 finite-difference stress and blending
    if let Some(grad) = grad {
        let g = &grad.u;
        let tr = g[0][0] + g[1][1] + g[2][2];
        let cs = -(rho / omega1 * third); // -rho / (3 omega1)
        let cd = cs.mul_int(2); // -2 rho / (3 omega1)
        let cb = -(rho / omega2 * lat.two_ninths) * tr; // -(2 rho / (9 omega2)) trG
        let fxy = cs * (g[0][1] + g[1][0]);
        let fxz = cs * (g[0][2] + g[2][0]);
        let fyz = cs * (g[1][2] + g[2][1]);
        let mut fxx = cd * (g[0][0] - tr * third) + cb;
        let mut fyy = cd * (g[1][1] - tr * third) + cb;
        let mut fzz = cd * (g[2][2] - tr * third) + cb;
        if par.galilean_correction && par.fd_defect {
            // Lattice defect terms. Velocity-gradient part: (3 rho / 2) u_a^2 G[a][a].
            fxx = fxx + (rho * ux2 * g[0][0]).mul_int(3).half();
            fyy = fyy + (rho * uy2 * g[1][1]).mul_int(3).half();
            fzz = fzz + (rho * uz2 * g[2][2]).mul_int(3).half();
            // Density-gradient part: R_a = u_a^3 grho[a], its deviatoric part divided by
            // omega1 and its mean by omega2.
            let rx = ux2 * u[0] * grad.rho[0];
            let ry = uy2 * u[1] * grad.rho[1];
            let rz = uz2 * u[2] * grad.rho[2];
            let rm = (rx + ry + rz) * third;
            fxx = fxx + (rx - rm) / omega1 + rm / omega2;
            fyy = fyy + (ry - rm) / omega1 + rm / omega2;
            fzz = fzz + (rz - rm) / omega1 + rm / omega2;
        }
        let s = par.sigma;
        let t = one - s;
        nxx = s * nxx + t * fxx;
        nyy = s * nyy + t * fyy;
        nzz = s * nzz + t * fzz;
        nxy = s * nxy + t * fxy;
        nxz = s * nxz + t * fxz;
        nyz = s * nyz + t * fyz;
    }

    // 4.4 relaxation and Galilean correction
    let a = nxx - nyy;
    let b = nxx - nzz;
    let t = nxx + nyy + nzz;
    let h1 = (omega1 / rho).half(); // omega1 / (2 rho)
    let h2 = (omega2 / rho).half(); // omega2 / (2 rho)
    let dx = -(h1 * (a + b)) - h2 * t;
    let dy = dx + (h1 * a).mul_int(3);
    let dz = dx + (h1 * b).mul_int(3);
    let mut a_star = (one - omega1) * a;
    let mut b_star = (one - omega1) * b;
    let mut t_star = (one - omega2) * t;
    if par.galilean_correction {
        let g1 = rho * (one - omega1.half()); // rho (1 - omega1 / 2)
        let g2 = rho * (one - omega2.half());
        a_star = a_star - (g1 * (ux2 * dx - uy2 * dy)).mul_int(3);
        b_star = b_star - (g1 * (ux2 * dx - uz2 * dz)).mul_int(3);
        t_star = t_star - (g2 * (ux2 * dx + uy2 * dy + uz2 * dz)).mul_int(3);
    }
    let n = [
        (a_star + b_star + t_star) * third,
        (t_star - a_star.mul_int(2) + b_star) * third,
        (t_star + a_star - b_star.mul_int(2)) * third,
        (one - omega1) * nxy,
        (one - omega1) * nxz,
        (one - omega1) * nyz,
    ];
    Relaxed {
        n,
        omega1,
        omega2,
        nu_t,
    }
}

/// One collision.
///
/// * `df`: pre-collision deviations `f - w`.
/// * `grad`: velocity gradient and density gradient of section 7, or `None` when they are
///   not available (`has_grad` false in the spec).
/// * `force`: the body force of the cell (`docs/spec/force.md` 2.2): the second moments are
///   taken about the stored velocity `w`, everything after them about `u = kick(w)`, and the
///   post-collision first central moments are `-(j - rho w)`, zero but for rounding (the bits
///   of before without a force).
pub fn collide<R: Real>(
    lat: &Lattice<R>,
    df: &[R; Q],
    grad: Option<&Gradients<R>>,
    force: &CellForce<R>,
    par: &Params<R>,
) -> Collision<R> {
    let third = lat.third;
    let ninth = lat.ninth;

    // 3. moments before collision
    let RawMoments {
        m0: drho,
        j,
        p: [pxx, pyy, pzz, pxy, pxz, pyz],
    } = raw_moments(df);
    let rho = R::one() + drho;
    let (w, u) = velocity(&j, rho, force);
    let kick = [0, 1, 2].map(|a| u[a] - w[a]);
    let diag = |p: R, a: usize| p - w[a].mul_int(2) * j[a] + rho * w[a] * w[a];
    let off = |p: R, a: usize, b: usize| p - w[a] * j[b] - w[b] * j[a] + rho * w[a] * w[b];
    let (mxx, myy, mzz) = (diag(pxx, 0), diag(pyy, 1), diag(pzz, 2));
    let (mxy, mxz, myz) = (off(pxy, 0, 1), off(pxz, 0, 2), off(pyz, 1, 2));
    let k1 = [0, 1, 2].map(|a| j[a] - rho * w[a]);

    // 4.1 non-equilibrium part
    let n = [
        mxx - drho * third,
        myy - drho * third,
        mzz - drho * third,
        mxy,
        mxz,
        myz,
    ];

    // 4.2 to 4.4
    let Relaxed {
        n: [nxx, nyy, nzz, nxy, nxz, nyz],
        omega1,
        omega2,
        nu_t,
    } = relax_second_moments(lat, n, rho, &u, grad, par);

    // 4.5 post-collision second moments
    let a = nxx + drho * third;
    let b = nyy + drho * third;
    let c = nzz + drho * third;
    let (p, q, r) = (nxy, nxz, nyz);

    // 5. post-collision moments of every order
    let mut m = [R::zero(); Q];
    m[mi(0, 0, 0)] = drho;
    m[mi(1, 0, 0)] = -k1[0];
    m[mi(0, 1, 0)] = -k1[1];
    m[mi(0, 0, 1)] = -k1[2];
    m[mi(2, 0, 0)] = a;
    m[mi(0, 2, 0)] = b;
    m[mi(0, 0, 2)] = c;
    m[mi(1, 1, 0)] = p;
    m[mi(1, 0, 1)] = q;
    m[mi(0, 1, 1)] = r;
    let a2 = (a * b + (p * p).mul_int(2) + (a + b) * third - drho * ninth) / rho;
    let b2 = (a * c + (q * q).mul_int(2) + (a + c) * third - drho * ninth) / rho;
    let c2 = (b * c + (r * r).mul_int(2) + (b + c) * third - drho * ninth) / rho;
    let d1 = ((a + third) * r + (p * q).mul_int(2)) / rho;
    let d2 = ((b + third) * q + (p * r).mul_int(2)) / rho;
    let d3 = ((c + third) * p + (q * r).mul_int(2)) / rho;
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
        + (r * d1 + q * d2 + p * d3).mul_int(4))
        / rho;
    let t2 = ((p * q * r).mul_int(16)
        + (q * q * b + r * r * a + p * p * c).mul_int(4)
        + lat.four_thirds * (p * p + q * q + r * r)
        + (a * b * c).mul_int(2)
        + lat.two_thirds * (a * b + b * c + c * a)
        + lat.two_ninths * (a + b + c))
        / (rho * rho);
    let t3 = (drho - drho * drho) * lat.one_27th / (rho * rho);
    m[mi(2, 2, 2)] = t1 - t2 + t3;

    // 6. inverse transform
    let mom = closing_momentum(par, &j, rho, &kick);
    let mut f = backward_with(
        &m,
        &u,
        |axis, line| lat.k[axis][line],
        mom.as_ref(),
        par.rest_from_sum,
    );
    // 6.1 correction after the collision
    if par.post_correction {
        f = post_correction(df, &f, rho, &kick);
    }
    Collision {
        f,
        drho,
        u,
        moments: m,
        omega1,
        omega2,
        nu_t,
    }
}

/// Result of [`collide_full`].
#[derive(Clone, Copy, Debug)]
pub struct CollisionFull<R> {
    /// Post-collision populations.
    pub f: [R; Q],
    /// Density.
    pub rho: R,
    /// Velocity.
    pub u: [R; 3],
    /// Post-collision full central moments `kappa*`, indexed by [`mi`].
    pub moments: [R; Q],
}

/// Density and velocity from full populations, with the arithmetic of [`collide_full`].
pub fn macroscopic_full<R: Real>(f: &[R; Q], force: &CellForce<R>) -> (R, [R; 3]) {
    let (rho, j) = mass_and_momentum(f);
    (rho, velocity(&j, rho, force).1)
}

/// The same operator written for full populations `f = w + df` and full central moments
/// `kappa = m + g g g`, with the higher moments taken from the definition at the end of
/// section 5 instead of the expanded deviation formulas.
///
/// In exact arithmetic `collide_full(w + df) == w + collide(df)`. It exists to check the
/// deviation formulas against their definition, and as the "store full populations" variant
/// of the fixed-point experiment: in floating point it loses the digits that the deviation
/// form is designed to keep.
pub fn collide_full<R: Real>(
    lat: &Lattice<R>,
    f: &[R; Q],
    grad: Option<&Gradients<R>>,
    force: &CellForce<R>,
    par: &Params<R>,
) -> CollisionFull<R> {
    let third = lat.third;
    let RawMoments {
        m0: rho,
        j,
        p: [pxx, pyy, pzz, pxy, pxz, pyz],
    } = raw_moments(f);
    let (w, u) = velocity(&j, rho, force);
    let kick = [0, 1, 2].map(|a| u[a] - w[a]);
    let diag = |p: R, a: usize| p - w[a].mul_int(2) * j[a] + rho * w[a] * w[a];
    let off = |p: R, a: usize, b: usize| p - w[a] * j[b] - w[b] * j[a] + rho * w[a] * w[b];
    let (kxx, kyy, kzz) = (diag(pxx, 0), diag(pyy, 1), diag(pzz, 2));
    let (kxy, kxz, kyz) = (off(pxy, 0, 1), off(pxz, 0, 2), off(pyz, 1, 2));
    let k1 = [0, 1, 2].map(|a| j[a] - rho * w[a]);

    let n = [
        kxx - rho * third,
        kyy - rho * third,
        kzz - rho * third,
        kxy,
        kxz,
        kyz,
    ];
    let Relaxed {
        n: [nxx, nyy, nzz, nxy, nxz, nyz],
        ..
    } = relax_second_moments(lat, n, rho, &u, grad, par);

    let k200 = nxx + rho * third;
    let k020 = nyy + rho * third;
    let k002 = nzz + rho * third;
    let (k110, k101, k011) = (nxy, nxz, nyz);

    let mut m = [R::zero(); Q];
    m[mi(0, 0, 0)] = rho;
    m[mi(1, 0, 0)] = -k1[0];
    m[mi(0, 1, 0)] = -k1[1];
    m[mi(0, 0, 1)] = -k1[2];
    m[mi(2, 0, 0)] = k200;
    m[mi(0, 2, 0)] = k020;
    m[mi(0, 0, 2)] = k002;
    m[mi(1, 1, 0)] = k110;
    m[mi(1, 0, 1)] = k101;
    m[mi(0, 1, 1)] = k011;
    let k220 = (k200 * k020 + (k110 * k110).mul_int(2)) / rho;
    let k202 = (k200 * k002 + (k101 * k101).mul_int(2)) / rho;
    let k022 = (k020 * k002 + (k011 * k011).mul_int(2)) / rho;
    let k211 = (k200 * k011 + (k110 * k101).mul_int(2)) / rho;
    let k121 = (k020 * k101 + (k110 * k011).mul_int(2)) / rho;
    let k112 = (k002 * k110 + (k101 * k011).mul_int(2)) / rho;
    m[mi(2, 2, 0)] = k220;
    m[mi(2, 0, 2)] = k202;
    m[mi(0, 2, 2)] = k022;
    m[mi(2, 1, 1)] = k211;
    m[mi(1, 2, 1)] = k121;
    m[mi(1, 1, 2)] = k112;
    m[mi(2, 2, 2)] = (k200 * k022
        + k020 * k202
        + k002 * k220
        + (k011 * k211 + k101 * k121 + k110 * k112).mul_int(4))
        / rho
        - ((k110 * k101 * k011).mul_int(16)
            + (k101 * k101 * k020 + k011 * k011 * k200 + k110 * k110 * k002).mul_int(4)
            + (k200 * k020 * k002).mul_int(2))
            / (rho * rho);

    // Full moments transform with K = 0.
    let mom = closing_momentum(par, &j, rho, &kick);
    let mut out = backward_with(&m, &u, |_, _| R::zero(), mom.as_ref(), par.rest_from_sum);
    if par.post_correction {
        out = post_correction(f, &out, rho, &kick);
    }
    let f = out;
    CollisionFull {
        f,
        rho,
        u,
        moments: m,
    }
}
