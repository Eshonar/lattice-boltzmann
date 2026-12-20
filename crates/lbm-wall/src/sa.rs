//! Spalart-Allmaras one-equation model of the boundary layer and the shielding function of
//! DDES (`docs/spec/turbulence.md` 2, 3, 5): the functions of one node, with `+ - * /`, `sqrt`,
//! [`inverse_sixth_root`] and the deterministic `exp` of [`crate::detmath`] only, every operation
//! in a fixed order, so that the kernels can give the same bits (spec 9). Divisions are few: one
//! costs a GPU as much as eight or nine multiplications (`docs/spec/compressible.md` 17.2).
//!
//! The model is SA without the `f_t2` term, with the limiter of the modified vorticity of
//! Allmaras, Johnson and Spalart (2012). All values are in lattice units of the node's level.

use crate::detmath::det_exp;

// The viscous damping `f_v1`, its constant, the eddy viscosity and the floor at zero are
// lbm-comp's: its level coupling needs them too (spec 9.5).
pub use lbm_comp::sa::{C_V1, eddy_viscosity, f_v1, floor0};

/// Production constant.
pub const C_B1: f64 = 0.1355;
/// Turbulent Prandtl number of the model's diffusion.
pub const SIGMA: f64 = 2.0 / 3.0;
/// Constant of the gradient-squared term.
pub const C_B2: f64 = 0.622;
/// von Karman constant.
pub const KAPPA: f64 = 0.41;
/// Constants of the destruction function `f_w`.
pub const C_W2: f64 = 0.3;
/// `c_w3^6` (`c_w3 = 2`).
pub const C_W3_6: f64 = 64.0;
/// Constants of the limiter of the modified vorticity.
pub const C_2: f64 = 0.7;
/// See [`C_2`].
pub const C_3: f64 = 0.9;
/// Grid length constant of DES.
pub const C_DES: f64 = 0.65;
/// `f_w` in the equilibrium of the model's LES mode (low-Reynolds correction `psi`).
pub const F_W_STAR: f64 = 0.424;

/// `1 / kappa^2`.
pub const INV_K2: f64 = 1.0 / (KAPPA * KAPPA);
/// `c_v1^3`.
pub const C_V1_3: f64 = C_V1 * C_V1 * C_V1;
/// `(1 + c_w3^6)^(1/6)`.
pub const ROOT_65: f64 = 2.0051747451504216;

/// `x^(-1/6)` for `x > 0` by Newton's iteration, from the exponent (`lbm/root.h`).
#[inline(always)]
pub fn inverse_sixth_root(x: f64) -> f64 {
    let b = x.to_bits();
    // 1 / 6 of the bits: 1/8 + 1/32 + 1/128 + ..
    let six = (b >> 3) + (b >> 5) + (b >> 7) + (b >> 9) + (b >> 11) + (b >> 13);
    let mut y = f64::from_bits(0x4a97_4000_0000_0000u64.wrapping_sub(six));
    for _ in 0..5 {
        let y2 = y * y;
        y *= (7.0 - x * (y2 * y2 * y2)) * (1.0 / 6.0);
    }
    y
}

/// Destruction constant `c_w1 = c_b1 / kappa^2 + (1 + c_b2) / sigma`.
pub fn c_w1() -> f64 {
    C_B1 / (KAPPA * KAPPA) + (1.0 + C_B2) / SIGMA
}

/// `f_v2 = 1 - chi / (1 + chi f_v1)`, with one division.
pub fn f_v2(chi: f64) -> f64 {
    let c3 = chi * chi * chi;
    let v = c3 + C_V1_3;
    1.0 - chi * v / (v + chi * c3)
}

/// `nu~ / (kappa^2 d^2)`: the argument `s` of [`s_tilde`] and [`f_w`].
pub fn wall_vorticity(nu_tilde: f64, d: f64) -> f64 {
    nu_tilde * (INV_K2 * (1.0 / (d * d)))
}

/// Modified vorticity `S~ = Omega + s f_v2(chi)` with `s` = [`wall_vorticity`] and
/// `chi = nu~ / nu`, limited as in the 2012 paper (never negative; at least `0.1 Omega`).
pub fn s_tilde(omega: f64, s: f64, chi: f64) -> f64 {
    let sbar = s * f_v2(chi);
    if sbar >= -C_2 * omega {
        omega + sbar
    } else {
        omega + omega * (C_2 * C_2 * omega + C_3 * sbar) / ((C_3 - 2.0 * C_2) * omega - sbar)
    }
}

/// Destruction function `f_w = g [(1 + c_w3^6) / (g^6 + c_w3^6)]^(1/6)` with
/// `g = r + c_w2 (r^6 - r)`, `r = min(s / S~, 10)`, `s` = [`wall_vorticity`] (`r = 10` where
/// `S~ = 0`).
pub fn f_w(s: f64, s_tilde: f64) -> f64 {
    let mut r = 10.0;
    if s_tilde > 0.0 {
        let q = s / s_tilde;
        if q < 10.0 {
            r = q;
        }
    }
    let r2 = r * r;
    let g = r + C_W2 * (r2 * r2 * r2 - r);
    let g2 = g * g;
    g * (ROOT_65 * inverse_sixth_root(g2 * g2 * g2 + C_W3_6))
}

/// Shielding function of DDES, `f_d = 1 - tanh((8 r_d)^3)` with
/// `r_d = (nu_t + nu) / (sqrt(U_ij U_ij) kappa^2 d^2)`: 0 inside an attached layer, 1 outside.
/// `grad_norm` is `sqrt(U_ij U_ij)`. Computed as `2 E / (1 + E)`, `E = exp(-2 (8 r_d)^3)`.
pub fn f_d(nu_t: f64, nu: f64, grad_norm: f64, d: f64) -> f64 {
    shield(nu_t, nu, grad_norm, d, 8.0)
}

/// Shielding function with the strength `c` in place of 8, `1 - tanh((c r_d)^3)`.
pub fn shield(nu_t: f64, nu: f64, grad_norm: f64, d: f64, c: f64) -> f64 {
    let g = if grad_norm > 1e-10 { grad_norm } else { 1e-10 };
    let rd = (nu_t + nu) / (g * (KAPPA * KAPPA * d * d));
    let a = c * rd;
    let e = det_exp(-2.0 * (a * a * a));
    2.0 * e / (1.0 + e)
}

/// Strength of the shielding where the flow runs along the wall (Wagner, Anderson, Wang,
/// Vatsa, AIAA SciTech 2026: 50 in place of 8; spec 3.2).
pub const C_SHIELD_ALIGNED: f64 = 50.0;
/// Cosine of 5 degrees: up to this angle between the velocity and the wall the shielding
/// has its whole strength.
pub const COS_ALIGNED: f64 = 0.996_194_698_091_745_5;
/// Cosine of 30 degrees: from this angle on there is no shielding.
pub const COS_DETACHED: f64 = 0.866_025_403_784_438_6;

/// `cos(pi t)` for `t` in [0, 1], from the series (the same digits on every machine).
fn cos_pi(t: f64) -> f64 {
    let half = |t: f64| {
        let x = std::f64::consts::PI * t;
        let x2 = x * x;
        let mut c = 1.0;
        // Horner in x^2 from the term x^22 / 22! down
        for k in (1..=11).rev() {
            c = 1.0 - c * x2 / f64::from((2 * k - 1) * (2 * k));
        }
        c
    };
    if t <= 0.5 { half(t) } else { -half(1.0 - t) }
}

/// Factor `beta` on the strength of the shielding by the direction of the flow: 1 where the
/// velocity `u` (in the frame of the wall) is within 5 degrees of the plane of the wall
/// (`n` is along the gradient of the wall distance), 0 beyond 30 degrees,
/// `(1 + sin(zeta)) / 2` between with `zeta` linear in the cosine of the angle. Without a
/// direction (`u = 0`) it is 1.
pub fn flow_alignment(u: [f64; 3], n: [f64; 3]) -> f64 {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (uu, nn, un) = (dot(u, u), dot(n, n), dot(u, n));
    if uu <= 0.0 || nn <= 0.0 {
        return 1.0;
    }
    let cos = floor0(1.0 - un * un / (uu * nn)).sqrt();
    if cos >= COS_ALIGNED {
        1.0
    } else if cos <= COS_DETACHED {
        0.0
    } else {
        // sin(pi (1/2 - t)) = cos(pi t)
        0.5 * (1.0 + cos_pi((cos - COS_ALIGNED) / (COS_DETACHED - COS_ALIGNED)))
    }
}

/// Low-Reynolds correction of the grid length of DDES,
/// `psi^2 = min(100, (1 - c_b1 f_v2 / (c_w1 kappa^2 f_w*)) / f_v1)` (no `f_t2`).
pub fn psi(chi: f64) -> f64 {
    let v = (1.0 - C_B1 * f_v2(chi) / (c_w1() * (KAPPA * KAPPA) * F_W_STAR)) / f_v1(chi);
    // `v` is +inf at chi = 0
    if v < 100.0 { v.sqrt() } else { 10.0 }
}

/// Length of the model in DDES, `d~ = d - f_d max(0, d - C_DES psi delta)`; `delta` is the
/// cell edge. Computed as `f_d l + (1 - f_d) d` with `l = C_DES psi delta < d`: the
/// difference of two large numbers would leave no length at all in a cell without a wall
/// (`d = 1e30`).
pub fn ddes_length(d: f64, f_d: f64, chi: f64, delta: f64) -> f64 {
    let l = C_DES * psi(chi) * delta;
    if d > l { f_d * l + (1.0 - f_d) * d } else { d }
}

/// Offsets along an axis of the two cells whose wall distances give the direction to the
/// wall in a cell at the place `i` (0 to 3) of its patch of 4 cells, and the factor that
/// brings their difference to two cells: the cells on both sides, at the edge of the patch
/// the cell itself in place of the one beyond it. A cell of the kernels then reads the
/// distances of its own patch alone (spec 9.3).
pub fn patch_difference(i: i64) -> (i64, i64, f64) {
    match i {
        0 => (0, 1, 2.0),
        3 => (-1, 0, 2.0),
        _ => (-1, 1, 1.0),
    }
}

/// Largest coefficient (before the division by [`SIGMA`]) a face between neighbours takes: the
/// diffusion number 1 / 12 (spec 5.2).
pub const FACE_MAX: f64 = SIGMA / 12.0;

/// Diffusion over the six neighbour values `nb` (spec 5.2). `far`: the six values two cells
/// away, which take what a coefficient has above [`FACE_MAX`]; `None` beside a wall.
pub fn diffusion(nu: f64, x: f64, nb: &[f64; 6], far: Option<&[f64; 6]>) -> f64 {
    let coefficient = |v: f64| nu + 0.5 * (1.0 - C_B2) * x + 0.5 * (1.0 + C_B2) * v;
    let mut sum = 0.0;
    for &v in nb {
        let mut c = coefficient(v);
        if far.is_some() && c > FACE_MAX {
            c = FACE_MAX;
        }
        sum += c * (v - x);
    }
    for &v in far.into_iter().flatten() {
        let c = coefficient(v);
        if c > FACE_MAX {
            sum += (c - FACE_MAX) * 0.25 * (v - x);
        }
    }
    sum * (1.0 / SIGMA)
}

/// One step of a node (spec 5.3): `x` is `nu~` at the node before the step, `advected` its
/// value at the departure point, `nb` the six neighbour values, `omega` the vorticity
/// magnitude and `d` the length of the model (the wall distance, or `d~`).
pub fn step(
    nu: f64,
    x: f64,
    advected: f64,
    nb: &[f64; 6],
    far: Option<&[f64; 6]>,
    omega: f64,
    d: f64,
) -> f64 {
    let y2 = 1.0 / (d * d);
    let s = x * (INV_K2 * y2);
    let st = s_tilde(omega, s, x / nu);
    let production = C_B1 * st * x;
    let rate = c_w1() * f_w(s, st) * x * y2;
    floor0((advected + diffusion(nu, x, nb, far) + production) / (1.0 + rate))
}

/// `nu~` at the wall distance `y` on the curve `k y + c y^2` that has the wall law's slope
/// `k = kappa u_tau` at the wall and the value `x0` at the distance `y0` (spec 4): what a
/// node that sees the wall reads at a point of its stencil that is not a full cell. Behind
/// the wall (`y < 0`) the curve goes on. The quadratic part is the node's difference from
/// the wall law, brought to zero at the wall: beyond the node's own distance, and beyond its
/// mirror point behind the wall, the difference is carried as it is (`|y / y0| <= 1` in the
/// quadratic part, which every point of the stencil at a plane wall keeps anyway). Without
/// that bound a node whose `y0` is small reads its own difference back many times larger.
// comparisons, as the kernel writes them (`sa.h`)
#[allow(clippy::manual_clamp)]
pub fn wall_curve(k: f64, y: f64, y0: f64, x0: f64) -> f64 {
    if y0 <= 0.0 {
        return k * y;
    }
    let mut q = y / y0;
    if q > 1.0 {
        q = 1.0;
    }
    if q < -1.0 {
        q = -1.0;
    }
    k * y + (x0 - k * y0) * q * q
}

/// Weights of the cubic interpolation of an axis at the departure coordinate `d` (cells,
/// relative to the node): the first of the four nodes as an offset from the node (`-2` or
/// `-1`), and the weights (`docs/spec/compressible.md` 6.2).
pub fn cubic_weights(d: f64) -> (i32, [f64; 4]) {
    let mut i0 = d.floor();
    let mut t = d - i0;
    if i0 < -1.0 {
        i0 = -1.0;
        t = 0.0;
    } else if i0 > 0.0 {
        i0 = 0.0;
        t = 1.0;
    }
    let w = [
        -t * (t - 1.0) * (t - 2.0) / 6.0,
        (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
        -(t + 1.0) * t * (t - 2.0) / 2.0,
        (t + 1.0) * t * (t - 1.0) / 6.0,
    ];
    (i0 as i32 - 1, w)
}

/// Weights of the quadratic interpolation of an axis on the offsets `-1, 0, 1` at the
/// departure coordinate `d` (`|d| <= 1`), spec 5.1.
pub fn quadratic_weights(d: f64) -> [f64; 3] {
    [
        d * (d - 1.0) / 2.0,
        (1.0 - d) * (1.0 + d),
        d * (d + 1.0) / 2.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shielding_weakens_with_the_angle_of_the_flow_to_the_wall() {
        let n = [0.0, 0.0, 1.0];
        let at = |deg: f64| {
            let a = deg.to_radians();
            flow_alignment([a.cos(), 0.0, a.sin()], n)
        };
        assert_eq!(at(0.0), 1.0);
        assert_eq!(at(4.9), 1.0);
        assert_eq!(at(-4.9), 1.0);
        assert_eq!(at(30.1), 0.0);
        assert_eq!(at(90.0), 0.0);
        assert_eq!(flow_alignment([0.0; 3], n), 1.0);
        // between: the published curve, falling with the angle
        let mut last = 1.0;
        for deg in [6.0, 10.0, 15.0, 20.0, 25.0, 29.0] {
            let a: f64 = deg;
            let t = (a.to_radians().cos() - COS_ALIGNED) / (COS_DETACHED - COS_ALIGNED);
            let want = 0.5 * ((std::f64::consts::PI * (0.5 - t)).sin() + 1.0);
            let got = at(deg);
            assert!((got - want).abs() < 1e-12, "{deg}: {got} {want}");
            assert!(got < last);
            last = got;
        }
        // the strength 8 is the published function
        assert_eq!(
            shield(3e-3, 1e-5, 0.02, 4.0, 8.0),
            f_d(3e-3, 1e-5, 0.02, 4.0)
        );
        // 50 keeps a layer the 8 lets go: r_d = 0.05
        let (nu_t, g, d) = (0.05 * KAPPA * KAPPA * 16.0 * 0.02 - 1e-5, 0.02, 4.0);
        assert!(f_d(nu_t, 1e-5, g, d) > 0.9);
        assert!(shield(nu_t, 1e-5, g, d, C_SHIELD_ALIGNED) < 1e-6);
    }

    #[test]
    fn the_distances_of_a_patch_give_the_direction_to_the_wall() {
        // a plane wall: twice its normal at every place of the patch
        let n = [2.0 / 7.0, -3.0 / 7.0, 6.0 / 7.0];
        let d = |c: [i64; 3]| 40.0 + c[0] as f64 * n[0] + c[1] as f64 * n[1] + c[2] as f64 * n[2];
        for k in 0..64i64 {
            let c = [k % 4, (k / 4) % 4, k / 16];
            for a in 0..3 {
                let (lo, hi, w) = patch_difference(c[a]);
                let at = |o: i64| {
                    let mut p = c;
                    p[a] += o;
                    assert!((0..4).contains(&p[a]), "a cell of another patch");
                    d(p)
                };
                assert!((w * (at(hi) - at(lo)) - 2.0 * n[a]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn functions_at_their_limits() {
        // r = 1: g = 1, f_w = 1
        let (nt, d) = (0.01, 2.0);
        let s = wall_vorticity(nt, d);
        assert!((f_w(s, s) - 1.0).abs() < 1e-14);
        // r = 10 where S~ = 0, and the largest f_w
        let top = f_w(s, 0.0);
        assert!(
            (top - (1.0f64 + 64.0).powf(1.0 / 6.0)).abs() < 1e-5,
            "{top}"
        );
        // damping
        assert_eq!(f_v1(0.0), 0.0);
        assert!((f_v1(1e4) - 1.0).abs() < 1e-9);
        assert_eq!(f_v2(0.0), 1.0);
        assert!(f_v2(18.4).abs() < 2e-3);
        // shielding: r_d = 1 in the log layer, 0 far from the wall
        let (ut, y, nu) = (0.004, 5.0, 2e-5);
        let nut = KAPPA * ut * y;
        assert!(f_d(nut, 0.0, ut / (KAPPA * y), y) < 1e-200);
        assert!((f_d(nu, nu, 0.01, 1e4) - 1.0).abs() < 1e-12);
        // low-Reynolds correction: 1 at large chi, capped at 10
        assert!((psi(1e4) - 1.0).abs() < 1e-3);
        assert_eq!(psi(0.0), 10.0);
        assert_eq!(ddes_length(5.0, 0.0, 100.0, 1.0), 5.0);
        assert!((ddes_length(5.0, 1.0, 1e6, 1.0) - C_DES).abs() < 1e-6);
        assert_eq!(ddes_length(0.5, 1.0, 1e6, 1.0), 0.5);
        // the published form where it has digits, and a length in a cell without a wall
        let (d, f, chi) = (7.3, 0.37, 40.0);
        let published = d - f * (d - C_DES * psi(chi));
        assert!((ddes_length(d, f, chi, 1.0) - published).abs() < 1e-14);
        assert_eq!(ddes_length(1e30, 1.0, chi, 1.0), C_DES * psi(chi));
    }

    #[test]
    fn the_log_layer_is_a_steady_solution() {
        // nu~ = kappa u_tau y with Omega = u_tau / (kappa y) (above the viscous layer):
        // production - destruction + diffusion = 0, to the size of the terms that f_v1 and
        // f_v2 still leave at chi = 400 and of the sum's rounding
        let (ut, nu) = (0.004, 1e-9);
        let y = 12.0;
        let v = |yy: f64| KAPPA * ut * yy;
        let x = v(y);
        let omega = ut / (KAPPA * y);
        let s = wall_vorticity(x, y);
        let st = s_tilde(omega, s, x / nu);
        assert!((st / omega - 1.0).abs() < 1e-6);
        let production = C_B1 * st * x;
        let destruction = c_w1() * f_w(s, st) * (x / y) * (x / y);
        // the field varies along one axis only
        let nb = [v(y - 1.0), v(y + 1.0), x, x, x, x];
        let diff = diffusion(nu, x, &nb, None);
        let scale = C_B1 * ut * ut;
        assert!(
            ((production - destruction + diff) / scale).abs() < 1e-5,
            "{production} {destruction} {diff}"
        );
        // and one step leaves it where it is
        let next = step(nu, x, x, &nb, None, omega, y);
        assert!((next / x - 1.0).abs() < 1e-7, "{next} {x}");
    }

    #[test]
    fn the_split_diffusion_keeps_the_strength_and_the_shortest_wave() {
        // on a quadratic profile along one axis, with coefficients well above FACE_MAX, the
        // split gives the diffusion of the whole: (nu + x) x'' + (1 + c_b2) x'^2
        let (nu, x0, g, h) = (1e-4, 0.14, 1e-3, 1e-5);
        let at = |s: f64| x0 + g * s + 0.5 * h * s * s;
        let nb = [at(-1.0), at(1.0), x0, x0, x0, x0];
        let far = [at(-2.0), at(2.0), x0, x0, x0, x0];
        let want = ((nu + x0) * h + (1.0 + C_B2) * g * g) / SIGMA;
        let split = diffusion(nu, x0, &nb, Some(&far));
        assert!((split / want - 1.0).abs() < 1e-3, "{split:e} {want:e}");
        // below FACE_MAX the bits of the plain difference
        let y = 0.04;
        let (n1, f1) = (nb.map(|v| v * y / x0), far.map(|v| v * y / x0));
        let (a, b) = (diffusion(nu, y, &n1, Some(&f1)), diffusion(nu, y, &n1, None));
        assert!(a.to_bits() == b.to_bits(), "{a:e} {b:e}");
        // a checkerboard of amplitude e loses at most e (the plain difference 3.8 e)
        let e = 1e-6;
        let (near, second) = ([x0 - e; 6], [x0 + e; 6]);
        let lost = -diffusion(nu, x0 + e, &near, Some(&second));
        assert!(lost > 0.0 && lost <= 2.0 * e * 0.5 * (1.0 + 1e-9), "{:e}", lost / e);
        let plain = -diffusion(nu, x0 + e, &near, None);
        assert!(plain > 2.0 * e, "{:e}", plain / e);
    }

    #[test]
    fn the_les_mode_is_a_smagorinsky_model() {
        // production = destruction with the grid length: nu~ = c_b1 / (c_w1 f_w*) S d~^2
        // (0.0417 S for d~ = 0.65), and f_w there is f_w* = 0.424
        let (nu, s, dt) = (1e-9, 0.02, C_DES);
        let x = C_B1 / (c_w1() * F_W_STAR) * s * dt * dt;
        assert!((x / s - 0.0417).abs() < 2e-4, "{}", x / s);
        let near = wall_vorticity(x, dt);
        let fw = f_w(near, s_tilde(s, near, x / nu));
        assert!((fw - F_W_STAR).abs() < 5e-3, "{fw}");
    }

    #[test]
    fn interpolation_weights() {
        for &d in &[-0.9, -0.31, 0.0, 0.2, 0.75] {
            let (first, w) = cubic_weights(d);
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            // exact for a cubic
            let f = |x: f64| 1.0 + x - 0.5 * x * x + 0.25 * x * x * x;
            let got: f64 = (0..4).map(|k| w[k] * f(f64::from(first + k as i32))).sum();
            assert!((got - f(d)).abs() < 1e-13, "{d}: {got}");
            let q = quadratic_weights(d);
            assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            let f2 = |x: f64| 1.0 + x - 0.5 * x * x;
            let got: f64 = (0..3).map(|k| q[k] * f2(k as f64 - 1.0)).sum();
            assert!((got - f2(d)).abs() < 1e-13, "{d}: {got}");
        }
    }
}
