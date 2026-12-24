//! Menter's k-omega SST model (`docs/spec/turbulence.md` 14): the functions of one node, with
//! `+ - * /`, `sqrt` and the deterministic `exp` of [`crate::detmath`] only, every operation in
//! a fixed order, so that the kernels can give the same bits. Divisions are few
//! (`docs/spec/compressible.md` 17.2).
//!
//! The model is the version of 2003 (Menter, Kuntz and Langtry) with the sustaining terms of
//! Spalart and Rumsey (2007), constants as published. The turbulent stress is the eddy
//! viscosity's alone: `(2/3) rho k` is not in the momentum (spec T-D10). All values are in
//! lattice units of the node's level: `k` is a velocity squared and the same on every level,
//! `omega` is a rate per step.

use crate::detmath::det_exp;

/// Bradshaw's constant `a1`, the eddy viscosity `a1 k / max(a1 omega, S F2)` and the `S F2` of a
/// given eddy viscosity: the level coupling shares them (`lbm_comp::level`).
pub use lbm_comp::sst::{A1, eddy_viscosity, limit_of};

/// Diffusion of `k`, inner and outer value.
pub const SIGMA_K1: f64 = 0.85;
pub const SIGMA_K2: f64 = 1.0;
/// Diffusion of `omega`, inner and outer value.
pub const SIGMA_W1: f64 = 0.5;
pub const SIGMA_W2: f64 = 0.856;
/// Destruction of `omega`, inner and outer value.
pub const BETA_1: f64 = 0.075;
pub const BETA_2: f64 = 0.0828;
/// Production of `omega`, inner and outer value.
pub const GAMMA_1: f64 = 5.0 / 9.0;
pub const GAMMA_2: f64 = 0.44;
/// Destruction of `k`.
pub const BETA_STAR: f64 = 0.09;
/// `sqrt(beta*)`.
pub const ROOT_BETA_STAR: f64 = 0.3;
/// Karman constant.
pub const KAPPA: f64 = 0.41;
/// The production does not pass this many times the destruction of `k`.
pub const P_LIMIT: f64 = 10.0;
/// DDES (spec 14.7): the length of the grid in the destruction of `k` is this many cell edges,
/// the inner (k-omega) and the outer (k-epsilon) value (Gritskevich, Garbaruk, Schuetze and
/// Menter 2012).
pub const C_DES_1: f64 = 0.78;
pub const C_DES_2: f64 = 0.61;
/// DDES: strength of the shielding where the flow runs along the wall,
/// `f_d = 1 - tanh((C beta r_d)^3)` with the factor `beta` of [`crate::sa::flow_alignment`]
/// (spec 14.7; the published model has 20 and no `beta`).
pub const C_SHIELD_ALIGNED: f64 = 50.0;
/// Largest coefficient a face between neighbours takes: the diffusion number 1 / 12 (spec 5.2).
pub const FACE_MAX: f64 = 1.0 / 12.0;
/// A node of the wall function has its log-layer values at a wall distance not below this
/// (cells): the centroid of a sliver lies as near to the wall as one likes, and `omega` goes as
/// the inverse square of the distance. Only nodes without a full neighbourhood read a sliver.
pub const WALL_DISTANCE_MIN: f64 = 1.0 / 16.0;
/// Square of the height in wall units below which a row of a wall column holds the `omega` of
/// the viscous sublayer in place of its equation: `y+ < 2.5` (Wilcox; spec 14.5).
pub const SUBLAYER_2: f64 = 6.25;

/// Values of the free stream, which the sustaining terms hold (spec 14.3), and the floor of
/// the cross diffusion in the blending function, per unit mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ambient {
    pub k: f64,
    pub omega: f64,
    /// `CD_min / rho`: it guards a division and must be above zero.
    pub cd_min: f64,
}

impl Ambient {
    /// The values of the spec for a stream of speed `u` past a body of length `l`:
    /// `k = 1e-6 u^2`, `omega = 5 u / l`, so that `nu_t = 2e-7 u l`.
    pub fn of_stream(u: f64, l: f64, cd_min: f64) -> Self {
        Self { k: 1.0e-6 * (u * u), omega: 5.0 * u / l, cd_min }
    }
}

/// `tanh x` for `x >= 0`.
pub fn tanh_pos(x: f64) -> f64 {
    let e = det_exp(-2.0 * x);
    (1.0 - e) / (1.0 + e)
}

/// The blending functions of a node and what they share with its step.
#[derive(Clone, Copy, Debug)]
pub struct Blend {
    /// 1 in the inner part of a boundary layer (the k-omega model), 0 away from walls.
    pub f1: f64,
    /// 1 in a boundary layer: where the eddy viscosity has Bradshaw's bound.
    pub f2: f64,
    /// The cross diffusion of `omega` where `f1 = 0`: `2 sigma_w2 (grad k . grad omega) / omega`.
    pub cross: f64,
    /// `1 / omega`.
    pub inv_omega: f64,
}

/// The blending functions (spec 14.3) from the values before the step: molecular viscosity,
/// `k`, `omega`, the wall distance `d` (infinity without a wall: both functions are 0 then) and
/// `grad k . grad omega`.
pub fn blend(nu: f64, k: f64, omega: f64, d: f64, gkgw: f64, cd_min: f64) -> Blend {
    let iw = 1.0 / omega;
    let id = 1.0 / d;
    let id2 = id * id;
    let a = k.sqrt() * iw * id * (1.0 / BETA_STAR);
    let b = 500.0 * nu * id2 * iw;
    let cross = 2.0 * SIGMA_W2 * gkgw * iw;
    let cd = if cross > cd_min { cross } else { cd_min };
    let c = 4.0 * SIGMA_W2 * k * id2 / cd;
    let mut arg1 = if a > b { a } else { b };
    if c < arg1 {
        arg1 = c;
    }
    let a2 = arg1 * arg1;
    let twice = 2.0 * a;
    let arg2 = if twice > b { twice } else { b };
    Blend { f1: tanh_pos(a2 * a2), f2: tanh_pos(arg2 * arg2), cross, inv_omega: iw }
}

/// Diffusion of a transported value `x` over its six neighbour values `nb` (spec 14.4):
/// `sum (nu + sigma (nu_t + nu_t') / 2) (x' - x)`, the kinematic form of the Spalart-Allmaras
/// step (spec 5.2). `far`: the six values two cells away and their eddy viscosities, which take
/// what a coefficient has above [`FACE_MAX`]; `None` where they are not full cells.
pub fn diffusion(
    nu: f64,
    sigma: f64,
    nut: f64,
    x: f64,
    nb: &[f64; 6],
    nut_nb: &[f64; 6],
    far: Option<(&[f64; 6], &[f64; 6])>,
) -> f64 {
    let half = 0.5 * sigma;
    let own = nu + half * nut;
    let mut sum = 0.0;
    for i in 0..6 {
        let mut c = own + half * nut_nb[i];
        if far.is_some() && c > FACE_MAX {
            c = FACE_MAX;
        }
        sum += c * (nb[i] - x);
    }
    if let Some((v, t)) = far {
        for i in 0..6 {
            let c = own + half * t[i];
            if c > FACE_MAX {
                sum += (c - FACE_MAX) * 0.25 * (v[i] - x);
            }
        }
    }
    sum
}

/// What the step of a node reads of the node itself.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    /// Molecular viscosity.
    pub nu: f64,
    /// `k` and `omega` before the step.
    pub k: f64,
    pub omega: f64,
    /// Wall distance.
    pub d: f64,
    /// `S F2` of the eddy viscosity of this step, `nut`.
    pub sf: f64,
    pub nut: f64,
    /// `S^2 = 2 S_ab S_ab` and the divergence of the velocity.
    pub s2: f64,
    pub div: f64,
    /// The shielding function of DDES (spec 14.7): 0 is the model as it is, 1 has the length
    /// of the grid in the destruction of `k` wherever the model's own is longer.
    pub fd: f64,
}

/// What the step of a node reads around it: `[k, omega]` at the departure point, the lower
/// bound of each (the smallest of the nodes around the departure point), and the six neighbours'
/// `k`, `omega` and eddy viscosity, in the order `-x, +x, -y, +y, -z, +z`; `far` the same two
/// cells away.
#[derive(Clone, Copy, Debug)]
pub struct Around<'a> {
    pub advected: [f64; 2],
    pub low: [f64; 2],
    pub k: &'a [f64; 6],
    pub omega: &'a [f64; 6],
    pub nut: &'a [f64; 6],
    pub far: Option<[&'a [f64; 6]; 3]>,
}

/// A node after its step: `k`, `omega`, and `S F2` for the eddy viscosity of the next step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stepped {
    pub k: f64,
    pub omega: f64,
    pub sf: f64,
}

/// The smallest of `x`, the six values `nb` and `low`, by comparisons (the same zero on every
/// machine).
fn smallest(x: f64, nb: &[f64; 6], low: f64) -> f64 {
    let mut m = if low < x { low } else { x };
    for &v in nb {
        if v < m {
            m = v;
        }
    }
    m
}

/// The destruction of `k` over `k`, per step: `beta* omega`. With the shielding function
/// `fd > 0` of DDES it is `sqrt(k) / l`, `l = l_R - fd max(0, l_R - l_L)` with the length of the
/// model `l_R = sqrt(k) / (beta* omega)` and that of the grid `l_L = C_DES` cell edges, `C_DES`
/// blended by `F1` (spec 14.7). Computed as `fd l_L + (1 - fd) l_R` where `l_R > l_L`.
#[inline(always)]
pub fn destruction(n: &Node, b: &Blend) -> f64 {
    if n.fd > 0.0 {
        let root = n.k.sqrt();
        let lr = root * b.inv_omega * (1.0 / BETA_STAR);
        let ll = C_DES_2 + b.f1 * (C_DES_1 - C_DES_2);
        if lr > ll {
            return root / (n.fd * ll + (1.0 - n.fd) * lr);
        }
    }
    BETA_STAR * n.omega
}

/// One step of a node (spec 14.4). Destruction and the negative sources are in the denominator
/// and the transported value does not fall below its neighbours', so `k` stays at or above zero
/// and `omega` above zero without a floor.
pub fn step(n: &Node, amb: &Ambient, a: &Around) -> Stepped {
    let mut gkgw = 0.0;
    for i in 0..3 {
        gkgw += (a.k[2 * i + 1] - a.k[2 * i]) * (a.omega[2 * i + 1] - a.omega[2 * i]);
    }
    let b = blend(n.nu, n.k, n.omega, n.d, 0.25 * gkgw, amb.cd_min);
    let sigma_k = SIGMA_K2 + b.f1 * (SIGMA_K1 - SIGMA_K2);
    let sigma_w = SIGMA_W2 + b.f1 * (SIGMA_W1 - SIGMA_W2);
    let beta = BETA_2 + b.f1 * (BETA_1 - BETA_2);
    let gamma = GAMMA_2 + b.f1 * (GAMMA_1 - GAMMA_2);
    // transport: the departure point's value and the diffusion, not below the neighbours
    let dk = diffusion(n.nu, sigma_k, n.nut, n.k, a.k, a.nut, a.far.map(|f| (f[0], f[2])));
    let dw = diffusion(n.nu, sigma_w, n.nut, n.omega, a.omega, a.nut, a.far.map(|f| (f[1], f[2])));
    let (lk, lw) = (smallest(n.k, a.k, a.low[0]), smallest(n.omega, a.omega, a.low[1]));
    let mut ks = a.advected[0] + dk;
    if ks < lk {
        ks = lk;
    }
    let mut ws = a.advected[1] + dw;
    if ws < lw {
        ws = lw;
    }
    // sources: r = k / nu_t, production over k and over nu_t, both with the limit
    let r = rate(n.omega, n.sf);
    let third2 = 2.0 / 3.0;
    let sd = n.s2 - third2 * (n.div * n.div);
    let limit = P_LIMIT * BETA_STAR * n.omega;
    let mut qk = sd / r - third2 * n.div;
    if limit < qk {
        qk = limit;
    }
    let mut pw = sd - third2 * (r * n.div);
    let limit_w = limit * r;
    if limit_w < pw {
        pw = limit_w;
    }
    pw *= gamma;
    let cross = (1.0 - b.f1) * b.cross;
    let (mut k_num, mut k_den) = (ks + BETA_STAR * amb.omega * amb.k, 1.0 + destruction(n, &b));
    if qk > 0.0 {
        k_num += n.k * qk;
    } else {
        k_den -= qk;
    }
    let mut w_num = ws + beta * (amb.omega * amb.omega);
    let mut w_neg = 0.0;
    if pw > 0.0 {
        w_num += pw;
    } else {
        w_neg -= pw;
    }
    if cross > 0.0 {
        w_num += cross;
    } else {
        w_neg -= cross;
    }
    let w_den = 1.0 + beta * n.omega + w_neg * b.inv_omega;
    Stepped { k: k_num / k_den, omega: w_num / w_den, sf: n.s2.sqrt() * b.f2 }
}

/// `[k, omega]` of a node of the wall function (spec 14.5): the values of the log layer at the
/// wall distance `d`, `k = u_tau^2 / sqrt(beta*)` and `omega` from the viscous and the log
/// layer's value, added as squares. `ut2 = tau_w / rho >= 0`.
pub fn wall_values(nu: f64, ut2: f64, d: f64) -> [f64; 2] {
    let d = if d > WALL_DISTANCE_MIN { d } else { WALL_DISTANCE_MIN };
    let id = 1.0 / d;
    let viscous = 6.0 * nu * (id * id) * (1.0 / BETA_1);
    let log = ut2.sqrt() * id * (1.0 / (ROOT_BETA_STAR * KAPPA));
    [ut2 * (1.0 / ROOT_BETA_STAR), (viscous * viscous + log * log).sqrt()]
}

/// `k / nu_t`: `omega`, or `S F2 / a1` where Bradshaw's bound holds the eddy viscosity (`sf`).
#[inline(always)]
pub fn rate(omega: f64, sf: f64) -> f64 {
    let scaled = sf * (1.0 / A1);
    if omega > scaled { omega } else { scaled }
}

/// `omega` of the viscous sublayer at a height with the inverse square `inv_y2`, where the
/// molecular diffusion balances the destruction: `6 nu / (beta_1 y^2)`.
#[inline(always)]
pub fn sublayer_omega(nu: f64, inv_y2: f64) -> f64 {
    (6.0 / BETA_1) * nu * inv_y2
}

/// `omega` at the wall for a first row at the height `y1` (Menter): `10 * 6 nu / (beta_1 y1^2)`.
pub fn wall_omega(nu: f64, y1: f64) -> f64 {
    60.0 * nu / (BETA_1 * (y1 * y1))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: [f64; 6] = [0.0; 6];

    fn node(k: f64, omega: f64) -> Node {
        Node { nu: 1.0e-4, k, omega, d: f64::INFINITY, sf: 0.0, nut: k / omega, s2: 0.0, div: 0.0, fd: 0.0 }
    }

    #[test]
    fn far_from_walls_the_functions_are_zero_and_the_eddy_viscosity_is_k_over_omega() {
        let b = blend(1.0e-4, 1.0e-4, 1.0e-3, f64::INFINITY, 0.0, 1.0e-30);
        assert_eq!((b.f1, b.f2), (0.0, 0.0));
        assert_eq!(eddy_viscosity(1.0e-4, 1.0e-3, 0.0), 0.31 * 1.0e-4 / (0.31 * 1.0e-3));
        // Bradshaw's bound: nu_t S <= a1 k
        let nut = eddy_viscosity(1.0e-4, 1.0e-3, 0.05);
        assert!((nut * 0.05 - A1 * 1.0e-4).abs() < 1e-18);
    }

    #[test]
    fn the_log_layer_has_f1_one_and_the_wall_values_give_its_eddy_viscosity() {
        // y+ = 200 in a layer of u_tau = 0.005: k = u_tau^2 / 0.3, omega = u_tau / (0.3 kappa y)
        let (nu, ut, y) = (2.0e-5, 0.005, 0.8);
        let [k, w] = wall_values(nu, ut * ut, y);
        assert!((k - ut * ut / 0.3).abs() < 1e-18);
        // (the viscous value is 5 % of the log layer's here and adds 0.12 % as a square)
        let log = ut / (0.3 * KAPPA * y);
        assert!((w / log - 1.0).abs() < 2e-3, "{w} {log}");
        assert!((eddy_viscosity(k, w, 0.0) / (KAPPA * ut * y) - 1.0).abs() < 2e-3);
        // grad k = 0 in the log layer: the cross diffusion is at its floor
        let b = blend(nu, k, w, y, 0.0, 1.0e-30);
        assert!(b.f1 > 0.999_999 && b.f2 > 0.999_999, "{b:?}");
        // the shear of the layer is below the bound: a1 omega > S
        assert!(A1 * w > ut / (KAPPA * y));
    }

    #[test]
    fn a_uniform_state_without_shear_decays_as_the_model_says() {
        // without the sustaining terms: omega = w0 / (1 + beta_2 w0 t), k = k0 (omega / w0)^(beta*/beta_2)
        let amb = Ambient { k: 0.0, omega: 0.0, cd_min: 1.0e-30 };
        let (k0, w0) = (1.0e-4, 2.0e-3);
        let (mut k, mut w) = (k0, w0);
        let steps = 20_000;
        for _ in 0..steps {
            let n = node(k, w);
            let around = Around { advected: [k, w], low: [k, w], k: &[k; 6], omega: &[w; 6], nut: &[n.nut; 6], far: None };
            let s = step(&n, &amb, &around);
            (k, w) = (s.k, s.omega);
            assert_eq!(s.sf, 0.0);
        }
        let t = steps as f64;
        let w_exact = w0 / (1.0 + BETA_2 * w0 * t);
        let k_exact = k0 * (w_exact / w0).powf(BETA_STAR / BETA_2);
        // first order in the step: beta w0 = 1.7e-4 per step
        assert!((w / w_exact - 1.0).abs() < 2e-4, "{w} {w_exact}");
        assert!((k / k_exact - 1.0).abs() < 2e-4, "{k} {k_exact}");
    }

    #[test]
    fn the_sustaining_terms_hold_the_free_stream() {
        let amb = Ambient::of_stream(0.1, 1000.0, 1.0e-30);
        let (mut k, mut w) = (amb.k, amb.omega);
        for _ in 0..1000 {
            let n = node(k, w);
            let around = Around { advected: [k, w], low: [k, w], k: &[k; 6], omega: &[w; 6], nut: &[n.nut; 6], far: None };
            let s = step(&n, &amb, &around);
            (k, w) = (s.k, s.omega);
        }
        assert!((k / amb.k - 1.0).abs() < 1e-12 && (w / amb.omega - 1.0).abs() < 1e-12, "{k} {w}");
        // and a state away from it comes back: twice the values decay towards them (omega at
        // the rate 2 beta omega_amb, k at beta* omega_amb and from below at the end: while
        // omega is above its free-stream value, k has its balance below its own)
        let (mut k, mut w) = (2.0 * amb.k, 2.0 * amb.omega);
        for _ in 0..200_000 {
            let n = node(k, w);
            let around = Around { advected: [k, w], low: [k, w], k: &[k; 6], omega: &[w; 6], nut: &[n.nut; 6], far: None };
            let s = step(&n, &amb, &around);
            (k, w) = (s.k, s.omega);
        }
        assert!((w / amb.omega - 1.0).abs() < 1e-6 && (k / amb.k - 1.0).abs() < 1e-3, "{k} {w}");
    }

    #[test]
    fn the_step_keeps_the_signs() {
        // a strong expansion and a cross diffusion against omega: sinks only
        let amb = Ambient { k: 0.0, omega: 0.0, cd_min: 1.0e-30 };
        let n = Node { nu: 1.0e-4, k: 1.0e-5, omega: 1.0e-3, d: 3.0, sf: 0.0, nut: 1.0e-2, s2: 1.0e-4, div: 0.5, fd: 0.0 };
        let kn = [4.0e-5, 0.0, 1.0e-5, 1.0e-5, 1.0e-5, 1.0e-5];
        let wn = [1.0e-6, 3.0e-3, 1.0e-3, 1.0e-3, 1.0e-3, 1.0e-3];
        let around = Around { advected: [0.0, 1.0e-6], low: [0.0, 1.0e-6], k: &kn, omega: &wn, nut: &[0.1; 6], far: None };
        let s = step(&n, &amb, &around);
        assert!(s.k >= 0.0 && s.omega > 0.0 && s.k.is_finite() && s.omega.is_finite(), "{s:?}");
        // k = 0 everywhere stays 0, omega stays above zero
        let n = Node { k: 0.0, nut: 0.0, ..n };
        let around = Around { advected: [0.0, 1.0e-3], low: [0.0, 1.0e-3], k: &NONE, omega: &[1.0e-3; 6], nut: &NONE, far: None };
        let s = step(&n, &amb, &around);
        assert!(s.k == 0.0 && s.omega > 0.0, "{s:?}");
    }

    #[test]
    fn the_shielding_changes_the_destruction_of_k_where_the_grid_is_finer_than_the_model() {
        let amb = Ambient { k: 0.0, omega: 0.0, cd_min: 1.0e-30 };
        let run = |fd: f64, k: f64, w: f64| {
            let n = Node { fd, ..node(k, w) };
            let around = Around { advected: [k, w], low: [k, w], k: &[k; 6], omega: &[w; 6], nut: &[n.nut; 6], far: None };
            step(&n, &amb, &around)
        };
        // l_R = sqrt(k) / (beta* omega) = 111 cells, far from walls (F1 = 0)
        let (k, w) = (1.0e-4, 1.0e-3);
        let rans = run(0.0, k, w);
        assert_eq!(rans.k, k / (1.0 + BETA_STAR * w));
        // the LES mode: k^(3/2) / (C_DES_2 cells)
        let les = run(1.0, k, w);
        assert_eq!(les.k, k / (1.0 + k.sqrt() / C_DES_2));
        // between the two the length is their mean by fd
        let half = run(0.5, k, w);
        let lr = k.sqrt() / (BETA_STAR * w);
        let want = k / (1.0 + k.sqrt() / (0.5 * C_DES_2 + 0.5 * lr));
        assert!((half.k / want - 1.0).abs() < 1e-14, "{} {want}", half.k);
        assert!(les.k < half.k && half.k < rans.k);
        // omega and S F2 do not see the shielding
        assert_eq!((rans.omega, rans.sf), (les.omega, les.sf));
        // a length of the model below the grid's stays: l_R = 0.11 cells
        assert_eq!(run(1.0, 1.0e-8, 1.0e-2), run(0.0, 1.0e-8, 1.0e-2));
        // and no k stays no k
        assert_eq!(run(1.0, 0.0, w).k, 0.0);
        // in the inner part of a layer (F1 = 1) the length of the grid is C_DES_1 cells
        let n = Node { fd: 1.0, d: 1.0, ..node(k, w) };
        let b = blend(n.nu, n.k, n.omega, n.d, 0.0, amb.cd_min);
        assert!(b.f1 > 0.999_999, "{b:?}");
        assert!((destruction(&n, &b) * C_DES_1 / k.sqrt() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn the_far_neighbours_take_what_a_face_has_above_its_limit() {
        // a linear profile has no diffusion with or without the far share; a parabola has the
        // same second difference from both
        let (nu, nut) = (1.0e-4, 0.15);
        let lin = |x: f64| 1.0 + 0.01 * x;
        let par = |x: f64| 1.0 + 0.01 * x * x;
        for (f, want) in [(&lin as &dyn Fn(f64) -> f64, 0.0), (&par, 2.0 * 0.01 * (nu + nut))] {
            let nb = [f(-1.0), f(1.0), f(0.0), f(0.0), f(0.0), f(0.0)];
            let far = [f(-2.0), f(2.0), f(0.0), f(0.0), f(0.0), f(0.0)];
            let got = diffusion(nu, 1.0, nut, f(0.0), &nb, &[nut; 6], Some((&far, &[nut; 6])));
            assert!((got - want).abs() < 1e-15, "{got} {want}");
        }
    }
}
