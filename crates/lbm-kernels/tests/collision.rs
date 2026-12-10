//! Unit tests of the single-cell collision (`docs/spec/collision.md`): agreement with the
//! Python reference on golden vectors, and the properties the specification requires.

mod common;

use common::SplitMix64;
use lbm_core::{C, Q, W};
use lbm_kernels::cell::{self, Collision, Gradients};
use lbm_kernels::force::ForceStep;
use lbm_kernels::{Params, Storage};

/// Bulk-to-shear viscosity ratio used where the test does not vary it (air).
const R_ZETA: f64 = 0.6;

struct Golden {
    params: Params,
    grad: Option<Gradients>,
    df: [f64; 27],
    nu_t: f64,
    drho: f64,
    u: [f64; 3],
    out: [f64; 27],
}

fn read_golden() -> Vec<Golden> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/collision_golden.txt"
    );
    let text = std::fs::read_to_string(path).expect("golden file (run tools/kernel_golden.py)");
    let mut cases = Vec::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let v: Vec<f64> = line
            .split_whitespace()
            .map(|t| f64::from_bits(u64::from_str_radix(t, 16).expect("hex field")))
            .collect();
        assert_eq!(v.len(), 80, "fields per golden line");
        let has_grad = v[0] != 0.0;
        let mut params = Params::new(v[1], v[2]);
        params.omega2 = if v[3] > 0.0 { Some(v[3]) } else { None };
        params.sigma = v[4];
        params.c_wale = v[5];
        // the uniform force of the step and of the step before: the kick is acc
        // (`docs/spec/force.md` 2.1), what tools/kernel_golden.py passes as `kick`
        params.force = ForceStep::uniform([v[6], v[7], v[8]], [v[6], v[7], v[8]]);
        let g = &v[9..18];
        let grad = has_grad.then(|| Gradients {
            velocity: [[g[0], g[1], g[2]], [g[3], g[4], g[5]], [g[6], g[7], g[8]]],
            density: [v[18], v[19], v[20]],
        });
        cases.push(Golden {
            params,
            grad,
            df: v[21..48].try_into().unwrap(),
            nu_t: v[48],
            drho: v[49],
            u: [v[50], v[51], v[52]],
            out: v[53..80].try_into().unwrap(),
        });
    }
    cases
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

fn max_diff(a: &[f64; 27], b: &[f64; 27]) -> f64 {
    (0..27).map(|q| (a[q] - b[q]).abs()).fold(0.0, f64::max)
}

#[test]
fn golden_vectors_from_python_reference() {
    const TOL: f64 = 1e-13;
    let cases = read_golden();
    assert_eq!(cases.len(), 64);
    let (mut worst_df, mut worst_u, mut worst_rho, mut worst_nut) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut with_grad, mut with_wale, mut with_grho) = (0, 0, 0);
    for (i, g) in cases.iter().enumerate() {
        let r = cell::collide(&g.params, &g.df, g.grad.as_ref()).unwrap();
        let e_df = max_diff(&r.df, &g.out) / max_abs(&g.out);
        let e_u =
            (0..3).map(|a| (r.u[a] - g.u[a]).abs()).fold(0.0, f64::max) / max_abs(&g.u).max(1e-3);
        let e_rho = (r.drho - g.drho).abs() / g.drho.abs().max(1e-3);
        let e_nut = (r.nu_t - g.nu_t).abs() / g.nu_t.abs().max(1e-6);
        assert!(
            e_df < TOL,
            "case {i}: post-collision distribution differs by {e_df:e} (tol {TOL:e})"
        );
        assert!(e_u < TOL, "case {i}: velocity differs by {e_u:e}");
        assert!(e_rho < TOL, "case {i}: density differs by {e_rho:e}");
        assert!(
            e_nut < 1e-11,
            "case {i}: WALE viscosity differs by {e_nut:e}"
        );
        worst_df = worst_df.max(e_df);
        worst_u = worst_u.max(e_u);
        worst_rho = worst_rho.max(e_rho);
        worst_nut = worst_nut.max(e_nut);
        with_grad += g.grad.is_some() as usize;
        with_wale += (g.nu_t > 0.0) as usize;
        with_grho += g.grad.is_some_and(|x| x.density != [0.0; 3]) as usize;
    }
    println!(
        "golden: {} cases ({with_grad} with gradients, {with_grho} with a density gradient, \
         {with_wale} with nonzero WALE viscosity)",
        cases.len()
    );
    println!("  max |df* - ref| / max|ref|   = {worst_df:.2e}   (tolerance {TOL:.0e})");
    println!("  max relative error of u      = {worst_u:.2e}   (tolerance {TOL:.0e})");
    println!("  max relative error of drho   = {worst_rho:.2e}   (tolerance {TOL:.0e})");
    println!("  max relative error of nu_t   = {worst_nut:.2e}   (tolerance 1e-11)");
}

/// Tensor-product equilibrium of the specification, written independently of the kernels.
fn equilibrium_direct(rho: f64, u: [f64; 3]) -> [f64; 27] {
    let phi: Vec<[f64; 3]> = (0..3)
        .map(|a| {
            [
                (u[a] * u[a] - u[a] + 1.0 / 3.0) / 2.0,
                2.0 / 3.0 - u[a] * u[a],
                (u[a] * u[a] + u[a] + 1.0 / 3.0) / 2.0,
            ]
        })
        .collect();
    std::array::from_fn(|q| {
        let c = C[q];
        rho * phi[0][(c[0] + 1) as usize]
            * phi[1][(c[1] + 1) as usize]
            * phi[2][(c[2] + 1) as usize]
            - W[q]
    })
}

fn random_state(rng: &mut SplitMix64) -> (f64, [f64; 3]) {
    (
        1.0 + rng.range(-0.05, 0.05),
        [
            rng.range(-0.2, 0.2),
            rng.range(-0.2, 0.2),
            rng.range(-0.2, 0.2),
        ],
    )
}

#[test]
fn equilibrium_is_a_fixed_point() {
    const TOL: f64 = 5e-16;
    let mut rng = SplitMix64(1);
    let (mut worst_form, mut worst_plain, mut worst_grad) = (0.0f64, 0.0f64, 0.0f64);
    for _ in 0..200 {
        let (rho, u) = random_state(&mut rng);
        let feq = cell::equilibrium(rho, u).unwrap();
        // the reconstruction with zero non-equilibrium stress is the product-form equilibrium
        worst_form = worst_form.max(max_diff(&feq, &equilibrium_direct(rho, u)));
        // cumulant only
        let mut p = Params::without_gradient(rng.range(1e-4, 0.2), R_ZETA);
        let r = cell::collide(&p, &feq, None).unwrap();
        worst_plain = worst_plain.max(max_diff(&r.df, &feq));
        // blend and WALE on, zero gradients
        p.sigma = 0.9;
        p.c_wale = 0.325;
        p.omega2 = Some(1.3);
        let r = cell::collide(&p, &feq, Some(&Gradients::default())).unwrap();
        worst_grad = worst_grad.max(max_diff(&r.df, &feq));
    }
    println!("equilibrium, 200 random states (|u| < 0.2, |drho| < 0.05), absolute differences:");
    println!("  reconstruct(N = 0) vs product form   {worst_form:.2e}   (tolerance {TOL:.0e})");
    println!("  collide(feq) - feq, cumulant only    {worst_plain:.2e}   (tolerance {TOL:.0e})");
    println!("  collide(feq) - feq, blend + WALE     {worst_grad:.2e}   (tolerance {TOL:.0e})");
    assert!(worst_form < TOL && worst_plain < TOL && worst_grad < TOL);
}

fn random_cell(rng: &mut SplitMix64) -> [f64; 27] {
    let (rho, u) = random_state(rng);
    let mut df = cell::equilibrium(rho, u).unwrap();
    for q in 0..27 {
        df[q] += rng.range(-1.0, 1.0) * 0.005 * W[q] * 27.0;
    }
    df
}

fn random_gradients(rng: &mut SplitMix64, scale: f64) -> Gradients {
    Gradients {
        velocity: std::array::from_fn(|_| std::array::from_fn(|_| rng.range(-scale, scale))),
        density: std::array::from_fn(|_| rng.range(-scale, scale)),
    }
}

/// Mass and momentum by plain summation in direction order.
fn mass_momentum(df: &[f64; 27]) -> (f64, [f64; 3]) {
    let mut m = 0.0;
    let mut j = [0.0; 3];
    for q in 0..Q {
        m += df[q];
        for a in 0..3 {
            j[a] += C[q][a] as f64 * df[q];
        }
    }
    (m, j)
}

/// Random parameters and gradients for collision `i` of a series: with and without body
/// force (the same in the step before, or another one), gradients, WALE.
fn random_setup(rng: &mut SplitMix64, i: usize) -> (Params, Option<Gradients>) {
    let mut p = Params::new(rng.range(1e-4, 0.2), rng.range(0.3, 3.0));
    p.sigma = rng.range(0.0, 1.0);
    p.c_wale = if i.is_multiple_of(2) { 0.325 } else { 0.0 };
    if i % 4 >= 2 {
        let mut draw = || [0; 3].map(|_| rng.range(-1e-3, 1e-3));
        let now = draw();
        let prev = if i % 8 >= 6 { draw() } else { now };
        p.force = ForceStep::uniform(now, prev);
    }
    let grad = (!i.is_multiple_of(3)).then(|| random_gradients(rng, 0.02));
    (p, grad)
}

/// The kick `k = u - w` the kernel applied (`docs/spec/force.md` 2.2): `u` its collision
/// velocity, `w = j (1 / rho)` formed as the kernel forms it.
fn kick_of(df: &[f64; 27], u: [f64; 3]) -> [f64; 3] {
    let m = cell::raw_moments(df);
    let inv_rho = 1.0 / (1.0 + m[0]);
    [0, 1, 2].map(|a| u[a] - m[1 + a] * inv_rho)
}

#[test]
fn mass_is_conserved_and_momentum_changes_by_rho_k() {
    // Spec section 6: checked without the correction of section 6.1, so that conservation is
    // a property of the formulas (with the correction mass and momentum come out right
    // even from wrong formulas).
    const TOL: f64 = 5e-16;
    let mut rng = SplitMix64(2);
    let (mut worst_mass, mut worst_mom) = (0.0f64, 0.0f64);
    for i in 0..400 {
        let df = random_cell(&mut rng);
        let (p, grad) = random_setup(&mut rng, i);
        let r: Collision = cell::collide_open(&p, &df, grad.as_ref()).unwrap();
        let (m0, j0) = mass_momentum(&df);
        let (m1, j1) = mass_momentum(&r.df);
        let rho = 1.0 + m0;
        let k = kick_of(&df, r.u);
        worst_mass = worst_mass.max((m1 - m0).abs());
        for a in 0..3 {
            worst_mom = worst_mom.max((j1[a] - j0[a] - rho * k[a]).abs());
        }
    }
    println!(
        "conservation of the open formulas over 400 random collisions (with and without force, blend, WALE):"
    );
    println!("  max |sum df* - sum df|               {worst_mass:.2e}   (tolerance {TOL:.0e})");
    println!("  max |j* - j - rho k|, k = u - w       {worst_mom:.2e}   (tolerance {TOL:.0e})");
    assert!(worst_mass < TOL && worst_mom < TOL);
}

/// What the collision changed, summed exactly: `sum_q w_q (out[q] - df[q]) - target` with
/// `w_q = c_q[axis]`, or 1 for the mass (`axis` = None). The partial sums are kept as a
/// list of non-overlapping doubles (error-free transformations).
fn exact_change(df: &[f64; 27], out: &[f64; 27], axis: Option<usize>, target: f64) -> f64 {
    let mut parts: Vec<f64> = Vec::new();
    let mut add = |mut x: f64| {
        let mut kept = Vec::with_capacity(parts.len() + 1);
        for &y in parts.iter() {
            let (hi, lo) = {
                let s = x + y;
                let bb = s - x;
                (s, (x - (s - bb)) + (y - bb))
            };
            if lo != 0.0 {
                kept.push(lo);
            }
            x = hi;
        }
        kept.push(x);
        parts = kept;
    };
    for q in 0..Q {
        let w = axis.map_or(1.0, |a| C[q][a] as f64);
        add(w * out[q]);
        add(-w * df[q]);
    }
    add(-target);
    parts.iter().sum()
}

#[test]
fn correction_after_the_collision_restores_mass_and_momentum_and_changes_nothing_else() {
    // Spec section 6.1: the corrected result equals the open one up to rounding, and what
    // the collision changed adds up to no mass and to the momentum rho k (k = u - w, the
    // kick of `docs/spec/force.md` 2.2), without a systematic part.
    const TOL_DIFF: f64 = 5e-16;
    const TOL_RES: f64 = 4e-17;
    const TOL_MEAN: f64 = 0.02;
    let mut rng = SplitMix64(9);
    let n = 2000;
    let mut worst_diff = 0.0f64;
    // [mass, x, y, z] for the corrected and the open operator
    let (mut worst, mut mean) = ([[0.0f64; 4]; 2], [[0.0f64; 4]; 2]);
    for i in 0..n {
        let df = random_cell(&mut rng);
        let (p, grad) = random_setup(&mut rng, i);
        let fixed = cell::collide(&p, &df, grad.as_ref()).unwrap();
        let open = cell::collide_open(&p, &df, grad.as_ref()).unwrap();
        worst_diff = worst_diff.max(max_diff(&fixed.df, &open.df));
        // the density the kernel multiplies the kick with
        let rho = 1.0 + cell::raw_moments(&df)[0];
        let kick = kick_of(&df, fixed.u);
        for (k, out) in [&fixed.df, &open.df].into_iter().enumerate() {
            for m in 0..4 {
                let e = if m == 0 {
                    exact_change(&df, out, None, 0.0)
                } else {
                    exact_change(&df, out, Some(m - 1), rho * kick[m - 1])
                };
                worst[k][m] = worst[k][m].max(e.abs());
                mean[k][m] += e / n as f64;
            }
        }
    }
    let unit = 2.0f64.powi(-54);
    println!("correction after the collision over {n} random collisions (|u| up to 0.2):");
    println!(
        "  max |corrected - open| over the 27 values   {worst_diff:.2e}   (tolerance {TOL_DIFF:.0e})"
    );
    for (k, name) in ["corrected", "open     "].iter().enumerate() {
        println!(
            "  {name}  max residual: mass {:.2e}, momentum {:.2e} {:.2e} {:.2e}{}",
            worst[k][0],
            worst[k][1],
            worst[k][2],
            worst[k][3],
            if k == 0 {
                format!("   (tolerance {TOL_RES:.0e})")
            } else {
                String::new()
            }
        );
        println!(
            "  {name}  mean residual in 2^-54: mass {:+.3}, momentum {:+.3} {:+.3} {:+.3}{}",
            mean[k][0] / unit,
            mean[k][1] / unit,
            mean[k][2] / unit,
            mean[k][3] / unit,
            if k == 0 {
                format!("   (tolerance {TOL_MEAN} in size)")
            } else {
                String::new()
            }
        );
    }
    assert!(worst_diff < TOL_DIFF);
    for m in 0..4 {
        assert!(worst[0][m] < TOL_RES, "residual {m}: {:e}", worst[0][m]);
        assert!(
            mean[0][m].abs() < TOL_MEAN * unit,
            "residual {m}: mean {:e}",
            mean[0][m]
        );
    }
}

#[test]
fn raw_moments_match_plain_sums() {
    const TOL: f64 = 5e-16;
    let mut rng = SplitMix64(3);
    let mut worst = 0.0f64;
    for _ in 0..200 {
        let df = random_cell(&mut rng);
        let got = cell::raw_moments(&df);
        let mut want = [0.0f64; 10];
        let pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
        for q in 0..Q {
            let c = C[q].map(|v| v as f64);
            want[0] += df[q];
            for a in 0..3 {
                want[1 + a] += c[a] * df[q];
            }
            for (k, (a, b)) in pairs.iter().enumerate() {
                want[4 + k] += c[*a] * c[*b] * df[q];
            }
        }
        for k in 0..10 {
            worst = worst.max((got[k] - want[k]).abs());
        }
    }
    println!(
        "raw moments (class-wise summation) vs plain sums: max difference {worst:.2e} (tolerance {TOL:.0e})"
    );
    assert!(worst < TOL);
}

/// Central moment of order (a, b, c) of the full distribution f = df + w about velocity u.
fn central_moment(df: &[f64; 27], u: [f64; 3], order: [i32; 3]) -> f64 {
    (0..Q)
        .map(|q| {
            let mut t = df[q] + W[q];
            for a in 0..3 {
                t *= (C[q][a] as f64 - u[a]).powi(order[a]);
            }
            t
        })
        .sum()
}

#[test]
fn post_collision_state_has_zero_higher_cumulants() {
    // Spec section 5: third and fifth order central moments vanish, fourth and sixth order
    // ones are the products of second-order ones that make the cumulants zero.
    const TOL: f64 = 2e-15;
    let mut rng = SplitMix64(4);
    let (mut worst3, mut worst4, mut worst5, mut worst6, mut worst1) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..200 {
        let df = random_cell(&mut rng);
        let mut p = Params::new(rng.range(1e-3, 0.2), R_ZETA);
        p.sigma = 0.9;
        if i % 2 == 1 {
            let a = [0; 3].map(|_| rng.range(-1e-3, 1e-3));
            p.force = ForceStep::uniform(a, a);
        }
        let grad = random_gradients(&mut rng, 0.02);
        let r = cell::collide(&p, &df, Some(&grad)).unwrap();
        let rho = 1.0 + r.drho;
        let k = |a, b, c| central_moment(&r.df, r.u, [a, b, c]);
        // first order: zero, the distribution is centred on u (`docs/spec/force.md` 2.2)
        for a in 0..3 {
            let mut o = [0; 3];
            o[a] = 1;
            worst1 = worst1.max(central_moment(&r.df, r.u, o).abs());
        }
        for o in [
            [2, 1, 0],
            [2, 0, 1],
            [1, 2, 0],
            [0, 2, 1],
            [1, 0, 2],
            [0, 1, 2],
            [1, 1, 1],
        ] {
            worst3 = worst3.max(central_moment(&r.df, r.u, o).abs());
        }
        for o in [[1, 2, 2], [2, 1, 2], [2, 2, 1]] {
            worst5 = worst5.max(central_moment(&r.df, r.u, o).abs());
        }
        let (k200, k020, k002) = (k(2, 0, 0), k(0, 2, 0), k(0, 0, 2));
        let (k110, k101, k011) = (k(1, 1, 0), k(1, 0, 1), k(0, 1, 1));
        let (k220, k202, k022) = (k(2, 2, 0), k(2, 0, 2), k(0, 2, 2));
        let (k211, k121, k112) = (k(2, 1, 1), k(1, 2, 1), k(1, 1, 2));
        worst4 = worst4.max((k220 - (k200 * k020 + 2.0 * k110 * k110) / rho).abs());
        worst4 = worst4.max((k202 - (k200 * k002 + 2.0 * k101 * k101) / rho).abs());
        worst4 = worst4.max((k022 - (k020 * k002 + 2.0 * k011 * k011) / rho).abs());
        worst4 = worst4.max((k211 - (k200 * k011 + 2.0 * k110 * k101) / rho).abs());
        worst4 = worst4.max((k121 - (k020 * k101 + 2.0 * k110 * k011) / rho).abs());
        worst4 = worst4.max((k112 - (k002 * k110 + 2.0 * k101 * k011) / rho).abs());
        let k222 = (k200 * k022
            + k020 * k202
            + k002 * k220
            + 4.0 * (k011 * k211 + k101 * k121 + k110 * k112))
            / rho
            - (16.0 * k110 * k101 * k011
                + 4.0 * (k101 * k101 * k020 + k011 * k011 * k200 + k110 * k110 * k002)
                + 2.0 * k200 * k020 * k002)
                / (rho * rho);
        worst6 = worst6.max((k(2, 2, 2) - k222).abs());
    }
    println!(
        "post-collision central moments of 200 random cells, absolute residuals (tolerance {TOL:.0e}):"
    );
    println!("  first order (zero)                   {worst1:.2e}");
    println!("  third order (7 moments) vs 0         {worst3:.2e}");
    println!("  fourth order vs definition           {worst4:.2e}");
    println!("  fifth order (3 moments) vs 0         {worst5:.2e}");
    println!("  sixth order vs definition            {worst6:.2e}");
    assert!(worst1 < TOL && worst3 < TOL && worst4 < TOL && worst5 < TOL && worst6 < TOL);
}

#[test]
fn collision_depends_on_the_raw_moments_only() {
    // Two distributions with the same ten raw moments but different higher moments collide
    // to the same result: the operator replaces everything above second order.
    const TOL: f64 = 5e-16;
    let mut rng = SplitMix64(5);
    let mut worst = 0.0f64;
    let mut apart = 0.0f64;
    for _ in 0..100 {
        let df = random_cell(&mut rng);
        let mo = cell::raw_moments(&df);
        let rho = 1.0 + mo[0];
        let u = [mo[1] / rho, mo[2] / rho, mo[3] / rho];
        // second central-moment deviations from the raw moments (spec section 3, no force)
        let m2 = [
            mo[4] - rho * u[0] * u[0],
            mo[5] - rho * u[1] * u[1],
            mo[6] - rho * u[2] * u[2],
            mo[7] - rho * u[0] * u[1],
            mo[8] - rho * u[0] * u[2],
            mo[9] - rho * u[1] * u[2],
        ];
        let twin = cell::reconstruct(mo[0], u, [0.0; 3], m2).unwrap();
        apart = apart.max(max_diff(&df, &twin));
        let mut p = Params::new(0.01, R_ZETA);
        p.sigma = 0.8;
        let grad = random_gradients(&mut rng, 0.02);
        let a = cell::collide(&p, &df, Some(&grad)).unwrap();
        let b = cell::collide(&p, &twin, Some(&grad)).unwrap();
        worst = worst.max(max_diff(&a.df, &b.df));
    }
    println!(
        "collide(df) vs collide(reconstruct(moments of df)): inputs differ by up to {apart:.2e}, \
         outputs by {worst:.2e} (tolerance {TOL:.0e})"
    );
    assert!(
        apart > 1e-4,
        "the twin distribution should differ from the original"
    );
    assert!(worst < TOL);
}

#[test]
fn density_gradient_enters_only_through_the_blend() {
    // Spec section 4.3: the density-gradient terms are part of N_FD, so they vanish with
    // sigma = 1 and act with sigma < 1 in proportion to u^3.
    let mut rng = SplitMix64(8);
    let (mut worst_sigma1, mut smallest_effect) = (0.0f64, f64::INFINITY);
    for _ in 0..100 {
        let df = random_cell(&mut rng);
        let mut with = random_gradients(&mut rng, 0.02);
        with.density = [0.03, -0.02, 0.025];
        let without = Gradients {
            density: [0.0; 3],
            ..with
        };
        let mut p = Params::new(0.01, R_ZETA);
        p.c_wale = 0.0;
        p.sigma = 1.0;
        p.use_grad = Some(true);
        let a = cell::collide(&p, &df, Some(&with)).unwrap();
        let b = cell::collide(&p, &df, Some(&without)).unwrap();
        worst_sigma1 = worst_sigma1.max(max_diff(&a.df, &b.df));
        p.sigma = 0.5;
        let a = cell::collide(&p, &df, Some(&with)).unwrap();
        let b = cell::collide(&p, &df, Some(&without)).unwrap();
        // expected size: (1 - sigma) (1 - omega) |u|^3 |grho| / omega, here about 1e-6
        if a.u.iter().all(|v| v.abs() > 0.05) {
            smallest_effect = smallest_effect.min(max_diff(&a.df, &b.df));
        }
    }
    println!(
        "density gradient: effect with sigma = 1 is {worst_sigma1:.2e} (must be below 1e-16), \
         smallest effect with sigma = 0.5 and |u_a| > 0.05 is {smallest_effect:.2e} (must exceed 1e-9)"
    );
    assert!(worst_sigma1 < 1e-16);
    assert!(smallest_effect > 1e-9);
}

#[test]
fn wale_matches_pow_form_and_known_values() {
    let mut rng = SplitMix64(6);
    let mut worst = 0.0f64;
    for _ in 0..200 {
        let g = random_gradients(&mut rng, 0.05).velocity;
        let got = cell::wale(&g, 0.325);
        // spec section 8 with powf, g_ij = G[j][i]
        let gg = |i: usize, j: usize| g[j][i];
        let mut sdsd = 0.0;
        let mut ss = 0.0;
        let g2 = |i: usize, j: usize| (0..3).map(|k| gg(i, k) * gg(k, j)).sum::<f64>();
        let tr = g2(0, 0) + g2(1, 1) + g2(2, 2);
        for i in 0..3 {
            for j in 0..3 {
                let s = (gg(i, j) + gg(j, i)) / 2.0;
                let sd = (g2(i, j) + g2(j, i)) / 2.0 - if i == j { tr / 3.0 } else { 0.0 };
                ss += s * s;
                sdsd += sd * sd;
            }
        }
        let want = 0.325f64.powi(2) * sdsd.powf(1.5) / (ss.powf(2.5) + sdsd.powf(1.25) + 1e-30);
        worst = worst.max((got - want).abs() / want);
    }
    // pure shear du_x/dy: g g = 0, so the model gives exactly nothing (laminar shear layers
    // and the Couette test below stay untouched)
    let w = 0.01;
    let shear = [[0.0, 0.0, 0.0], [w, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let nu_shear = cell::wale(&shear, 0.325);
    // solid-body rotation about z with angular velocity w: S = 0 and Sd Sd = (2/3) w^4, so
    // nu_t = C_w^2 (2/3)^(1/4) w (WALE is not zero for pure rotation)
    let rot = [[0.0, w, 0.0], [-w, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let nu_rot = cell::wale(&rot, 0.325);
    let want_rot = 0.325f64 * 0.325 * (2.0f64 / 3.0).powf(0.25) * w;
    // no motion at all
    let nu_zero = cell::wale(&[[0.0; 3]; 3], 0.325);
    println!(
        "WALE: sqrt form vs powf form over 200 random gradients, max relative difference {worst:.2e} (tolerance 1e-12)"
    );
    println!(
        "WALE: pure shear nu_t = {nu_shear:e} (must be 0), zero gradient nu_t = {nu_zero:e} (must be 0)"
    );
    println!(
        "WALE: solid-body rotation nu_t = {nu_rot:.12e}, analytic C_w^2 (2/3)^(1/4) w = {want_rot:.12e}, \
         relative difference {:.1e} (tolerance 1e-13)",
        (nu_rot / want_rot - 1.0).abs()
    );
    assert!(worst < 1e-12);
    assert_eq!(nu_shear, 0.0);
    assert_eq!(nu_zero, 0.0);
    assert!((nu_rot / want_rot - 1.0).abs() < 1e-13);
}

#[test]
fn fixed_point_slots_round_to_nearest_and_round_trip() {
    let mut rng = SplitMix64(7);
    for frac in [20u8, 40, 52, 56, 60, 62] {
        let storage = Storage::Fx64 { frac };
        let scale = (1u64 << frac) as f64;
        let limit = 2f64.powi(62 - frac as i32).min(4.0);
        // values -> slots: nearest integer, ties to even
        let values: Vec<f64> = (0..4096)
            .map(|_| rng.range(-limit, limit) * rng.unit().powi(8))
            .collect();
        let mut slots = vec![0u64; values.len()];
        cell::encode(storage, &values, &mut slots).unwrap();
        let mut bad = 0;
        for (v, s) in values.iter().zip(&slots) {
            let want = (v * scale).round_ties_even() as i64;
            bad += (*s as i64 != want) as usize;
        }
        assert_eq!(bad, 0, "frac {frac}: encode is not round-to-nearest-even");
        // slots -> values: exact division by 2^frac
        let mut back = vec![0.0f64; slots.len()];
        cell::decode(storage, &slots, &mut back).unwrap();
        for (b, s) in back.iter().zip(&slots) {
            assert_eq!(
                b.to_bits(),
                ((*s as i64) as f64 / scale).to_bits(),
                "frac {frac}: decode"
            );
        }
        // any slot an fp64 can hold exactly survives decode + encode unchanged
        let ints: Vec<u64> = (0..4096)
            .map(|_| {
                let mag = (rng.next_u64() >> 11) as i64 >> (rng.next_u64() % 40);
                (if rng.next_u64() & 1 == 0 { mag } else { -mag }) as u64
            })
            .collect();
        let mut vals = vec![0.0f64; ints.len()];
        cell::decode(storage, &ints, &mut vals).unwrap();
        let mut again = vec![0u64; ints.len()];
        cell::encode(storage, &vals, &mut again).unwrap();
        let moved = ints.iter().zip(&again).filter(|(a, b)| a != b).count();
        assert_eq!(
            moved,
            0,
            "frac {frac}: store(load(i)) != i for {moved} of {} slots",
            ints.len()
        );
    }
    println!(
        "fx64 slots: encode is round-to-nearest-even, decode is exact, store(load(i)) == i for |i| < 2^53 (frac 20..62)"
    );
}

#[test]
fn bad_parameters_are_rejected_with_a_message() {
    let df = [0.0f64; 27];
    let mut p = Params::new(0.01, R_ZETA);
    p.sigma = 1.5;
    let e = cell::collide(&p, &df, None).unwrap_err();
    assert_eq!(e.code, -1);
    assert!(e.message.contains("sigma"), "{}", e.message);
    let p = Params::new(-0.1, R_ZETA);
    let e = cell::collide(&p, &df, None).unwrap_err();
    assert!(e.message.contains("nu"), "{}", e.message);
    let p = Params::new(f64::NAN, R_ZETA);
    assert!(cell::collide(&p, &df, None).is_err());
    let p = Params::new(0.01, -1.0);
    let e = cell::collide(&p, &df, None).unwrap_err();
    assert!(e.message.contains("r_zeta"), "{}", e.message);
}
