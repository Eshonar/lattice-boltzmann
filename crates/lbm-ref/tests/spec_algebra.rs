//! The algebraic checks marked "필수 검증" in `docs/spec/collision.md` (sections 5 and 6),
//! run in every number type. Each line of output gives the measured error and its tolerance.

mod common;

use common::*;
use lbm_core::{Q, W};
use lbm_ref::fx::take_overflow;
use lbm_ref::{
    CellForce,
    Dd, Fx64, Gradients, Lattice, Params, Real, backward, collide, collide_full, equilibrium,
    forward, mi, raw_moments,
};

/// The uniform force of this step and the last one: the kick k = a (force.md 2.2), the
/// acceleration the momentum grows by.
fn kick<R: Real>(a: &[R; 3]) -> CellForce<R> {
    CellForce::uniform(*a, *a)
}

const CASES: usize = 24;

/// Dyadic amplitudes, so every random input is exact in fixed point too.
const AMP_DF: f64 = 1.0 / 64.0;
const AMP_U: f64 = 1.0 / 8.0;
const AMP_GRAD: f64 = 1.0 / 128.0;
const AMP_ACC: f64 = 1.0 / 1024.0;

fn check(name: &str, ty: &str, measured: f64, tol: f64) {
    println!("{name:<52} {ty:<8} measured {measured:9.3e}   tolerance {tol:.1e}");
    assert!(
        measured <= tol,
        "{name} [{ty}]: measured {measured:e} exceeds tolerance {tol:e}"
    );
}

/// Parameters with exactly representable values and every feature switched on.
fn test_params<R: Real>(wale: bool) -> Params<R> {
    Params {
        nu: R::from_ratio(1, 32),
        bulk_ratio: R::from_ratio(2, 3),
        omega2: Some(R::from_ratio(11, 8)),
        sigma: R::from_ratio(15, 16),
        c_wale: if wale {
            R::from_ratio(21, 64)
        } else {
            R::zero()
        },
        galilean_correction: true,
        fd_defect: true,
        momentum_closure: false,
        rest_from_sum: false,
        post_correction: true,
    }
}

fn round_trip_error<R: Real>() -> f64 {
    let lat = Lattice::<R>::new();
    let mut rng = Rng::new(1);
    let mut worst = 0.0f64;
    for _ in 0..CASES {
        let df: [R; Q] = conv(&random_df(&mut rng, AMP_DF));
        let u: [R; 3] = conv(&random_vec(&mut rng, AMP_U));
        let back = backward(&lat, &forward(&lat, &df, &u), &u, None);
        worst = worst.max(max_diff(&back, &df));
    }
    worst
}

#[test]
fn transform_round_trip() {
    let name = "round trip: max |inverse(forward(df)) - df|";
    check(name, "f64", round_trip_error::<f64>(), 2e-16);
    check(name, "f32", round_trip_error::<f32>(), 1e-7);
    check(name, "dd", round_trip_error::<Dd>(), 1e-31);
    check(
        name,
        "fx64.60",
        round_trip_error::<Fx64<60>>(),
        32.0 * Fx64::<60>::ulp(),
    );
    assert!(!take_overflow());
}

/// With `u = j / rho` the transform must give vanishing first central moments and the second
/// moments of section 3.
fn direct_moment_error<R: Real>() -> f64 {
    let lat = Lattice::<R>::new();
    let mut rng = Rng::new(2);
    let mut worst = 0.0f64;
    for _ in 0..CASES {
        let df: [R; Q] = conv(&random_df(&mut rng, AMP_DF));
        let raw = raw_moments(&df);
        let rho = R::one() + raw.m0;
        let (j, p) = (raw.j, raw.p);
        let u = j.map(|v| v / rho);
        let m = forward(&lat, &df, &u);
        let diag = |p: R, a: usize| p - u[a].mul_int(2) * j[a] + rho * u[a] * u[a];
        let off = |p: R, a: usize, b: usize| p - u[a] * j[b] - u[b] * j[a] + rho * u[a] * u[b];
        let pairs = [
            (m[mi(0, 0, 0)], raw.m0),
            (m[mi(1, 0, 0)], R::zero()),
            (m[mi(0, 1, 0)], R::zero()),
            (m[mi(0, 0, 1)], R::zero()),
            (m[mi(2, 0, 0)], diag(p[0], 0)),
            (m[mi(0, 2, 0)], diag(p[1], 1)),
            (m[mi(0, 0, 2)], diag(p[2], 2)),
            (m[mi(1, 1, 0)], off(p[3], 0, 1)),
            (m[mi(1, 0, 1)], off(p[4], 0, 2)),
            (m[mi(0, 1, 1)], off(p[5], 1, 2)),
        ];
        for (got, want) in pairs {
            worst = worst.max(diff(got, want));
        }
    }
    worst
}

#[test]
fn direct_moments_match_transform() {
    let name = "moments: max |forward(df) - section 3 sums|";
    check(name, "f64", direct_moment_error::<f64>(), 2e-16);
    check(name, "f32", direct_moment_error::<f32>(), 1e-7);
    check(name, "dd", direct_moment_error::<Dd>(), 1e-31);
    check(
        name,
        "fx64.60",
        direct_moment_error::<Fx64<60>>(),
        32.0 * Fx64::<60>::ulp(),
    );
    assert!(!take_overflow());
}

/// Errors of the equilibrium checks: central moments `drho g g g`, fixed point without and
/// with gradient blending, and the higher moments `drho/9`, `drho/27` of section 5.
fn equilibrium_errors<R: Real>() -> [f64; 4] {
    let lat = Lattice::<R>::new();
    let g = [R::one(), R::zero(), R::from_ratio(1, 3)];
    let zero3 = CellForce::<R>::none();
    let zero_grad = Gradients::<R>::zero();
    let mut rng = Rng::new(3);
    let mut worst = [0.0f64; 4];
    for _ in 0..CASES {
        let rho = R::one() + R::from_f64(rng.uniform() / 16.0);
        let u: [R; 3] = conv(&random_vec(&mut rng, AMP_U));
        let feq = equilibrium(&lat, rho, &u);
        let m = forward(&lat, &feq, &u);
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let want = (rho - R::one()) * g[a] * g[b] * g[c];
                    worst[0] = worst[0].max(diff(m[mi(a, b, c)], want));
                }
            }
        }
        let plain = Params {
            sigma: R::one(),
            c_wale: R::zero(),
            ..test_params::<R>(false)
        };
        let out = collide(&lat, &feq, None, &zero3, &plain);
        worst[1] = worst[1]
            .max(max_diff(&out.f, &feq))
            .max(max_diff(&out.u, &u));
        let blended = collide(
            &lat,
            &feq,
            Some(&zero_grad),
            &zero3,
            &test_params::<R>(true),
        );
        worst[2] = worst[2].max(max_diff(&blended.f, &feq));
        let ninth = out.drho * R::from_ratio(1, 9);
        let twenty_seventh = out.drho * R::from_ratio(1, 27);
        for idx in [mi(2, 2, 0), mi(2, 0, 2), mi(0, 2, 2)] {
            worst[3] = worst[3].max(diff(out.moments[idx], ninth));
        }
        worst[3] = worst[3].max(diff(out.moments[mi(2, 2, 2)], twenty_seventh));
        for idx in [mi(2, 1, 1), mi(1, 2, 1), mi(1, 1, 2)] {
            worst[3] = worst[3].max(diff(out.moments[idx], R::zero()));
        }
    }
    worst
}

#[test]
fn equilibrium_is_a_fixed_point() {
    let names = [
        "equilibrium: max |central moments - drho g g g|",
        "equilibrium: max |collide(feq) - feq|",
        "equilibrium: same with zero gradient, blend, WALE",
        "equilibrium: 4th = drho/9, 6th = drho/27, 211 = 0",
    ];
    let run = |ty: &str, errs: [f64; 4], tol: f64| {
        for (name, e) in names.iter().zip(errs) {
            check(name, ty, e, tol);
        }
    };
    run("f64", equilibrium_errors::<f64>(), 3e-16);
    run("f32", equilibrium_errors::<f32>(), 2e-7);
    run("dd", equilibrium_errors::<Dd>(), 1e-31);
    run(
        "fx64.60",
        equilibrium_errors::<Fx64<60>>(),
        64.0 * Fx64::<60>::ulp(),
    );
    assert!(!take_overflow());
}

/// Mass error and momentum error of a collision with gradient, force and WALE. `post`
/// switches the correction of section 6.1.
fn conservation_errors<R: Real>(post: bool) -> [f64; 2] {
    let lat = Lattice::<R>::new();
    let mut rng = Rng::new(4);
    let mut worst = [0.0f64; 2];
    for trial in 0..CASES {
        let df: [R; Q] = conv(&random_df(&mut rng, AMP_DF));
        let grad: Gradients<R> = conv_grad(&random_gradients(&mut rng, AMP_GRAD));
        let acc_f64 = if trial % 2 == 1 {
            random_vec(&mut rng, AMP_ACC)
        } else {
            [0.0; 3]
        };
        let acc: [R; 3] = conv(&acc_f64);
        let par = Params {
            post_correction: post,
            ..test_params::<R>(trial % 3 == 0)
        };
        let out = collide(&lat, &df, Some(&grad), &kick(&acc), &par);
        let (m0, j0) = mass_momentum_dd(&df);
        let (m1, j1) = mass_momentum_dd(&out.f);
        let rho = Dd::ONE + m0;
        worst[0] = worst[0].max((m1 - m0).abs().to_f64());
        for a in 0..3 {
            let want = j0[a] + rho * acc[a].to_dd();
            worst[1] = worst[1].max((j1[a] - want).abs().to_f64());
        }
    }
    worst
}

#[test]
fn collision_conserves_mass_and_adds_rho_a_momentum() {
    let names = [
        "conservation: max |sum f* - sum f|",
        "conservation: max |j* - (j + rho a)|",
    ];
    let run = |ty: &str, errs: [f64; 2], tol: f64| {
        for (name, e) in names.iter().zip(errs) {
            check(name, ty, e, tol);
        }
    };
    // Section 6 asks for this check without the correction of section 6.1, so that
    // conservation is shown to be a property of the formulas.
    run("f64", conservation_errors::<f64>(false), 3e-16);
    run("f32", conservation_errors::<f32>(false), 2e-7);
    run("dd", conservation_errors::<Dd>(false), 1e-31);
    run(
        "fx64.60",
        conservation_errors::<Fx64<60>>(false),
        64.0 * Fx64::<60>::ulp(),
    );
    assert!(!take_overflow());
}

/// Largest difference between the collision with and without the correction of section 6.1.
fn correction_difference<R: Real>() -> f64 {
    let lat = Lattice::<R>::new();
    let mut rng = Rng::new(9);
    let mut worst = 0.0f64;
    for trial in 0..CASES {
        let df: [R; Q] = conv(&random_df(&mut rng, AMP_DF));
        let grad: Gradients<R> = conv_grad(&random_gradients(&mut rng, AMP_GRAD));
        let acc: [R; 3] = conv(&if trial % 2 == 1 {
            random_vec(&mut rng, AMP_ACC)
        } else {
            [0.0; 3]
        });
        let run = |post: bool| {
            let par = Params {
                post_correction: post,
                ..test_params::<R>(trial % 3 == 0)
            };
            collide(&lat, &df, Some(&grad), &kick(&acc), &par).f
        };
        worst = worst.max(max_diff(&run(true), &run(false)));
    }
    worst
}

#[test]
fn correction_changes_nothing_in_exact_arithmetic() {
    let name = "correction on - correction off: max |f* difference|";
    // double-double stands in for exact arithmetic; the other types differ by rounding only
    check(name, "dd", correction_difference::<Dd>(), 1e-30);
    check(name, "f64", correction_difference::<f64>(), 3e-16);
    check(name, "f32", correction_difference::<f32>(), 2e-7);
    check(
        name,
        "fx64.60",
        correction_difference::<Fx64<60>>(),
        64.0 * Fx64::<60>::ulp(),
    );
    assert!(!take_overflow());
}

#[test]
fn corrected_collision_leaves_only_the_rounding_of_the_correction() {
    // What is left after section 6.1 is the rounding of its own sums and of the final
    // `df + d`: no bias, and far less than the inverse transform leaves on its own. In fixed
    // point the sums are exact, so mass is conserved to the bit and each momentum component
    // is off by at most the odd bit of the halved residual plus the rounding of `rho a`.
    let names = [
        "correction on: max |sum f* - sum f|",
        "correction on: max |j* - (j + rho a)|",
    ];
    let run = |ty: &str, errs: [f64; 2], tol: [f64; 2]| {
        for ((name, e), t) in names.iter().zip(errs).zip(tol) {
            check(name, ty, e, t);
        }
    };
    run("f64", conservation_errors::<f64>(true), [3e-17, 3e-17]);
    run("f32", conservation_errors::<f32>(true), [2e-8, 2e-8]);
    run("dd", conservation_errors::<Dd>(true), [1e-32, 1e-32]);
    let ulp = Fx64::<60>::ulp();
    run(
        "fx64.60",
        conservation_errors::<Fx64<60>>(true),
        [0.0, 1.5 * ulp],
    );
    assert!(!take_overflow());
}

/// Residuals of the full-central-moment definition at the end of section 5, evaluated in
/// double-double on the moments that `collide::<R>` produced, and the error of
/// `forward(f*) == m*`.
fn definition_residuals<R: Real>() -> [f64; 2] {
    let lat = Lattice::<R>::new();
    let g = [Dd::ONE, Dd::ZERO, Dd::from_i64(1) / Dd::from_i64(3)];
    let mut rng = Rng::new(5);
    let mut worst = [0.0f64; 2];
    for trial in 0..CASES {
        let df: [R; Q] = conv(&random_df(&mut rng, AMP_DF));
        let grad: Gradients<R> = conv_grad(&random_gradients(&mut rng, AMP_GRAD));
        let acc: [R; 3] = conv(&random_vec(&mut rng, AMP_ACC));
        let out = collide(
            &lat,
            &df,
            Some(&grad),
            &kick(&acc),
            &test_params::<R>(trial % 2 == 0),
        );
        let m = out.moments.map(Real::to_dd);
        let rho = Dd::ONE + out.drho.to_dd();
        let k = |a: usize, b: usize, c: usize| m[mi(a, b, c)] + g[a] * g[b] * g[c];
        let two = Dd::from_f64(2.0);
        let four = Dd::from_f64(4.0);
        let sixteen = Dd::from_f64(16.0);
        let (k200, k020, k002) = (k(2, 0, 0), k(0, 2, 0), k(0, 0, 2));
        let (k110, k101, k011) = (k(1, 1, 0), k(1, 0, 1), k(0, 1, 1));
        let k222 = (k200 * k(0, 2, 2)
            + k020 * k(2, 0, 2)
            + k002 * k(2, 2, 0)
            + four * (k011 * k(2, 1, 1) + k101 * k(1, 2, 1) + k110 * k(1, 1, 2)))
            / rho
            - (sixteen * k110 * k101 * k011
                + four * (k101 * k101 * k020 + k011 * k011 * k200 + k110 * k110 * k002)
                + two * k200 * k020 * k002)
                / (rho * rho);
        let residuals = [
            k(2, 2, 0) - (k200 * k020 + two * k110 * k110) / rho,
            k(2, 0, 2) - (k200 * k002 + two * k101 * k101) / rho,
            k(0, 2, 2) - (k020 * k002 + two * k011 * k011) / rho,
            k(2, 1, 1) - (k200 * k011 + two * k110 * k101) / rho,
            k(1, 2, 1) - (k020 * k101 + two * k110 * k011) / rho,
            k(1, 1, 2) - (k002 * k110 + two * k101 * k011) / rho,
            k(2, 2, 2) - k222,
        ];
        for r in residuals {
            worst[0] = worst[0].max(r.abs().to_f64());
        }
        // third and fifth order cumulants are zero
        for idx in [
            mi(2, 1, 0),
            mi(2, 0, 1),
            mi(1, 2, 0),
            mi(0, 2, 1),
            mi(1, 0, 2),
            mi(0, 1, 2),
            mi(1, 1, 1),
            mi(1, 2, 2),
            mi(2, 1, 2),
            mi(2, 2, 1),
        ] {
            worst[0] = worst[0].max(m[idx].abs().to_f64());
        }
        let again = forward(&lat, &out.f, &out.u);
        worst[1] = worst[1].max(max_diff(&again, &out.moments));
    }
    worst
}

#[test]
fn higher_moment_formulas_match_their_definition() {
    let names = [
        "higher moments: deviation formulas vs definition",
        "higher moments: max |forward(f*) - m*|",
    ];
    let run = |ty: &str, errs: [f64; 2], tol: f64| {
        for (name, e) in names.iter().zip(errs) {
            check(name, ty, e, tol);
        }
    };
    run("dd", definition_residuals::<Dd>(), 1e-31);
    run("f64", definition_residuals::<f64>(), 2e-16);
    run("f32", definition_residuals::<f32>(), 1e-7);
    run(
        "fx64.60",
        definition_residuals::<Fx64<60>>(),
        32.0 * Fx64::<60>::ulp(),
    );
    assert!(!take_overflow());
}

/// `collide_full(w + df) - w` against `collide(df)`.
fn full_form_error<R: Real>() -> f64 {
    let lat = Lattice::<R>::new();
    let mut rng = Rng::new(6);
    let mut worst = 0.0f64;
    for trial in 0..CASES {
        let df: [R; Q] = conv(&random_df(&mut rng, AMP_DF));
        let grad: Gradients<R> = conv_grad(&random_gradients(&mut rng, AMP_GRAD));
        let acc: [R; 3] = conv(&random_vec(&mut rng, AMP_ACC));
        let par = test_params::<R>(trial % 2 == 0);
        let grad = if trial % 4 == 3 { None } else { Some(&grad) };
        let dev = collide(&lat, &df, grad, &kick(&acc), &par);
        let mut full_in = df;
        for q in 0..Q {
            full_in[q] = lat.w[q] + df[q];
        }
        let full = collide_full(&lat, &full_in, grad, &kick(&acc), &par);
        for q in 0..Q {
            worst = worst.max(diff(full.f[q] - lat.w[q], dev.f[q]));
        }
        worst = worst.max(max_diff(&full.u, &dev.u));
        worst = worst.max(diff(full.rho - R::one(), dev.drho));
    }
    worst
}

#[test]
fn full_population_form_is_the_same_operator() {
    let name = "full form: max |collide_full(w+df) - w - collide(df)|";
    check(name, "dd", full_form_error::<Dd>(), 1e-30);
    // In fp64 the full form carries the rounding error of O(1) quantities.
    check(name, "f64", full_form_error::<f64>(), 1e-15);
    check(name, "f32", full_form_error::<f32>(), 1e-6);
}

#[test]
fn bulk_rate_follows_the_viscosity_ratio() {
    let lat = Lattice::<Dd>::new();
    let df = [Dd::ZERO; Q];
    let zero3 = CellForce::<Dd>::none();
    let mut par = Params::<Dd>::plain(0.02, 0.6);
    // r_zeta = 0.6 (air): zeta = 0.6 nu
    let out = collide(&lat, &df, None, &zero3, &par);
    let want = 1.0 / (4.5 * 0.6 * 0.02 + 0.5);
    check(
        "omega2 for r_zeta = 0.6",
        "dd",
        (out.omega2.to_f64() - want).abs(),
        1e-15,
    );
    // r_zeta = 2/3: omega2 == omega1
    par.bulk_ratio = Dd::from_ratio(2, 3);
    let out = collide(&lat, &df, None, &zero3, &par);
    let d = (out.omega1 - out.omega2).abs().to_f64();
    check("omega2 == omega1 for r_zeta = 2/3", "dd", d, 1e-31);
    // r_zeta = 5: omega2 = 1 / (9 zeta / 2 + 1/2) with zeta = 5 nu
    par.bulk_ratio = Dd::from_f64(5.0);
    let out = collide(&lat, &df, None, &zero3, &par);
    let want = 1.0 / (4.5 * 5.0 * 0.02 + 0.5);
    check(
        "omega2 for r_zeta = 5",
        "dd",
        (out.omega2.to_f64() - want).abs(),
        1e-15,
    );
    // an explicit omega2 wins
    par.omega2 = Some(Dd::from_f64(1.25));
    let out = collide(&lat, &df, None, &zero3, &par);
    assert_eq!(out.omega2.to_f64(), 1.25);
    let want1 = 1.0 / (3.0 * 0.02 + 0.5);
    check(
        "omega1 = 1 / (3 nu + 1/2)",
        "dd",
        (out.omega1.to_f64() - want1).abs(),
        1e-15,
    );
}

/// Largest error of `collide::<Fx64<F>>` against double-double on identical inputs, in
/// units of the last place, and whether any operation overflowed.
fn fixed_point_error<const F: u32>(wale: bool) -> (f64, bool) {
    let lat = Lattice::<Fx64<F>>::new();
    let lat_dd = Lattice::<Dd>::new();
    let mut rng = Rng::new(7);
    let mut worst = 0.0f64;
    take_overflow();
    for _ in 0..CASES {
        let df = random_df(&mut rng, AMP_DF);
        let grad = random_gradients(&mut rng, AMP_GRAD);
        let acc = random_vec(&mut rng, AMP_ACC);
        let fx = collide(
            &lat,
            &conv(&df),
            Some(&conv_grad(&grad)),
            &kick(&conv(&acc)),
            &test_params::<Fx64<F>>(wale),
        );
        let dd = collide(
            &lat_dd,
            &conv(&df),
            Some(&conv_grad(&grad)),
            &kick(&conv(&acc)),
            &test_params::<Dd>(wale),
        );
        worst = worst.max(max_diff(&fx.f, &dd.f));
    }
    (worst / Fx64::<F>::ulp(), take_overflow())
}

#[test]
fn fixed_point_collision_tracks_ground_truth() {
    // Inputs sit on a 2^-41 grid, so they are exact from 41 fractional bits on and the error
    // is the operator's own rounding.
    let results = [
        (44, fixed_point_error::<44>(false)),
        (48, fixed_point_error::<48>(false)),
        (56, fixed_point_error::<56>(false)),
        (60, fixed_point_error::<60>(false)),
        (61, fixed_point_error::<61>(false)),
    ];
    // The plain transcription rounds every product once, a few dozen of them feed each
    // output, so the error is some tens of units in the last place whatever the binary point.
    const TOL_ULP: f64 = 32.0;
    for (frac, (ulps, overflow)) in results {
        println!(
            "fx64.{frac}: max |collide - ground truth| = {ulps:.2} ulp = {:.3e}, overflow {overflow} \
             (tolerance {TOL_ULP} ulp, no overflow)",
            ulps / (1u64 << frac) as f64
        );
        assert!(
            ulps <= TOL_ULP && !overflow,
            "fx64.{frac}: {ulps} ulp, overflow {overflow}"
        );
    }
    let (ulps, overflow) = fixed_point_error::<60>(true);
    println!(
        "fx64.60 with WALE through f64: {ulps:.2} ulp, overflow {overflow} (tolerance {TOL_ULP} ulp)"
    );
    assert!(ulps <= TOL_ULP && !overflow);
    // With 20 fractional bits the inputs themselves are rounded; the result still stays
    // within a few units of that coarse grid.
    let (ulps20, _) = fixed_point_error::<20>(false);
    println!("fx64.20 (inputs rounded to 2^-20): {ulps20:.2} ulp (tolerance 64 ulp)");
    assert!(ulps20 < 64.0);
}

#[test]
fn weights_sum_to_one_in_every_type() {
    fn weight_sum<R: Real>() -> f64 {
        let lat = Lattice::<R>::new();
        let mut s = Dd::ZERO;
        for w in lat.w {
            s = s + w.to_dd();
        }
        (s - Dd::ONE).abs().to_f64()
    }
    check("sum of weights - 1", "f64", weight_sum::<f64>(), 1e-16);
    check("sum of weights - 1", "dd", weight_sum::<Dd>(), 1e-31);
    check(
        "sum of weights - 1",
        "fx64.60",
        weight_sum::<Fx64<60>>(),
        8.0 * Fx64::<60>::ulp(),
    );
    assert!((W.iter().sum::<f64>() - 1.0).abs() < 1e-15);
}
