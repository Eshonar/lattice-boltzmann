//! `collide` against exact rational results from `tools/check_collision_spec.py`.
//!
//! `tools/fx_golden.py` evaluates the verified Python copy of the spec in exact rational
//! arithmetic and stores every number as a double-double. The inputs are dyadic, so they are
//! exact in fp64 and in double-double, and the differences measured here are the rounding
//! error of each number type inside the operator. The double-double result agreeing to 30
//! digits validates both the transcription of the spec and the ground-truth arithmetic.

mod common;

use common::*;
use lbm_core::Q;
use lbm_ref::fx::take_overflow;
use lbm_ref::{CellForce, Dd, Fx64, Gradients, Lattice, Params, Real, collide};

const DATA: &str = include_str!("data/golden_collide.txt");

#[derive(Clone, Debug, Default)]
struct Case {
    has_grad: bool,
    correction: bool,
    defect: bool,
    nu: Dd,
    omega2: Dd,
    sigma: Dd,
    acc: Vec<Dd>,
    grad: Vec<Dd>,
    grho: Vec<Dd>,
    df: Vec<Dd>,
    out: Vec<Dd>,
    drho: Dd,
    u: Vec<Dd>,
    mom: Vec<Dd>,
}

fn parse_values(tokens: &[&str]) -> Vec<Dd> {
    let word = |t: &str| f64::from_bits(u64::from_str_radix(t, 16).expect("hex word"));
    tokens
        .chunks(2)
        .map(|p| Dd::from_parts(word(p[0]), word(p[1])))
        .collect()
}

fn parse() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for line in DATA.lines() {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() || tokens[0].starts_with('#') {
            continue;
        }
        if tokens[0] == "case" {
            cases.push(Case {
                has_grad: tokens[2] == "1",
                correction: tokens[3] == "1",
                defect: tokens[4] == "1",
                ..Case::default()
            });
            continue;
        }
        let v = parse_values(&tokens[1..]);
        let c = cases.last_mut().expect("values before the first case");
        match tokens[0] {
            "nu" => c.nu = v[0],
            "omega2" => c.omega2 = v[0],
            "sigma" => c.sigma = v[0],
            "kick" => c.acc = v,
            "grad" => c.grad = v,
            "grho" => c.grho = v,
            "df" => c.df = v,
            "out" => c.out = v,
            "drho" => c.drho = v[0],
            "u" => c.u = v,
            "mom" => c.mom = v,
            other => panic!("unknown key {other}"),
        }
    }
    cases
}

/// Largest absolute error of populations, density, velocity and moments in number type `R`.
fn case_error<R: Real>(c: &Case, post: bool) -> f64 {
    let lat = Lattice::<R>::new();
    let r = |v: &Dd| R::from_dd(*v);
    let df: [R; Q] = std::array::from_fn(|q| r(&c.df[q]));
    let grad = Gradients {
        u: std::array::from_fn(|a| std::array::from_fn(|b| r(&c.grad[3 * a + b]))),
        rho: std::array::from_fn(|a| r(&c.grho[a])),
    };
    let acc: [R; 3] = std::array::from_fn(|a| r(&c.acc[a]));
    let par = Params {
        nu: r(&c.nu),
        bulk_ratio: R::from_ratio(2, 3),
        omega2: Some(r(&c.omega2)),
        sigma: r(&c.sigma),
        c_wale: R::zero(),
        galilean_correction: c.correction,
        fd_defect: c.defect,
        momentum_closure: false,
        rest_from_sum: false,
        post_correction: post,
    };
    let out = collide(
        &lat,
        &df,
        if c.has_grad { Some(&grad) } else { None },
        &CellForce::uniform(acc, acc),
        &par,
    );
    let mut worst = max_diff(&out.f, &c.out);
    worst = worst.max(diff(out.drho, c.drho));
    worst = worst.max(max_diff(&out.u, &c.u));
    worst.max(max_diff(&out.moments, &c.mom))
}

#[test]
fn inputs_are_exact_in_fp64() {
    let cases = parse();
    assert_eq!(cases.len(), 10);
    for c in &cases {
        let inputs = c.df.iter().chain(&c.grad).chain(&c.grho).chain(&c.acc);
        for v in inputs.chain([&c.nu, &c.sigma]) {
            assert_eq!(v.lo(), 0.0, "input {v:?} is not an fp64 value");
        }
        assert_eq!(
            (c.df.len(), c.out.len(), c.mom.len(), c.grho.len()),
            (Q, Q, Q, 3)
        );
    }
}

#[test]
fn collide_matches_exact_rational_results() {
    let cases = parse();
    // The exact result is the same with and without the correction of section 6.1, so both
    // settings are compared with the same vectors.
    println!(
        "case grad corr defect    post   dd            f64           f32           fx64.60 [ulp]"
    );
    let mut worst = [0.0f64; 4];
    for (i, c) in cases.iter().enumerate() {
        for post in [true, false] {
            take_overflow();
            let e = [
                case_error::<Dd>(c, post),
                case_error::<f64>(c, post),
                case_error::<f32>(c, post),
                case_error::<Fx64<60>>(c, post) / Fx64::<60>::ulp(),
            ];
            assert!(!take_overflow(), "fx64.60 overflowed in case {i}");
            println!(
                "{i:>4} {:>4} {:>4} {:>6} {:>7}   {:.3e}     {:.3e}     {:.3e}     {:.2}",
                c.has_grad as u8,
                c.correction as u8,
                c.defect as u8,
                post as u8,
                e[0],
                e[1],
                e[2],
                e[3]
            );
            for (w, v) in worst.iter_mut().zip(e) {
                *w = w.max(v);
            }
        }
    }
    println!(
        "worst: dd {:.3e} (tolerance 1e-30), f64 {:.3e} (2e-16), f32 {:.3e} (2e-7), \
         fx64.60 {:.2} ulp (32)",
        worst[0], worst[1], worst[2], worst[3]
    );
    assert!(worst[0] <= 1e-30, "dd error {:e}", worst[0]);
    assert!(worst[1] <= 2e-16, "f64 error {:e}", worst[1]);
    assert!(worst[2] <= 2e-7, "f32 error {:e}", worst[2]);
    assert!(worst[3] <= 32.0, "fx64.60 error {} ulp", worst[3]);
}
