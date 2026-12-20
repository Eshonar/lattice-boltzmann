//! The integer path (`lbm_comp::int`, `docs/spec/compressible.md` 17) against the fp64
//! reference: the collision, the macroscopic pass and the carried energy flux; exact
//! conservation; no overflow inside the operating range.

mod support;

use lbm_comp::int::{
    self, BITS, CellScalars, FaceScalars, IntConsts, IntForce, IntGrad, coefficients, fix, range,
    to_f64,
};
use lbm_comp::{CellExtras, CompParams, ENERGY_NONE, ForceStep, collide_at, equilibrium, rho_pow};
use lbm_core::{C, Q};
use lbm_ref::fx::{clear_overflow, take_overflow};
use lbm_ref::{Gradients, Lattice, wale};
use support::{Rng, force_cases, force_step, random_centre};

/// A value near `x` that both formats hold exactly: on the grid of `2^-60` with at most 53
/// significant bits. Returns the integer and the fp64.
fn on_grid(x: f64) -> (i64, f64) {
    let mut v = fix(x).expect("inside the range");
    let bits = 64 - v.unsigned_abs().leading_zeros();
    if bits > 53 {
        let drop = bits - 53;
        let mag = (v.unsigned_abs() >> drop) << drop;
        v = if v < 0 { -(mag as i64) } else { mag as i64 };
    }
    let f = to_f64(v);
    assert_eq!(fix(f), Some(v));
    (v, f)
}

struct Case {
    df: [i64; Q],
    df_f: [f64; Q],
    grad: IntGrad,
    grad_f: Gradients<f64>,
    scalars: CellScalars,
    /// The body force of the step and the cell's centre, and the force of the cell in the
    /// integers (its values rounded to `2^-60` once, force.md 2.4).
    step: ForceStep,
    x: [f64; 3],
    force: IntForce,
}

/// A state near the theta equilibrium of a random density, velocity and temperature, with
/// a random non-equilibrium part, gradient, source, sensor viscosity and blend factor.
fn random_case(rng: &mut Rng, par: &CompParams, scale: [f64; 4]) -> Case {
    let [drho_max, u_max, neq, grad_max] = scale;
    random_case_in(rng, par, [-drho_max, drho_max], [u_max, neq, grad_max], false)
}

/// The share of the bound 1/4 that a second moment or a source may have at the density `rho`
/// (spec 17.5: `2 rho / 3` below `rho = 3/8`).
fn low_density_share(rho: f64) -> f64 {
    (rho * (8.0 / 3.0)).clamp(0.0, 1.0)
}

/// As [`random_case`], the density deviation uniform in `drho`; with `relative` the
/// non-equilibrium part shrinks with the density as the bound of R3 does.
fn random_case_in(
    rng: &mut Rng,
    par: &CompParams,
    drho: [f64; 2],
    scale: [f64; 3],
    relative: bool,
) -> Case {
    let [u_max, neq, grad_max] = scale;
    let lat = Lattice::<f64>::new();
    let drho = 0.5 * (drho[0] + drho[1]) + 0.5 * (drho[1] - drho[0]) * rng.next();
    let neq = if relative { neq * low_density_share(1.0 + drho) } else { neq };
    let u = [0, 1, 2].map(|_| u_max * rng.next());
    let theta = 0.55 + 0.25 * rng.next();
    let eq = equilibrium(&lat, 1.0 + drho, &u, theta);
    let mut df = [0i64; Q];
    let mut df_f = [0.0; Q];
    for q in 0..Q {
        let (v, f) = on_grid(eq[q] + neq * lat.w[q] * rng.next());
        df[q] = v;
        df_f[q] = f;
    }
    let mut g = [[0i64; 3]; 3];
    let mut gf = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let (v, f) = on_grid(grad_max * rng.next());
            g[a][b] = v;
            gf[a][b] = f;
        }
    }
    let mut gr = [0i64; 3];
    let mut grf = [0.0; 3];
    for a in 0..3 {
        let (v, f) = on_grid(grad_max * rng.next());
        gr[a] = v;
        grf[a] = f;
    }
    let source = [0, 1, 2].map(|_| on_grid(0.01 * rng.next()).1);
    let trace = gf[0][0] + gf[1][1] + gf[2][2];
    let nu_t = if par.base.c_wale != 0.0 {
        wale(&gf, par.base.c_wale)
    } else {
        0.0
    };
    let zeta_a = if rng.next() > 0.5 { 0.05 * (rng.next() + 1.0) } else { 0.0 };
    let sigma = (0.5 + 0.5 * rng.next()).min(1.0);
    // no force, a constant or a changing uniform force on the common grid, or one of the
    // forces of the comparisons (a field, a rotating frame) at level 0 to 2: a_prev != a and
    // the matrices of fixedpoint.md 9 (row 4) included
    let accel = [0, 1, 2].map(|_| on_grid(1e-4 * rng.next()).1);
    let pick = (2.5 * (rng.next() + 1.0)) as usize;
    let step = match pick {
        0 => ForceStep::NONE,
        1 => ForceStep::uniform(accel, accel),
        2 => ForceStep::uniform(accel, accel.map(|v| on_grid(v * 0.5).1)),
        _ => {
            let forces = force_cases();
            let (_, now, prev) = &forces[3 + (pick & 1)];
            force_step(now, prev, (pick + 1) % 3)
        }
    };
    let x = random_centre(rng);
    Case {
        df,
        df_f,
        grad: IntGrad { u: g, rho: gr },
        grad_f: Gradients { u: gf, rho: grf },
        scalars: CellScalars {
            theta,
            nu: par.base.nu,
            nu_t,
            zeta_a,
            sigma,
            source,
            trace,
        },
        step,
        x,
        force: IntForce::of(&step, x),
    }
}

fn setups() -> Vec<(&'static str, CompParams)> {
    let air = CompParams::air(1.255e-4, 0.6);
    let mut viscous = CompParams::air(0.05, 1.0);
    viscous.base.c_wale = 0.0;
    let mut given = CompParams::air(1e-3, 0.6);
    given.base.omega2 = Some(1.2);
    let mut no_wale = CompParams::air(1e-5, 0.6);
    no_wale.base.c_wale = 0.0;
    vec![
        ("air, nu 1.255e-4, WALE", air),
        ("air, nu 0.05, no WALE", viscous),
        ("air, nu 1e-3, omega2 1.2", given),
        ("air, nu 1e-5, no WALE", no_wale),
    ]
}

#[test]
fn the_integer_collision_follows_the_fp64_collision() {
    let mut rng = Rng(0x5eed_1234_abcd_0001);
    println!("integer collision against lbm_comp::collide, 2000 states per setup:");
    for (name, par) in setups() {
        let (worst, worst_out, flagged) =
            collisions_against_fp64(&mut rng, name, &par, |rng| {
                random_case(rng, &par, [0.3, 0.4, 0.05, 0.02])
            });
        println!(
            "  {name:<28} largest |f* - fp64| {worst:.2e} (largest |f*| {worst_out:.2}; tolerance \
             2e-15), {flagged} with a range bit"
        );
        assert!(worst < 2e-15, "{name}: {worst:e}");
    }
}

/// The same below the floor of the density until 2026-12-12 (`rho` 1/16 to 3/8, spec 17.5),
/// the non-equilibrium part shrunk with the density as R3 is. The closure divides by `rho`
/// twice, so the rounding of its numerators grows as `1 / rho^2` (256 at the floor); the
/// tolerance is the one above times that factor.
#[test]
fn the_integer_collision_follows_the_fp64_collision_at_low_density() {
    let mut rng = Rng(0x5eed_1234_abcd_0002);
    println!("integer collision against lbm_comp::collide at rho 1/16 to 3/8, 2000 states per setup:");
    for (name, par) in setups() {
        let mut lowest = 1.0f64;
        let (worst, worst_out, flagged) =
            collisions_against_fp64(&mut rng, name, &par, |rng| {
                let c = random_case_in(rng, &par, [-0.9375, -0.625], [0.3, 0.05, 0.02], true);
                lowest = lowest.min(1.0 + to_f64(int::mass_and_momentum(&c.df).0));
                c
            });
        let tolerance = 2e-15 / (lowest * lowest);
        println!(
            "  {name:<28} largest |f* - fp64| {worst:.2e} (largest |f*| {worst_out:.2}; lowest \
             rho {lowest:.4}, tolerance {tolerance:.1e}), {flagged} with a range bit"
        );
        assert!(worst < tolerance, "{name}: {worst:e}");
    }
}

/// 2000 collisions of the states `make` gives, integer against fp64, with exact mass and
/// momentum: the largest difference, the largest value and the count with a range bit.
fn collisions_against_fp64(
    rng: &mut Rng,
    name: &str,
    par: &CompParams,
    mut make: impl FnMut(&mut Rng) -> Case,
) -> (f64, f64, usize) {
    let k = IntConsts::new();
    let lat = Lattice::<f64>::new();
    let par = *par;
    let mut worst = 0.0f64;
    let mut worst_out = 0.0f64;
    let mut flagged = 0;
    for i in 0..2000 {
        let c = make(rng);
        let use_grad = i % 4 != 0;
        let mut s = c.scalars;
        if !use_grad {
            s.nu_t = 0.0;
            s.trace = 0.0;
        }
        let s = &s;
        let (coef, bits) = coefficients(&par, s, &k);
        assert_eq!(bits, 0, "{name}: coefficients in range");
        clear_overflow();
        let out = int::collide(&c.df, &c.force, use_grad.then_some(&c.grad), &coef, &k);
        assert!(!take_overflow(), "{name}: overflow");
        if out.range != 0 {
            flagged += 1;
        }
        // exact conservation
        let (m0, j) = int::mass_and_momentum(&c.df);
        let (m1, j1) = int::mass_and_momentum(&out.f);
        assert_eq!(m0, m1, "{name}: mass");
        // the momentum the force gives: rho (U - W), none without a force (force.md 2.4)
        let rk = [0, 1, 2].map(|a| {
            if c.force.on { int::mul(out.u[a] - out.w[a], out.rho) } else { 0 }
        });
        for a in 0..3 {
            assert_eq!(j1[a], j[a] + rk[a], "{name}: momentum");
        }
        let ex = CellExtras {
            theta: s.theta,
            nu: s.nu,
            source: s.source,
            zeta_a: s.zeta_a,
            sigma: s.sigma,
        };
        let mut p = par;
        p.base.post_correction = true;
        let reference = collide_at(
            &lat,
            &c.df_f,
            &ex,
            use_grad.then_some(&c.grad_f),
            &c.step,
            c.x,
            &p,
        );
        for q in 0..Q {
            let d = (to_f64(out.f[q]) - reference.f[q]).abs();
            worst = worst.max(d);
            worst_out = worst_out.max(reference.f[q].abs());
        }
    }
    (worst, worst_out, flagged)
}

#[test]
fn nothing_overflows_inside_the_operating_range() {
    let k = IntConsts::new();
    let mut rng = Rng(0x0ff1_ce00_7777_0003);
    println!(
        "states inside the operating range (-15/16 <= drho <= 5/8, |u| <= 3/4, |N| and |S| <= \
         min(1/4, 2 rho / 3), |G| <= 4/3), 200000 per setup, half of them with the \
         non-equilibrium part and the source scaled with the density:"
    );
    for (name, par) in setups() {
        let (mut inside, mut overflowed) = (0, 0);
        // the inside states by density: below 3/8 (the floor until 2026-12-12) and below 1/8
        let (mut low, mut lowest) = (0, 0);
        // the states given an eddy viscosity up to the bound, and those of them above 1/8
        // (the bound until 2026-12-17) that are inside
        let (mut viscous, mut above) = (0, 0);
        for i in 0..200_000 {
            let relative = i % 2 == 1;
            let scale = [0.75, 1.5, 4.0 / 3.0];
            let mut c = random_case_in(&mut rng, &par, [-0.9375, 0.625], scale, relative);
            let rho = 1.0 + to_f64(int::mass_and_momentum(&c.df).0);
            let share = if relative { low_density_share(rho) } else { 1.0 };
            c.scalars.theta = 0.3 + 1.7 * (0.5 + 0.5 * rng.next());
            c.scalars.source = [0, 1, 2].map(|_| 0.25 * share * rng.next());
            c.scalars.zeta_a = 1.0 * (0.5 + 0.5 * rng.next());
            // a model's eddy viscosity up to the bound of R4 in every third state
            if i % 3 == 0 {
                c.scalars.nu_t = (int::NU_MAX - c.scalars.nu) * (0.5 + 0.5 * rng.next());
                viscous += 1;
            }
            let (coef, bits) = coefficients(&par, &c.scalars, &k);
            let m = int::macros(&c.df, &c.force, ENERGY_NONE, 0.6, &par, &k);
            clear_overflow();
            let out = int::collide(&c.df, &c.force, Some(&c.grad), &coef, &k);
            let over = take_overflow();
            let inside_range = bits == 0
                && m.range & (range::DENSITY | range::VELOCITY) == 0
                && out.range & (range::STRESS | range::VISCOSITY) == 0;
            if inside_range {
                inside += 1;
                low += usize::from(rho < 0.375);
                lowest += usize::from(rho < 0.125);
                above += usize::from(c.scalars.nu + c.scalars.nu_t > 0.125);
                if over {
                    overflowed += 1;
                }
            }
        }
        println!(
            "  {name:<28} {inside} inside R1 to R4 ({low} below rho = 3/8, {lowest} below 1/8; \
             {viscous} of all given nu_t up to the bound, {above} inside above 1/8), {overflowed} \
             overflowed (must be 0)"
        );
        assert_eq!(overflowed, 0, "{name}");
        assert!(low >= 2000 && lowest >= 200, "{name}: too few states of low density");
        assert!(above >= 1000, "{name}: too few states of high viscosity");
    }
}

#[test]
fn the_macroscopic_pass_takes_the_temperature_from_the_energy() {
    let k = IntConsts::new();
    let par = CompParams::air(1.255e-4, 0.6);
    let gamma = par.gamma;
    let mut rng = Rng(0x00ab_cdef_0101_0005);
    let mut worst = 0.0f64;
    for _ in 0..2000 {
        let c = random_case(&mut rng, &par, [0.3, 0.6, 0.02, 0.0]);
        let theta = 0.4 + 0.3 * (rng.next() + 1.0);
        // fp64 values of the same state
        let (m0, j) = int::mass_and_momentum(&c.df);
        let rho = 1.0 + to_f64(m0);
        let u = j.map(|v| to_f64(v) / rho);
        let ke = rho * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) * 0.5;
        let e = fix(rho * theta / (3.0 * (gamma - 1.0)) + ke).unwrap();
        let m = int::macros(&c.df, &IntForce::NONE, e, 0.123, &par, &k);
        worst = worst.max((m.theta - theta).abs());
        assert_eq!(m.e, e);
        assert!((m.a - m.theta / rho_pow(rho, gamma)).abs() < 1e-15);
        assert_eq!(m.range & range::THERMAL, 0);
        // without an energy: from the entropy variable, and the energy written
        let f = int::macros(&c.df, &IntForce::NONE, ENERGY_NONE, 0.9, &par, &k);
        let t = 0.9 * rho_pow(to_f64(int::density(m0, &k).0), gamma);
        assert!((f.theta - t).abs() < 1e-15);
        assert_ne!(f.e, ENERGY_NONE);
        let back = int::macros(&c.df, &IntForce::NONE, f.e, 0.0, &par, &k);
        assert!((back.theta - t).abs() < 1e-14);
    }
    println!("temperature from the energy against the fp64 state: largest difference {worst:.2e} (tolerance 1e-14)");
    assert!(worst < 1e-14);
}

#[test]
fn the_powers_of_the_density_follow_the_fp64_power() {
    // spec 17.3: rho^(p / q) and its inverse over R1, every gamma - 1 = p / q below 2 / 3 that
    // the kernels take
    let k = IntConsts::new();
    let mut worst = [0.0f64; 2];
    for q in 2..=8u32 {
        for p in (1..q).filter(|p| 3 * p < 2 * q) {
            for i in 0..=20_000 {
                let drho = int::R1_LOW.wrapping_neg() + ((int::R1_LOW + int::R1_HIGH) / 20_000) * i;
                let (rho, _) = int::density(drho, &k);
                let (y, z) = int::rho_powers(rho, p, q, &k);
                let want = to_f64(rho).powf(f64::from(p) / f64::from(q));
                worst[0] = worst[0].max((to_f64(y) / want - 1.0).abs());
                worst[1] = worst[1].max((to_f64(z) * want - 1.0).abs());
            }
        }
    }
    println!(
        "rho^(p / q), rho^(-p / q) in the integers against powf: largest relative differences {:.2e}, {:.2e} \
         (tolerance 1e-15)",
        worst[0], worst[1]
    );
    assert!(worst.iter().all(|&w| w < 1e-15));
    assert_eq!(int::rho_powers(k.one, 2, 5, &k).0, k.one);
}

#[test]
fn the_advection_follows_the_fp64_weights() {
    // spec 17.7: a product of three cubics, which the interpolation gives exactly, at random
    // points; without the limit it is the polynomial, with it one of the values around the
    // point where the polynomial leaves them
    let k = IntConsts::new();
    let mut rng = Rng(0x0adc_1234_5678_0009);
    let mut worst = 0.0f64;
    for _ in 0..5000 {
        let c: [[f64; 4]; 3] = [(); 3].map(|_| [0.8, 0.2 * rng.next(), 0.05 * rng.next(), 0.02 * rng.next()]);
        let value = |x: [f64; 3]| (0..3).map(|a| c[a][0] + x[a] * (c[a][1] + x[a] * (c[a][2] + x[a] * c[a][3]))).product::<f64>();
        let u = [0, 1, 2].map(|_| 0.75 * rng.next());
        let d = int::departure(&u.map(|v| fix(v).unwrap()), None);
        let node = |o: [i32; 3]| fix(value(o.map(f64::from))).unwrap();
        let got = to_f64(int::advect(&d, false, &k, node));
        worst = worst.max((got - value(u.map(|v| -v))).abs());
        let limited = int::advect(&d, true, &k, node);
        let around: Vec<i64> = (0..8)
            .map(|n| node([0, 1, 2].map(|a| (-u[a]).floor() as i32 + ((n >> a) & 1))))
            .collect();
        assert!(around.iter().any(|v| *v <= limited) && around.iter().any(|v| *v >= limited));
    }
    println!("advection of a cubic, integer against its value: largest difference {worst:.2e} (tolerance 1e-15)");
    assert!(worst < 1e-15);
    // a field without a gradient stays as it is, and a point beyond the bracket takes the node
    let far = [fix(-1.5).unwrap(), 0, 0];
    assert_eq!(int::advect(&far, true, &k, |_| 12_345), 12_345);
    assert_eq!(int::advect(&far, true, &k, |o| i64::from(o[0]) + 5), 4);
}

#[test]
fn the_carried_energy_flux_follows_the_fp64_sum() {
    let k = IntConsts::new();
    let lat = Lattice::<f64>::new();
    let mut rng = Rng(0x7777_0000_1111_0007);
    const PATH: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [1.0 / 3.0, 1.0 / 6.0, 1.0 / 3.0]];
    let mut worst = 0.0f64;
    for _ in 0..3000 {
        let axis = ((rng.next() + 1.0) * 1.5) as usize % 3;
        // post-collision values and entropy variables of the cells around the face: index by
        // (q, back) through a hash of the offsets
        let mut post = std::collections::HashMap::new();
        let mut get = |q: usize, side: bool, back: [i32; 3], rng: &mut Rng| -> ((i64, f64), f64) {
            *post.entry((q, side, back)).or_insert_with(|| {
                let (v, f) = on_grid(0.05 * lat.w[q] * rng.next());
                let a = on_grid(0.6 + 0.4 * rng.next()).1;
                ((v, f), a)
            })
        };
        let face = FaceScalars {
            a: on_grid(0.2 + 0.1 * rng.next()).1,
            c: on_grid(0.8 + 0.1 * rng.next()).1,
            u: [0, 1, 2].map(|_| on_grid(0.5 * rng.next()).1),
        };
        // fp64 sum of the reference (spec 6.4)
        let mut carried_f = 0.0;
        let mut table = Vec::new();
        for q in 0..Q {
            let c = C[q];
            if c[axis] == 0 {
                continue;
            }
            let sign = if c[axis] > 0 { 1.0 } else { -1.0 };
            let others: Vec<usize> = (0..3).filter(|&b| b != axis && c[b] != 0).collect();
            let unit = face.a
                + (face.u[0] * f64::from(c[0]) + face.u[1] * f64::from(c[1]))
                + face.u[2] * f64::from(c[2]);
            for subset in 0..(1usize << others.len()) {
                let mut back = [0i32; 3];
                let mut before = 0;
                for (i, &b) in others.iter().enumerate() {
                    if subset & (1 << i) != 0 {
                        back[b] = -c[b];
                        before += 1;
                    }
                }
                let ((v, f), a) = get(q, c[axis] > 0, back, &mut rng);
                table.push(((q, back), (v, a)));
                let fx = lat.w[q] + f;
                carried_f += PATH[others.len()][before] * sign * fx * (unit + face.c * a);
            }
        }
        let lookup: std::collections::HashMap<_, _> = table.into_iter().collect();
        let carried = int::carried(axis, &face, &k, |q, back| lookup[&(q, back)]).unwrap();
        worst = worst.max((to_f64(carried) - carried_f).abs());
    }
    println!("carried energy flux, integer against fp64: largest difference {worst:.2e} (tolerance 1e-15)");
    assert!(worst < 1e-15);
}

/// The first-order bound of the rounding of [`int::density`]'s series, in units of `2^-60`:
/// every product and every halving rounds by at most a half, the error of `p` doubles times `p`
/// in a square, that of `x` grows by `1 + p` in a factor.
fn quarter_inverse_bound(drho: f64) -> f64 {
    let (mut ex, mut ep) = (0.75, 0.5);
    let (mut x, mut p) = ((1.0 - drho) / 4.0, drho * drho);
    ex = ex * (1.0 + p) + x * ep + 0.5;
    x *= 1.0 + p;
    for _ in 0..int::SERIES_FACTORS - 2 {
        ep = 2.0 * p * ep + 0.5;
        p *= p;
        ex = ex * (1.0 + p) + x * ep + 0.5;
        x *= 1.0 + p;
    }
    ex
}

#[test]
fn the_quarter_inverse_follows_the_division() {
    // spec 17.3: 1 / (4 rho) of the series against the correctly rounded quotient over R1
    let k = IntConsts::new();
    let mut rng = Rng(0x0dd5_eed5_1234_0007);
    let (lo, hi) = (-int::R1_LOW, int::R1_HIGH);
    let exact = |drho: i64| -> i64 {
        let rho = i128::from(1i64 << BITS) + i128::from(drho);
        (((1i128 << (2 * BITS - 2)) + rho / 2) / rho) as i64
    };
    // by density: below 1/8, below 3/8 (the floor until 2026-12-12), the rest
    let mut worst = [(0u64, 0.0f64); 3];
    for i in 0..400_000usize {
        let drho = match i {
            0 => lo,
            1 => hi,
            2 => 0,
            3 => lo + 1,
            4 => -1,
            _ => {
                let t = 0.5 + 0.5 * rng.next();
                // every second one near the floor of the density
                let t = if i % 2 == 0 { t.powi(6) } else { t };
                let low_bits = ((0.5 + 0.5 * rng.next()) * 4096.0) as i64;
                (lo + (t * (hi - lo) as f64) as i64 + low_bits).clamp(lo, hi)
            }
        };
        let (rho, qinv) = int::density(drho, &k);
        let diff = (i128::from(qinv) - i128::from(exact(drho))).unsigned_abs() as u64;
        let bound = quarter_inverse_bound(to_f64(drho));
        // the quotient itself is rounded: half a unit more
        assert!(
            diff as f64 <= bound + 0.5,
            "drho {}: {diff} units, bound {bound}",
            to_f64(drho)
        );
        let bin = if rho < 1i64 << (BITS - 3) {
            0
        } else if rho < 3i64 << (BITS - 3) {
            1
        } else {
            2
        };
        worst[bin].0 = worst[bin].0.max(diff);
        worst[bin].1 = worst[bin].1.max(bound);
    }
    println!("1 / (4 rho) against the rounded quotient, in units of 2^-60 (largest, first-order bound):");
    for (name, (diff, bound)) in ["rho < 1/8", "1/8 <= rho < 3/8", "rho >= 3/8"].iter().zip(worst) {
        println!("  {name:<18} {diff:>3} {bound:>6.1}");
    }
}
