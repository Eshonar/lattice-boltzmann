//! Reduction to the isothermal operator (spec section 10): with `theta = 1`,
//! `gamma = 1`, no source and no sensor the compressible collision performs the operations of
//! `lbm_ref::collide` and must give the same bits; a whole box must stay bit-identical to
//! `lbm_ref::Sim`.

use lbm_comp::{CellExtras, CompParams, CompSim, Force, ForceStep, collide_at, equilibrium};
use lbm_core::{C, Q};
use lbm_ref::{CellForce, Gradients, Lattice, Params, Sim};

/// xorshift64*: deterministic numbers in [-1, 1).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (v >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// The body forces of the single-cell comparison (`docs/spec/force.md` 2.4): none, a changing
/// uniform force, a position field and a rotating frame whose rate changes, at level 0 or 1.
fn force_steps() -> [ForceStep; 4] {
    let field = Force {
        a0: [1e-5, -4e-6, 2e-6],
        g: [[2e-7, 5e-8, 0.0], [-3e-8, -1e-7, 4e-8], [1e-8, 0.0, 6e-8]],
        x0: [6.0, 4.5, 3.0],
        m: [[0.0; 3]; 3],
    };
    let frame = |omega_z: f64| {
        Force::frame([0.0, -3e-6, 1e-6], [1e-4, -5e-5, omega_z], [2e-7, 0.0, 1e-6], [6.0, 4.0, 4.0])
    };
    [
        ForceStep::NONE,
        ForceStep::uniform([3e-5, -6e-5, 1e-5], [2e-5, -6e-5, 0.0]),
        ForceStep::new(&field, &Force::uniform(field.a0), 0).expect("field"),
        ForceStep::new(&frame(2e-4).at_level(1), &frame(1.99e-4).at_level(1), 1).expect("frame"),
    ]
}

fn variants() -> Vec<Params<f64>> {
    let mut out = Vec::new();
    for (nu, r, sigma, cw) in [
        (1e-5, 0.6, 0.98, 0.325),
        (1e-3, 0.6, 0.9, 0.0),
        (0.02, 2.0 / 3.0, 1.0, 0.0),
        (0.1, 0.6, 0.5, 0.325),
    ] {
        let mut p = Params::<f64>::new(nu, r);
        p.sigma = sigma;
        p.c_wale = cw;
        out.push(p);
    }
    let mut p = Params::<f64>::new(1e-4, 0.6);
    p.omega2 = Some(1.3);
    out.push(p);
    out
}

#[test]
fn single_cells_are_bit_identical() {
    let lat = Lattice::<f64>::new();
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut cells = 0;
    let mut differing = 0;
    let forces = force_steps();
    for base in variants() {
        let par = CompParams::isothermal(base);
        let ex = CellExtras::isothermal(&par);
        for k in 0..2000 {
            let rho = 1.0 + 0.1 * rng.next();
            let u = [0.2 * rng.next(), 0.2 * rng.next(), 0.2 * rng.next()];
            let mut df = lbm_ref::equilibrium(&lat, rho, &u);
            for v in df.iter_mut() {
                *v += 1e-3 * rng.next();
            }
            let mut g = Gradients::<f64>::zero();
            for a in 0..3 {
                for v in g.u[a].iter_mut() {
                    *v = 0.01 * rng.next();
                }
                g.rho[a] = 0.01 * rng.next();
            }
            // every kind of body force at a cell centre (force.md 2.4): the same kick, closure
            // and post-collision correction in both operators
            let step = forces[k % forces.len()];
            let x = [6.0 + 6.0 * rng.next(), 4.0 + 4.0 * rng.next(), 4.0 + 4.0 * rng.next()];
            let grad = if k % 5 == 0 { None } else { Some(&g) };
            let want = lbm_ref::collide(&lat, &df, grad, &CellForce::of(&step, x), &base);
            let got = collide_at(&lat, &df, &ex, grad, &step, x, &par);
            cells += 1;
            if (0..Q).any(|q| want.f[q].to_bits() != got.f[q].to_bits())
                || (0..3).any(|a| want.u[a].to_bits() != got.u[a].to_bits())
            {
                differing += 1;
            }
            assert_eq!(want.omega1.to_bits(), got.omega1.to_bits());
            assert_eq!(want.omega2.to_bits(), got.omega2.to_bits());
        }
    }
    println!(
        "isothermal reduction, single cells: {differing} of {cells} differ in any bit (tolerance 0)"
    );
    assert_eq!(differing, 0);
}

#[test]
fn box_is_bit_identical_to_lbm_ref() {
    let (nx, ny, nz) = (12, 10, 8);
    let mut base = Params::<f64>::new(2e-3, 0.6);
    base.sigma = 0.95;
    let mut reference = Sim::<f64>::new(nx, ny, nz, base).unwrap();
    let tau = std::f64::consts::TAU;
    reference.set_equilibrium(|x, y, z| {
        let (x, y, z) = (
            x as f64 / nx as f64,
            y as f64 / ny as f64,
            z as f64 / nz as f64,
        );
        (
            1.0 + 0.01 * (tau * x).sin() * (tau * z).cos(),
            [
                0.1 + 0.05 * (tau * y).sin(),
                0.05 * (tau * x).cos(),
                -0.03 * (tau * (x + y)).sin(),
            ],
        )
    });
    let mut comp = CompSim::new(nx, ny, nz, CompParams::isothermal(base));
    comp.populations_mut()
        .copy_from_slice(reference.populations());
    let steps = 60;
    for _ in 0..steps {
        reference.step();
        comp.step();
    }
    let mut differing = 0usize;
    for (a, b) in reference.populations().iter().zip(comp.populations()) {
        for q in 0..Q {
            if a[q].to_bits() != b[q].to_bits() {
                differing += 1;
            }
        }
    }
    println!(
        "isothermal reduction, {nx}x{ny}x{nz} box, {steps} steps: {differing} of {} values differ in any bit (tolerance 0)",
        nx * ny * nz * Q
    );
    assert_eq!(differing, 0);
}

#[test]
fn theta_equilibrium_is_a_fixed_point_with_the_right_moments() {
    let lat = Lattice::<f64>::new();
    let mut par = CompParams::air(1e-3, 0.6);
    par.sensor.on = false;
    let mut worst_fix = 0.0f64;
    let mut worst_mom = 0.0f64;
    for (rho, u, theta) in [
        (1.0, [0.0, 0.0, 0.0], 0.8),
        (1.1, [0.3, -0.1, 0.05], 1.2),
        (0.7, [0.45, 0.2, 0.0], 0.75),
    ] {
        let df = equilibrium(&lat, rho, &u, theta);
        // moments: sum c_a c_b f = rho (u_a u_b + delta_ab theta / 3)
        for a in 0..3 {
            for b in 0..3 {
                let mut s = 0.0;
                for q in 0..Q {
                    s += f64::from(C[q][a] * C[q][b]) * (df[q] + lat.w[q]);
                }
                let want = rho * (u[a] * u[b] + if a == b { theta / 3.0 } else { 0.0 });
                worst_mom = worst_mom.max((s - want).abs());
            }
        }
        let ex = CellExtras {
            theta,
            nu: 1e-3,
            source: [0.0; 3],
            zeta_a: 0.0,
            sigma: 1.0,
        };
        let out = collide_at(&lat, &df, &ex, None, &ForceStep::uniform([0.0; 3], [0.0; 3]), [0.0; 3], &par);
        for q in 0..Q {
            worst_fix = worst_fix.max((out.f[q] - df[q]).abs());
        }
    }
    println!(
        "theta equilibrium: second moments off by {worst_mom:.2e} (tol 1e-15), collision moves it by {worst_fix:.2e} (tol 1e-15)"
    );
    assert!(worst_mom < 1e-15);
    assert!(worst_fix < 1e-15);
}
