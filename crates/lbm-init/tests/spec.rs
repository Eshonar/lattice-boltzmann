//! The reconstruction against the collision operator of `lbm-ref`, cell by cell: the checks
//! of `docs/spec/reconstruct.md` section 8 that need no time stepping.

mod common;

use common::*;
use lbm_init::Target;
use lbm_init::reconstruct::{self, Gradients, Rates};
use lbm_ref::{CellForce, Lattice, Params, Sim, collide, equilibrium, forward, mi};

fn random_gradients(rng: &mut Rng, amp: f64) -> Gradients {
    let mut g = Gradients::default();
    for a in 0..3 {
        for value in &mut g.u[a] {
            *value = amp * rng.uniform();
        }
        g.rho[a] = amp * rng.uniform();
    }
    g
}

fn ref_gradients(g: &Gradients) -> lbm_ref::Gradients<f64> {
    lbm_ref::Gradients { u: g.u, rho: g.rho }
}

#[test]
fn equilibrium_matches_the_reference() {
    let lat = Lattice::<f64>::new();
    let mut rng = Rng(1);
    let mut worst = 0.0f64;
    for _ in 0..200 {
        let drho = 0.05 * rng.uniform();
        let u = [
            0.2 * rng.uniform(),
            0.2 * rng.uniform(),
            0.2 * rng.uniform(),
        ];
        let mine = reconstruct::equilibrium(drho, &u);
        let theirs = equilibrium(&lat, 1.0 + drho, &u);
        for q in 0..27 {
            worst = worst.max((mine[q] - theirs[q]).abs());
        }
    }
    println!(
        "equilibrium: largest difference to lbm_ref::equilibrium {worst:.2e} (tolerance 2e-16)"
    );
    assert!(worst < 2e-16);
}

/// The post-collision state of the reference is a function of density, velocity and the
/// relaxed second moments alone. `populations` is that function.
#[test]
fn populations_are_the_post_collision_state_of_the_reference() {
    let lat = Lattice::<f64>::new();
    let mut rng = Rng(2);
    let mut worst = 0.0f64;
    for trial in 0..200 {
        let drho = 0.03 * rng.uniform();
        let u = [
            0.15 * rng.uniform(),
            0.15 * rng.uniform(),
            0.15 * rng.uniform(),
        ];
        let n: [f64; 6] = std::array::from_fn(|_| 3e-3 * rng.uniform());
        let kick = if trial % 2 == 0 {
            [0.0; 3]
        } else {
            [
                1e-4 * rng.uniform(),
                1e-4 * rng.uniform(),
                1e-4 * rng.uniform(),
            ]
        };
        let df = reconstruct::populations(drho, &u, &n, &kick);
        let par = Params {
            c_wale: 0.0,
            ..Params::new(0.003 + 0.02 * rng.unit(), 0.6)
        };
        // a uniform force whose two halves give this kick
        let c = collide(&lat, &df, None, &CellForce::uniform(kick, kick), &par);
        // density, velocity and first central moments as the collision reads them
        assert!((c.drho - drho).abs() < 1e-15);
        for a in 0..3 {
            assert!((c.u[a] - u[a]).abs() < 1e-15);
        }
        // The relaxed moments N* the collision arrived at, and the state they define. After
        // the collision the distribution is centred on u (`docs/spec/force.md` 2.2): the
        // stored convention without a kick.
        let third = c.drho / 3.0;
        let n_star = [
            c.moments[mi(2, 0, 0)] - third,
            c.moments[mi(0, 2, 0)] - third,
            c.moments[mi(0, 0, 2)] - third,
            c.moments[mi(1, 1, 0)],
            c.moments[mi(1, 0, 1)],
            c.moments[mi(0, 1, 1)],
        ];
        let back = reconstruct::populations(c.drho, &c.u, &n_star, &[0.0; 3]);
        for q in 0..27 {
            worst = worst.max((back[q] - c.f[q]).abs());
        }
    }
    println!(
        "populations(drho, u, N*) against the post-collision populations of lbm_ref::collide: \
         largest difference {worst:.2e} (tolerance 5e-16)"
    );
    assert!(worst < 5e-16);
}

#[test]
fn stored_state_has_the_given_second_moments_and_no_higher_cumulants() {
    let lat = Lattice::<f64>::new();
    let mut rng = Rng(3);
    let (mut e2, mut e3, mut e1) = (0.0f64, 0.0f64, 0.0f64);
    for _ in 0..100 {
        let drho = 0.03 * rng.uniform();
        let u = [
            0.15 * rng.uniform(),
            0.15 * rng.uniform(),
            0.15 * rng.uniform(),
        ];
        let grad = random_gradients(&mut rng, 0.01);
        let rates = Rates::new(0.01, 0.6, None, 0.0);
        let n = reconstruct::stored_stress(1.0 + drho, &u, &grad, &rates);
        let df = reconstruct::reconstruct(drho, &u, &grad, &[0.0; 3], &rates);
        let m = forward(&lat, &df, &u);
        let third = drho / 3.0;
        let second = [
            m[mi(2, 0, 0)] - third,
            m[mi(0, 2, 0)] - third,
            m[mi(0, 0, 2)] - third,
            m[mi(1, 1, 0)],
            m[mi(1, 0, 1)],
            m[mi(0, 1, 1)],
        ];
        for k in 0..6 {
            e2 = e2.max((second[k] - n[k]).abs());
        }
        for idx in [mi(1, 0, 0), mi(0, 1, 0), mi(0, 0, 1)] {
            e1 = e1.max(m[idx].abs());
        }
        // Third-order central moments equal the third-order cumulants; odd fifth order too.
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
            e3 = e3.max(m[idx].abs());
        }
    }
    println!(
        "forward transform of the stored state: first moments {e1:.2e}, second moments off by \
         {e2:.2e}, third and fifth order {e3:.2e} (tolerance 1e-15 each)"
    );
    assert!(e1 < 1e-15 && e2 < 1e-15 && e3 < 1e-15);
}

/// `reconstruct.md` section 3: over one step the stored stress N and the relaxed stress N*
/// differ by the flux term E. The stored stress satisfies N - N* = -E to rounding; the
/// finite-difference stress of the collision spec misses it by O(u^4) times the gradient.
#[test]
fn stored_stress_is_the_fixed_point_of_the_relaxation() {
    let lat = Lattice::<f64>::new();
    let mut rng = Rng(4);
    let mut fd_residuals = Vec::new();
    for speed in [0.05, 0.1, 0.2] {
        let (mut worst, mut worst_fd, mut size) = (0.0f64, 0.0f64, 0.0f64);
        for trial in 0..300 {
            let drho = 0.02 * rng.uniform();
            let rho = 1.0 + drho;
            let u = [
                speed * rng.uniform(),
                speed * rng.uniform(),
                speed * rng.uniform(),
            ];
            let grad = random_gradients(&mut rng, 0.01);
            let par = Params {
                sigma: 1.0,
                c_wale: 0.0,
                omega2: (trial % 3 == 0).then_some(1.0),
                ..Params::new(1e-4 + 0.03 * rng.unit(), 0.6)
            };
            let rates = rates_of(&par);
            let g = &grad.u;
            let mut e = [0.0; 6];
            let pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
            for (k, (a, b)) in pairs.into_iter().enumerate() {
                e[k] = rho / 3.0 * (g[a][b] + g[b][a]);
                if a == b {
                    e[k] -= 3.0 * rho * u[a] * u[a] * g[a][a] + u[a].powi(3) * grad.rho[a];
                }
            }
            for (fd, worst) in [(false, &mut worst), (true, &mut worst_fd)] {
                let n = if fd {
                    reconstruct::fd_stress(rho, &u, &grad, &rates)
                } else {
                    reconstruct::stored_stress(rho, &u, &grad, &rates)
                };
                let df = reconstruct::populations(drho, &u, &n, &[0.0; 3]);
                let c = collide(&lat, &df, None, &CellForce::none(), &par);
                let third = c.drho / 3.0;
                let n_star = [
                    c.moments[mi(2, 0, 0)] - third,
                    c.moments[mi(0, 2, 0)] - third,
                    c.moments[mi(0, 0, 2)] - third,
                    c.moments[mi(1, 1, 0)],
                    c.moments[mi(1, 0, 1)],
                    c.moments[mi(0, 1, 1)],
                ];
                for k in 0..6 {
                    *worst = worst.max((n[k] - n_star[k] + e[k]).abs());
                    size = size.max(e[k].abs());
                }
            }
        }
        println!(
            "velocity components up to {speed}: residual of N - N* = -E is {worst:.2e} for the \
             stored stress (tolerance 1e-16) and {worst_fd:.2e} for N^FD of the collision spec; \
             E up to {size:.2e}"
        );
        assert!(worst < 1e-16);
        fd_residuals.push(worst_fd);
    }
    let orders = [
        (fd_residuals[1] / fd_residuals[0]).log2(),
        (fd_residuals[2] / fd_residuals[1]).log2(),
    ];
    println!(
        "order of the N^FD residual in the velocity: {:.2}, {:.2} (expected 4, accepted 3.3 to 4.7)",
        orders[0], orders[1]
    );
    assert!(orders.iter().all(|o| (3.3..4.7).contains(o)));
}

/// `N^FD` here is the expression of collision spec section 4.3: a state built with it is
/// not changed by the blending of the collision when that sees the same gradients. For
/// the stored stress the blending moves the post-collision state by `1 - sigma` times the
/// O(u^4) difference of the two.
#[test]
fn blending_leaves_the_finite_difference_stress_unchanged() {
    let lat = Lattice::<f64>::new();
    let mut rng = Rng(5);
    let (mut worst_fd, mut worst_stored) = (0.0f64, 0.0f64);
    for _ in 0..100 {
        let drho = 0.02 * rng.uniform();
        let u = [
            0.1 * rng.uniform(),
            0.1 * rng.uniform(),
            0.1 * rng.uniform(),
        ];
        let grad = random_gradients(&mut rng, 0.01);
        let par = Params::<f64>::new(0.004, 0.6); // sigma 0.98, WALE on
        let rates = model_of(&par).rates(&grad.u);
        let g = ref_gradients(&grad);
        for (fd, worst) in [(true, &mut worst_fd), (false, &mut worst_stored)] {
            let n = if fd {
                reconstruct::fd_stress(1.0 + drho, &u, &grad, &rates)
            } else {
                reconstruct::stored_stress(1.0 + drho, &u, &grad, &rates)
            };
            let df = reconstruct::populations(drho, &u, &n, &[0.0; 3]);
            let blended = collide(&lat, &df, Some(&g), &CellForce::none(), &par);
            let kinetic = collide(
                &lat,
                &df,
                Some(&g),
                &CellForce::none(),
                &Params { sigma: 1.0, ..par },
            );
            for q in 0..27 {
                *worst = worst.max((blended.f[q] - kinetic.f[q]).abs());
            }
        }
    }
    println!(
        "post-collision populations with sigma = 0.98 against sigma = 1 (WALE on, velocity up \
         to 0.1, gradients up to 0.01): largest difference {worst_fd:.2e} from N^FD (tolerance \
         1e-16), {worst_stored:.2e} from the stored stress (tolerance 1e-8)"
    );
    assert!(worst_fd < 1e-16);
    assert!(worst_stored < 1e-8);
}

/// `reconstruct.md` section 3.4: with the blending on, the stress of a developed flow sits
/// away from the stored stress by about `(1 - sigma) |1 - omega1| / (1 - sigma (1 - omega1))`
/// of the difference to `N^FD`. One cell with uniform gradients is collided and fed the flux
/// term E until its stress no longer changes.
#[test]
fn developed_stress_with_blending_stays_at_the_stored_stress() {
    let lat = Lattice::<f64>::new();
    let drho = 0.02;
    let rho = 1.0 + drho;
    let u = [0.16, -0.12, 0.10];
    let grad = Gradients {
        u: [
            [0.011, -0.004, 0.007],
            [0.002, -0.009, 0.013],
            [-0.006, 0.005, -0.001],
        ],
        rho: [0.003, -0.002, 0.001],
    };
    let g = ref_gradients(&grad);
    let pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
    let mut e = [0.0; 6];
    for (k, (a, b)) in pairs.into_iter().enumerate() {
        e[k] = rho / 3.0 * (grad.u[a][b] + grad.u[b][a]);
        if a == b {
            e[k] -= 3.0 * rho * u[a] * u[a] * grad.u[a][a] + u[a].powi(3) * grad.rho[a];
        }
    }
    println!(
        "one cell, velocity (0.16, -0.12, 0.10), uniform gradients up to 0.013, collided and \
         fed the flux term 3000 times"
    );
    println!(
        "    nu       sigma   |N - stored| / |N^FD - stored|   estimate   |N^FD - stored| / |stored|"
    );
    for (nu, sigma) in [(0.02, 0.98), (0.002, 0.98), (0.002, 0.9), (0.0002, 0.98)] {
        let par = Params {
            sigma,
            c_wale: 0.0,
            ..Params::new(nu, 0.6)
        };
        let rates = rates_of(&par);
        let stored = reconstruct::stored_stress(rho, &u, &grad, &rates);
        let fd = reconstruct::fd_stress(rho, &u, &grad, &rates);
        let mut n = stored;
        for _ in 0..3000 {
            let df = reconstruct::populations(drho, &u, &n, &[0.0; 3]);
            let c = collide(&lat, &df, Some(&g), &CellForce::none(), &par);
            let third = c.drho / 3.0;
            let n_star = [
                c.moments[mi(2, 0, 0)] - third,
                c.moments[mi(0, 2, 0)] - third,
                c.moments[mi(0, 0, 2)] - third,
                c.moments[mi(1, 1, 0)],
                c.moments[mi(1, 0, 1)],
                c.moments[mi(0, 1, 1)],
            ];
            for k in 0..6 {
                n[k] = n_star[k] - e[k];
            }
        }
        let largest =
            |a: &[f64; 6], b: &[f64; 6]| (0..6).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max);
        let gap = largest(&fd, &stored);
        let ratio = largest(&n, &stored) / gap;
        let estimate =
            (1.0 - sigma) * (1.0 - rates.omega1).abs() / (1.0 - sigma * (1.0 - rates.omega1));
        let size = stored.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        println!(
            "    {nu:<7}  {sigma:<5}   {ratio:>30.4}   {estimate:>8.4}   {:>25.2e}",
            gap / size
        );
        assert!(
            (ratio / estimate - 1.0).abs() < 0.2,
            "{ratio} against {estimate}"
        );
    }
    println!("    accepted: ratio within 20 % of the estimate");
}

#[test]
fn wale_and_grid_gradients_match_the_reference() {
    let mut rng = Rng(6);
    let mut worst = 0.0f64;
    for _ in 0..100 {
        let g = random_gradients(&mut rng, 0.02);
        let mine = reconstruct::wale(&g.u, 0.325);
        let theirs = lbm_ref::wale(&g.u, 0.325);
        worst = worst.max((mine - theirs).abs() / theirs.max(1e-300));
    }
    println!("WALE: largest relative difference {worst:.2e} (tolerance 1e-13)");
    assert!(worst < 1e-13);

    // A box with a solid slab and a moving wall: the gradients the simulator uses in a step
    // against the ones taken on the target grid from the same macroscopic values.
    let (nx, ny, nz) = (8, 6, 5);
    let par = params(0.02, 0.98);
    let mut sim = Sim::<f64>::new(nx, ny, nz, par).unwrap();
    let lid = sim.add_wall([0.03, 0.0, -0.01]).unwrap();
    for z in 0..nz {
        for x in 0..nx {
            sim.set_flag(x, 0, z, 1).unwrap();
            sim.set_flag(x, ny - 1, z, lid).unwrap();
        }
    }
    sim.set_flag(3, 2, 2, 1).unwrap();
    sim.set_flag(3, 3, 2, 1).unwrap();
    sim.set_equilibrium(|x, y, z| {
        let s = 0.3 * x as f64 + 0.5 * y as f64 - 0.4 * z as f64;
        (
            1.0 + 0.01 * s.sin(),
            [0.02 * s.cos(), 0.01 * (2.0 * s).sin(), 0.015 * s.sin()],
        )
    });
    let mac = sim.macroscopic();
    let mut target = Target::dense_box([nx, ny, nz], [0.0; 3], 1.0, [true; 3]);
    target.walls.push([0.03, 0.0, -0.01]);
    for (i, flag) in target.flags.iter_mut().enumerate() {
        *flag = sim.flag(i);
    }
    let topo = target.topology().unwrap();
    sim.step(); // stores the macroscopic values of the start of the step
    let mut worst = 0.0f64;
    let mut cells = 0;
    for i in 0..target.len() {
        if !target.is_fluid(i) {
            continue;
        }
        cells += 1;
        let mine = target.gradient(&topo, &mac, i);
        let theirs = sim.gradient(i);
        for a in 0..3 {
            for b in 0..3 {
                worst = worst.max((mine.u[a][b] - theirs.u[a][b]).abs());
            }
            worst = worst.max((mine.rho[a] - theirs.rho[a]).abs());
        }
    }
    println!(
        "grid gradients against lbm_ref::Sim::gradient over {cells} fluid cells with walls: \
         largest difference {worst:.2e} (tolerance 1e-17)"
    );
    assert!(worst < 1e-17);
}
