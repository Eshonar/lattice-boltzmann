//! Wall tests: the gradient rules next to solid cells (`docs/spec/collision.md` section 7)
//! and the half-way bounce-back of `docs/spec/layout.md` section 6 in Couette and
//! Poiseuille flow between solid cell layers. The wall is on the face between a solid cell
//! and its fluid neighbour.

mod common;

use common::BoxSim;
use lbm_core::PATCH_CELLS;
use lbm_kernels::cell::gradients_at;
use lbm_kernels::force::ForceStep;
use lbm_kernels::{AxisBc, HostLevel, Params, Storage, UniformBox};

fn set_macro(level: &mut HostLevel, p: usize, c: usize, m: [f64; 4]) {
    let base = p * 4 * PATCH_CELLS + c;
    for (k, v) in m.iter().enumerate() {
        level.m_mut()[base + k * PATCH_CELLS] = *v;
    }
}

/// A quadratic velocity field and a quadratic density field of the position.
fn field(x: [f64; 3]) -> [f64; 4] {
    let [x, y, z] = x;
    [
        0.01 * x - 0.02 * y + 0.015 * z + 0.003 * y * z - 0.002 * x * x + 0.001 * z * z,
        0.1 + 0.02 * x - 0.01 * y + 0.004 * x * y - 0.003 * y * y + 0.002 * z * z,
        -0.05 + 0.03 * y + 0.01 * z + 0.002 * x * z + 0.004 * y * y - 0.001 * z * z,
        0.02 - 0.015 * x + 0.02 * z + 0.005 * x * y + 0.001 * x * x - 0.002 * y * y,
    ]
}

/// Exact derivative of `field` along `axis`.
fn field_derivative(x: [f64; 3], axis: usize) -> [f64; 4] {
    let h = 0.5;
    let (mut lo, mut hi) = (x, x);
    lo[axis] -= h;
    hi[axis] += h;
    // central difference with any step is exact for a quadratic
    let (a, b) = (field(lo), field(hi));
    std::array::from_fn(|k| (b[k] - a[k]) / (2.0 * h))
}

#[test]
fn gradient_rules_are_exact_for_quadratic_fields_next_to_walls() {
    // x periodic, walls on y and z: fluid cells are 1..=6 in y and z.
    let bc = [
        AxisBc::Periodic,
        AxisBc::Walls { lo: 0, hi: 0 },
        AxisBc::Walls { lo: 0, hi: 0 },
    ];
    let grid = UniformBox::new([2, 2, 2], bc, true).unwrap();
    let mut level = grid.build(Storage::Fp64, vec![[0.0; 3]]).unwrap();
    let n = grid.n_cells();
    // M of a fluid cell: the field at the cell centre. M of a solid cell: the field on the
    // wall face it shares with its fluid neighbour (the wall velocity there).
    for p in 0..grid.n_patches() {
        for c in 0..PATCH_CELLS {
            let x = grid.position(p, c);
            let mut pos = [x[0] as f64 + 0.5, x[1] as f64 + 0.5, x[2] as f64 + 0.5];
            for a in 1..3 {
                if x[a] == 0 {
                    pos[a] = 1.0;
                } else if x[a] == n[a] - 1 {
                    pos[a] = (n[a] - 1) as f64;
                }
            }
            set_macro(&mut level, p, c, field(pos));
        }
    }
    let (mut worst_inner, mut worst_wall, mut worst_rho) = (0.0f64, 0.0f64, 0.0f64);
    let (mut n_inner, mut n_wall) = (0, 0);
    for y in 1..n[1] - 1 {
        for z in 1..n[2] - 1 {
            for x in 1..n[0] - 1 {
                let (p, c) = grid.locate([x, y, z]);
                let g = gradients_at(&mut level, p, c).unwrap();
                let pos = [x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5];
                let own = field(pos);
                for a in 0..3 {
                    let want = field_derivative(pos, a);
                    let at_wall =
                        a > 0 && (x_of(a, [x, y, z]) == 1 || x_of(a, [x, y, z]) == n[a] - 2);
                    for b in 0..3 {
                        let e = (g.velocity[a][b] - want[1 + b]).abs();
                        if at_wall {
                            worst_wall = worst_wall.max(e);
                        } else {
                            worst_inner = worst_inner.max(e);
                        }
                    }
                    n_wall += at_wall as usize;
                    n_inner += !at_wall as usize;
                    // density: a solid neighbour is replaced by the cell itself
                    let mut lo = pos;
                    let mut hi = pos;
                    lo[a] -= 1.0;
                    hi[a] += 1.0;
                    let coord = x_of(a, [x, y, z]);
                    let r_lo = if a > 0 && coord == 1 {
                        own[0]
                    } else {
                        field(lo)[0]
                    };
                    let r_hi = if a > 0 && coord == n[a] - 2 {
                        own[0]
                    } else {
                        field(hi)[0]
                    };
                    worst_rho = worst_rho.max((g.density[a] - (r_hi - r_lo) / 2.0).abs());
                }
            }
        }
    }
    println!(
        "gradient of a quadratic field, {n_inner} interior and {n_wall} wall-adjacent axis evaluations:"
    );
    println!(
        "  velocity gradient, fluid on both sides      max error {worst_inner:.2e}   (tolerance 1e-15)"
    );
    println!(
        "  velocity gradient, wall on one side         max error {worst_wall:.2e}   (tolerance 1e-15)"
    );
    println!(
        "  density gradient with the wall replacement  max error {worst_rho:.2e}   (tolerance 1e-15)"
    );
    assert!(n_wall > 0 && n_inner > 0);
    assert!(worst_inner < 1e-15 && worst_wall < 1e-15 && worst_rho < 1e-15);
}

fn x_of(axis: usize, x: [usize; 3]) -> usize {
    x[axis]
}

#[test]
fn gradient_special_cases() {
    // A periodic box whose flags and neighbour table are then edited by hand.
    let grid = UniformBox::new([2, 2, 2], [AxisBc::Periodic; 3], false).unwrap();
    let mut level = grid
        .build(Storage::Fp64, vec![[0.0; 3], [0.3, -0.2, 0.1]])
        .unwrap();
    let mut rng = common::SplitMix64(11);
    for p in 0..grid.n_patches() {
        for c in 0..PATCH_CELLS {
            let m = [
                rng.range(-0.1, 0.1),
                rng.range(-0.1, 0.1),
                rng.range(-0.1, 0.1),
                rng.range(-0.1, 0.1),
            ];
            set_macro(&mut level, p, c, m);
        }
    }
    let at = |level: &HostLevel, x: [usize; 3]| {
        let (p, c) = grid.locate(x);
        level.macro_at(p, c)
    };
    let set_flag = |level: &mut HostLevel, x: [usize; 3], f: u8| {
        let (p, c) = grid.locate(x);
        level.flags_mut()[p * PATCH_CELLS + c] = f;
    };

    // periodic wrap: cell x = 0 takes its minus neighbour from x = 7
    let (p, c) = grid.locate([0, 2, 5]);
    let g = gradients_at(&mut level, p, c).unwrap();
    let (lo, hi) = (at(&level, [7, 2, 5]), at(&level, [1, 2, 5]));
    for b in 0..3 {
        assert_eq!(g.velocity[0][b], (hi[1 + b] - lo[1 + b]) * 0.5);
    }
    assert_eq!(g.density[0], (hi[0] - lo[0]) * 0.5);

    // walls on both sides along y: G = u_wall(+) - u_wall(-), no density gradient
    set_flag(&mut level, [2, 4, 2], 1);
    set_flag(&mut level, [2, 6, 2], 2);
    let (p, c) = grid.locate([2, 5, 2]);
    let g = gradients_at(&mut level, p, c).unwrap();
    let (lo, hi) = (at(&level, [2, 4, 2]), at(&level, [2, 6, 2]));
    for b in 0..3 {
        assert_eq!(g.velocity[1][b], hi[1 + b] - lo[1 + b]);
    }
    assert_eq!(g.density[1], 0.0);
    // the other axes of that cell are ordinary central differences
    let (lo, hi) = (at(&level, [2, 5, 1]), at(&level, [2, 5, 3]));
    assert_eq!(g.velocity[2][0], (hi[1] - lo[1]) * 0.5);
    assert_eq!(g.density[2], (hi[0] - lo[0]) * 0.5);

    // one wall across a patch face (x = 3 | 4): one-sided second-order formula
    set_flag(&mut level, [4, 1, 1], 1);
    let (p, c) = grid.locate([3, 1, 1]);
    let g = gradients_at(&mut level, p, c).unwrap();
    let (lo, own, hi) = (
        at(&level, [2, 1, 1]),
        at(&level, [3, 1, 1]),
        at(&level, [4, 1, 1]),
    );
    for b in 0..3 {
        let want = (4.0 / 3.0) * hi[1 + b] - own[1 + b] - (1.0 / 3.0) * lo[1 + b];
        assert_eq!(g.velocity[0][b], want);
    }
    assert_eq!(g.density[0], (own[0] - lo[0]) * 0.5);

    // inactive neighbour: that axis is zero, the others are not
    set_flag(&mut level, [6, 6, 5], 255);
    let (p, c) = grid.locate([6, 6, 6]);
    let g = gradients_at(&mut level, p, c).unwrap();
    assert_eq!(g.velocity[2], [0.0; 3]);
    assert_eq!(g.density[2], 0.0);
    assert!(g.velocity[0].iter().all(|v| *v != 0.0) && g.density[1] != 0.0);

    // missing neighbour patch: a wall at rest (u_w = 0) on the shared face, whatever the
    // wall table holds (layout spec section 5)
    let (p, c) = grid.locate([7, 2, 2]);
    level.nbr_mut()[p * 27 + lbm_core::nbr_index(1, 0, 0)] = -1;
    let g = gradients_at(&mut level, p, c).unwrap();
    let (lo, own) = (at(&level, [6, 2, 2]), at(&level, [7, 2, 2]));
    for b in 0..3 {
        let want = (4.0 / 3.0) * 0.0 - own[1 + b] - (1.0 / 3.0) * lo[1 + b];
        assert_eq!(g.velocity[0][b], want);
    }
    assert_eq!(g.density[0], (own[0] - lo[0]) * 0.5);
    // a moving wall (row 1) on the other side: walls on both sides
    set_flag(&mut level, [6, 2, 2], 2);
    let g = gradients_at(&mut level, p, c).unwrap();
    let lo = at(&level, [6, 2, 2]);
    for b in 0..3 {
        assert_eq!(g.velocity[0][b], 0.0 - lo[1 + b]);
    }
    assert_eq!(g.density[0], 0.0);
    // an inactive cell on the other side still zeroes the axis
    set_flag(&mut level, [6, 2, 2], 255);
    let g = gradients_at(&mut level, p, c).unwrap();
    assert_eq!(g.velocity[0], [0.0; 3]);
    assert_eq!(g.density[0], 0.0);
    assert!(g.velocity[1].iter().all(|v| *v != 0.0));
    println!(
        "gradient special cases: periodic wrap, walls on both sides, wall across a patch face, inactive neighbours, missing patch as a wall at rest: exact"
    );
}

/// Flow between two walls normal to y in a 4 x ny x 4 box (x and z periodic), started from
/// `init(j)` = density and velocity of the fluid cells in row j. Returns `[drho, ux, uy, uz]`
/// of the fluid rows j = 1..ny-2 after `steps` steps and the mass change per fluid cell.
fn channel_from(
    ny: usize,
    params: Params,
    wall_u: Vec<[f64; 3]>,
    steps: usize,
    init: impl Fn(usize) -> (f64, [f64; 3]),
) -> (Vec<[f64; 4]>, f64) {
    let bc = [
        AxisBc::Periodic,
        AxisBc::Walls { lo: 0, hi: 1 },
        AxisBc::Periodic,
    ];
    let mut sim = BoxSim::new([1, ny / 4, 1], bc, wall_u, params, 1);
    sim.init(|x| init(x[1]));
    let (m0, _) = sim.level.mass_and_momentum();
    for _ in 0..steps {
        sim.step();
    }
    sim.macros();
    let (m1, _) = sim.level.mass_and_momentum();
    let profile = (1..ny - 1)
        .map(|j| {
            let m = sim.macro_at([1, j, 2]);
            // nothing may depend on x or z
            let other = sim.macro_at([3, j, 0]);
            for k in 0..4 {
                assert!((m[k] - other[k]).abs() < 1e-14, "row {j} is not uniform");
            }
            m
        })
        .collect();
    let cells = (4 * (ny - 2) * 4) as f64;
    (profile, (m1 - m0) / cells)
}

/// The velocity profile of a channel started at rest.
fn channel(ny: usize, params: Params, wall_u: Vec<[f64; 3]>, steps: usize) -> (Vec<[f64; 3]>, f64) {
    let (profile, dmass) = channel_from(ny, params, wall_u, steps, |_| (1.0, [0.0; 3]));
    (profile.iter().map(|m| [m[1], m[2], m[3]]).collect(), dmass)
}

#[test]
fn channel_profiles_match_the_python_reference() {
    // tools/kernel_wall_reference.py steps the same channels with the reference collision
    // and its own copy of the push, bounce-back and wall-gradient rules.
    const TOL: f64 = 1e-12;
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/wall_reference.txt");
    let text =
        std::fs::read_to_string(path).expect("reference file (run tools/kernel_wall_reference.py)");
    let labels = [
        "cumulant only, transient",
        "defaults (sigma 0.98, WALE), transient",
        "sigma 0.5 with WALE, nu = 0.005",
        "blend without WALE, two fluid cells",
        "Couette from rest to the steady state",
    ];
    let mut n_cases = 0;
    println!(
        "channel between walls vs the Python reference, max difference of drho and u (tolerance {TOL:.0e}):"
    );
    for (line, label) in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .zip(labels)
    {
        let v: Vec<f64> = line
            .split_whitespace()
            .map(|t| f64::from_bits(u64::from_str_radix(t, 16).expect("hex field")))
            .collect();
        let h = v[0] as usize;
        let steps = v[1] as usize;
        assert_eq!(v.len(), 17 + 4 * h);
        let mut params = Params::new(v[2], v[3]);
        params.omega2 = if v[4] > 0.0 { Some(v[4]) } else { None };
        params.sigma = v[5];
        params.c_wale = v[6];
        // the force of every step and of the step before it: the kick is acc
        params.force = ForceStep::uniform([v[7], v[8], v[9]], [v[7], v[8], v[9]]);
        let wall_u = vec![[v[10], v[11], v[12]], [v[13], v[14], v[15]]];
        let at_rest = v[16] != 0.0;
        let hf = h as f64;
        let (profile, _) = channel_from(h + 2, params, wall_u, steps, |j| {
            if at_rest {
                return (1.0, [0.0; 3]);
            }
            let s = (j as f64 - 0.5) / hf;
            (
                1.0 + 0.01 * (s - 0.5),
                [0.03 * s * (1.0 - s), 0.004 * (s - 0.5), -0.02 * s],
            )
        });
        let mut worst = 0.0f64;
        let mut size = 0.0f64;
        for (i, m) in profile.iter().enumerate() {
            for k in 0..4 {
                let want = v[17 + 4 * i + k];
                worst = worst.max((m[k] - want).abs());
                size = size.max(want.abs());
            }
        }
        println!(
            "  {label:<40} H = {h}, {steps:>4} steps: {worst:.2e}   (largest value {size:.3})"
        );
        assert!(worst < TOL, "{label}: differs by {worst:e}");
        n_cases += 1;
    }
    assert_eq!(n_cases, labels.len());
}

/// Largest deviation of a steady Couette profile from the straight line between the wall
/// velocities (lower wall at rest), the largest wall-normal velocity and the mass change
/// per cell.
fn couette_error(ny: usize, params: Params, u_wall: [f64; 3]) -> (f64, f64, f64) {
    let h = (ny - 2) as f64;
    // 60 e-foldings of the slowest mode exp(-nu pi^2 t / H^2)
    let steps = (60.0 * h * h / (params.nu * std::f64::consts::PI.powi(2))) as usize;
    let (profile, dmass) = channel(ny, params, vec![[0.0; 3], u_wall], steps);
    let (mut worst, mut worst_normal) = (0.0f64, 0.0f64);
    for (i, u) in profile.iter().enumerate() {
        let eta = (i as f64 + 0.5) / h;
        worst = worst
            .max((u[0] - u_wall[0] * eta).abs())
            .max((u[2] - u_wall[2] * eta).abs());
        worst_normal = worst_normal.max(u[1].abs());
    }
    (worst, worst_normal, dmass)
}

fn cumulant_only(nu: f64) -> Params {
    let mut p = Params::without_gradient(nu, 0.6);
    p.omega2 = Some(1.0);
    p
}

#[test]
fn couette_profile_is_linear_up_to_third_order_in_the_wall_velocity() {
    // The upper wall moves, the lower wall is at rest. Half-way bounce-back puts the walls
    // on the cell faces y = 1 and y = ny - 1. Everything linear in the wall velocity is
    // reproduced without slip, so the deviation from the straight profile falls with the
    // third power of the wall velocity; it also falls with the channel height.
    println!("Couette flow between solid layers, nu = 0.1, max |u - u_exact| / |u_wall|:");
    let directions = [
        ("wall moving along x", [1.0, 0.0, 0.0]),
        ("wall moving along x and z", [1.0, 0.0, -0.4]),
    ];
    for (label, dir) in directions {
        let mut errors = Vec::new();
        for speed in [0.1, 0.05, 0.025] {
            let u_wall = [dir[0] * speed, 0.0, dir[2] * speed];
            let (worst, worst_normal, dmass) = couette_error(8, cumulant_only(0.1), u_wall);
            println!(
                "  {label:<26} H = 6, |u_wall,x| = {speed:<5}: {:.3e}   (max |u_y| = {worst_normal:.1e}, mass change per cell = {dmass:.1e})",
                worst / speed
            );
            assert!(worst_normal < 1e-12 && dmass.abs() < 1e-12);
            errors.push(worst);
        }
        let o1 = (errors[0] / errors[1]).log2();
        let o2 = (errors[1] / errors[2]).log2();
        println!(
            "  {label:<26} order in the wall velocity: {o1:.2}, {o2:.2} (expected 3, accepted 2.8..3.2)"
        );
        assert!((2.8..3.2).contains(&o1) && (2.8..3.2).contains(&o2));
        assert!(errors[0] / 0.1 < 1e-4, "relative error {}", errors[0] / 0.1);
    }

    // small wall velocity: the linear part alone, exact to rounding
    let (worst, _, _) = couette_error(8, cumulant_only(0.1), [1e-4, 0.0, 0.0]);
    println!(
        "  wall velocity 1e-4: max |u - u_exact| / |u_wall| = {:.2e} (tolerance 1e-8)",
        worst / 1e-4
    );
    assert!(worst / 1e-4 < 1e-8);

    // Against the channel height and with the specification defaults (blend and WALE on).
    // The residual acts like a slip length of about 0.04 |u_wall|^2 cells, the same for
    // every height: first order in 1/H with a coefficient of the order of Ma^2. The Python
    // reference shows the same residual (5.3463e-5 at H = 6), so it belongs to the operator
    // with this wall rule, not to the kernels.
    for (label, params) in [
        ("cumulant only", cumulant_only(0.1)),
        ("default (sigma 0.98, WALE)", Params::new(0.1, 0.6)),
    ] {
        for ny in [8usize, 16, 32] {
            let h = (ny - 2) as f64;
            let (worst, _, _) = couette_error(ny, params, [0.1, 0.0, 0.0]);
            let slip_length = worst / (0.1 / h);
            println!(
                "  {label:<26} H = {h:<2}, |u_wall| = 0.1: {:.3e}, as a slip length {slip_length:.2e} cells (limit 1e-3)",
                worst / 0.1
            );
            assert!(slip_length < 1e-3);
        }
    }
}

#[test]
fn poiseuille_converges_at_second_order() {
    // Body force along x between two walls at rest. The exact profile with the walls on the
    // cell faces is u(y) = a (y - 1)(ny - 1 - y) / (2 nu). The discrete solution is that
    // parabola plus a constant slip velocity, so the relative error falls as 1 / H^2.
    let nu = 0.1;
    let u_max = 0.02;
    println!(
        "Poiseuille flow, nu = {nu}, u_max = {u_max}, relative to the parabola with walls on the cell faces:"
    );
    for (label, base) in [
        ("cumulant only", cumulant_only(nu)),
        ("default (sigma 0.98, WALE)", Params::new(nu, 0.6)),
    ] {
        let mut errors = Vec::new();
        for ny in [8usize, 16, 32] {
            let h = (ny - 2) as f64;
            let accel = 8.0 * nu * u_max / (h * h);
            let mut params = base;
            params.force = ForceStep::uniform([accel, 0.0, 0.0], [accel, 0.0, 0.0]);
            // 45 e-foldings of the slowest mode exp(-nu pi^2 t / H^2)
            let steps = (45.0 * h * h / (nu * std::f64::consts::PI.powi(2))) as usize;
            let (profile, _) = channel(ny, params, vec![[0.0; 3], [0.0; 3]], steps);
            let exact = |i: usize| {
                let y = i as f64 + 0.5;
                accel * y * (h - y) / (2.0 * nu)
            };
            let slip = profile
                .iter()
                .enumerate()
                .map(|(i, u)| u[0] - exact(i))
                .sum::<f64>()
                / h;
            let shape = profile
                .iter()
                .enumerate()
                .map(|(i, u)| (u[0] - exact(i) - slip).abs())
                .fold(0.0, f64::max);
            let err = profile
                .iter()
                .enumerate()
                .map(|(i, u)| (u[0] - exact(i)).abs())
                .fold(0.0, f64::max)
                / u_max;
            println!(
                "  {label:<28} H = {h:<3} steps = {steps:<6} max error / u_max = {err:.3e}, slip / u_max = {:+.3e}, deviation from parabola + slip = {shape:.1e}",
                slip / u_max
            );
            errors.push(err);
        }
        let o1 = (errors[0] / errors[1]).log2() / (14.0f64 / 6.0).log2();
        let o2 = (errors[1] / errors[2]).log2() / (30.0f64 / 14.0).log2();
        println!(
            "  {label:<28} observed order {o1:.2} (H 6 -> 14), {o2:.2} (H 14 -> 30); expected 2, accepted 1.8..2.2"
        );
        assert!((1.8..2.2).contains(&o1) && (1.8..2.2).contains(&o2));
        assert!(errors[2] < 2e-3, "error at H = 30 is {}", errors[2]);
    }
}

#[test]
fn poiseuille_slip_against_viscosity() {
    // The slip velocity of the bounce-back wall in units of u_max / H^2 over a range of
    // viscosities. For the cumulant operator with the forcing of the specification the
    // measured values follow 12 nu - 1: no slip at nu = 1/12, and -u_max / H^2 (the
    // curvature error of a wall half a cell away) in the limit of small viscosity.
    const TOL: f64 = 0.01;
    let u_max = 0.02;
    let ny = 8;
    let h = (ny - 2) as f64;
    println!("Poiseuille slip velocity at H = 6 as slip * H^2 / u_max:");
    for nu in [0.5, 0.1, 1.0 / 12.0, 0.02, 0.004] {
        let accel = 8.0 * nu * u_max / (h * h);
        let steps = (45.0 * h * h / (nu * std::f64::consts::PI.powi(2))) as usize;
        let mut out = Vec::new();
        for mut params in [cumulant_only(nu), Params::new(nu, 0.6)] {
            params.force = ForceStep::uniform([accel, 0.0, 0.0], [accel, 0.0, 0.0]);
            let (profile, _) = channel(ny, params, vec![[0.0; 3], [0.0; 3]], steps);
            let slip = profile
                .iter()
                .enumerate()
                .map(|(i, u)| {
                    let y = i as f64 + 0.5;
                    u[0] - accel * y * (h - y) / (2.0 * nu)
                })
                .sum::<f64>()
                / h;
            out.push(slip * h * h / u_max);
        }
        let model = 12.0 * nu - 1.0;
        println!(
            "  nu = {nu:<8.5} steps = {steps:<6} cumulant only {:+.4}, default (sigma 0.98, WALE) {:+.4}, 12 nu - 1 = {model:+.4}   (tolerance {TOL} for cumulant only, magnitude below 2 with defaults)",
            out[0], out[1]
        );
        assert!((out[0] - model).abs() < TOL, "slip {} vs {model}", out[0]);
        assert!(
            out[1].abs() < (2.0f64).max(1.1 * model.abs()),
            "slip with defaults {}",
            out[1]
        );
    }
}
