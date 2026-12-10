//! Two refinement levels on a small periodic box (milestone M5, docs/spec/coupling.md).

use std::f64::consts::PI;

use lbm_amr::{CellState, MultiLevel, level_params};
use lbm_core::{FLAG_FLUID, PATCH_CELLS};
use lbm_init::reconstruct::{Gradients, Rates, populations, stored_stress, wale};
use lbm_kernels::coupling::{prolong, rebuild_cell};
use lbm_kernels::force::ForceStep;
use lbm_kernels::{Params, Storage};
use lbm_mesh::{Domain, PatchKey, Topology};

const THREADS: usize = 8;
const CS: f64 = 0.577_350_269_189_625_8; // 1 / sqrt(3)

/// Level-0 patches `n0`, periodic on every axis; the level-0 patches with x in `refine`
/// (all y and z) are refined once.
fn slab(n0: [u32; 3], refine: std::ops::Range<u32>) -> Topology {
    let domain = Domain::new(n0, [true; 3]).unwrap();
    let mut leaves = Vec::new();
    for z in 0..n0[2] {
        for y in 0..n0[1] {
            for x in 0..n0[0] {
                if refine.contains(&x) {
                    for o in 0..8u32 {
                        leaves.push(PatchKey::new(
                            1,
                            2 * x + (o & 1),
                            2 * y + ((o >> 1) & 1),
                            2 * z + (o >> 2),
                        ));
                    }
                } else {
                    leaves.push(PatchKey::new(0, x, y, z));
                }
            }
        }
    }
    Topology::from_leaves(domain, &leaves).unwrap()
}

/// Level-0 patches `n0`, periodic, with a refined box `lo..hi` (level-0 patch coordinates).
fn boxed(n0: [u32; 3], lo: [u32; 3], hi: [u32; 3]) -> Topology {
    let domain = Domain::new(n0, [true; 3]).unwrap();
    let mut leaves = Vec::new();
    for z in 0..n0[2] {
        for y in 0..n0[1] {
            for x in 0..n0[0] {
                let inside = (0..3).all(|a| [x, y, z][a] >= lo[a] && [x, y, z][a] < hi[a]);
                if inside {
                    for o in 0..8u32 {
                        leaves.push(PatchKey::new(
                            1,
                            2 * x + (o & 1),
                            2 * y + ((o >> 1) & 1),
                            2 * z + (o >> 2),
                        ));
                    }
                } else {
                    leaves.push(PatchKey::new(0, x, y, z));
                }
            }
        }
    }
    Topology::from_leaves(domain, &leaves).unwrap()
}

fn grid(topo: &Topology, p0: &Params) -> MultiLevel {
    MultiLevel::new(
        topo,
        Storage::Fp64,
        p0,
        vec![[0.0; 3]],
        |_, _| FLAG_FLUID,
        THREADS,
    )
    .unwrap()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn the_cell_rebuild_agrees_with_the_reference_reconstruction() {
    let states = [
        (0.0, [0.0; 3], [[0.0; 3]; 3], [0.0; 3], [0.0; 3]),
        (
            0.012,
            [0.031, -0.022, 0.017],
            [
                [1.2e-3, -4.0e-4, 2.5e-4],
                [3.1e-4, -7.0e-4, 1.1e-4],
                [-2.2e-4, 5.0e-5, -5.0e-4],
            ],
            [2.0e-4, -1.0e-4, 3.0e-5],
            [1.0e-5, 0.0, -2.0e-5],
        ),
        (
            -0.03,
            [-0.08, 0.05, 0.11],
            [
                [-3.0e-3, 2.0e-3, 1.0e-3],
                [4.0e-3, 1.5e-3, -2.0e-3],
                [5.0e-4, -1.0e-3, 1.5e-3],
            ],
            [-1.0e-3, 2.0e-3, 5.0e-4],
            [0.0, 3.0e-5, 0.0],
        ),
    ];
    for params in [
        Params::new(0.004, 0.6),
        Params::without_gradient(0.01, 2.0 / 3.0),
    ] {
        for &(drho, u, g, grho, accel) in &states {
            // a uniform force in the step before and in the coming one: the kick u - w is
            // `accel` (docs/spec/force.md 2.4)
            let prm = Params {
                force: ForceStep::uniform(accel, accel),
                ..params
            };
            let got = rebuild_cell(&prm, drho, u, &g, grho).unwrap();
            let nu_t = if prm.has_grad() {
                wale(&g, prm.c_wale)
            } else {
                0.0
            };
            let rates = Rates::new(prm.nu, prm.r_zeta, prm.omega2, nu_t);
            let n = stored_stress(1.0 + drho, &u, &Gradients { u: g, rho: grho }, &rates);
            let want = populations(drho, &u, &n, &accel);
            let d = max_abs_diff(&got, &want);
            assert!(d < 1e-15, "state drho {drho}: difference {d:e}");
            // the mass to rounding: the closure makes it exact, then its momentum corrections
            // of the axis pairs (with a force, about w != u) round in the last bits
            let mass: f64 = got.iter().sum();
            assert!((mass - drho).abs() < 1e-16, "mass {mass:e} for {drho:e}");
        }
    }
}

/// A field that the tricubic interpolation reproduces exactly: cubic in each coordinate.
fn cubic(x: [f64; 3], k: usize) -> (f64, [f64; 3]) {
    let s = [0.1, 0.07, 0.05];
    let (a, b, c) = (x[0] * s[0], x[1] * s[1], x[2] * s[2]);
    let w = [1.0, 0.8, -0.6, 0.4][k];
    let amp = 1.0e-3 * w;
    // amp (1 + a - b^2 c + a^3 b - 0.5 c^3 + a^2 b c)
    let v = amp * (1.0 + a - b * b * c + a * a * a * b - 0.5 * c * c * c + a * a * b * c);
    let da = amp * (1.0 + 3.0 * a * a * b + 2.0 * a * b * c);
    let db = amp * (-2.0 * b * c + a * a * a + a * a * c);
    let dc = amp * (-b * b - 1.5 * c * c + a * a * b);
    (v, [da * s[0], db * s[1], dc * s[2]])
}

#[test]
fn the_coarse_to_fine_interpolation_is_exact_for_cubic_fields() {
    let topo = boxed([6, 6, 6], [2, 2, 2], [4, 4, 4]);
    let p0 = Params::new(0.002, 0.6);
    let mut ml = grid(&topo, &p0);
    assert!(ml.stencil_violations().is_empty());
    let (upper, lower) = ml.levels.split_at_mut(1);
    let (coarse, fine) = (&mut upper[0], &mut lower[0]);
    for p in 0..coarse.keys.len() {
        for c in 0..PATCH_CELLS {
            let x = coarse.centre(p, c);
            let m = coarse.host.m_mut();
            for k in 0..4 {
                m[p * 4 * PATCH_CELLS + k * PATCH_CELLS + c] = cubic(x, k).0;
            }
        }
    }
    let fallback = prolong(
        &coarse.host,
        &coarse.params,
        &mut fine.host,
        &fine.params,
        &fine.ghost_links,
    )
    .unwrap();
    assert_eq!(fallback, 0);
    let dx = fine.dx();
    let mut worst = 0.0f64;
    for p in fine.ghost.clone() {
        for c in 0..PATCH_CELLS {
            let x = fine.centre(p, c);
            let q: Vec<(f64, [f64; 3])> = (0..4).map(|k| cubic(x, k)).collect();
            let u = [q[1].0, q[2].0, q[3].0];
            let mut g = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    g[a][b] = q[1 + b].1[a] * dx;
                }
            }
            let grho = q[0].1.map(|v| v * dx);
            let want = rebuild_cell(&fine.params, q[0].0, u, &g, grho).unwrap();
            worst = worst.max(max_abs_diff(&fine.host.cell_df(p, c), &want));
        }
    }
    assert!(worst < 1e-16, "largest difference {worst:e}");
}

/// A plane sound wave along x, `drho = amp sin(k x)` and `u_x = cs drho` (moving towards
/// +x), one wavelength over the box length `len`.
fn init_wave(ml: &mut MultiLevel, len: f64, amp: f64) {
    let k = 2.0 * PI / len;
    ml.init(|x| {
        let s = amp * (k * x[0]).sin();
        let ds = amp * k * (k * x[0]).cos();
        CellState {
            drho: s,
            u: [CS * s, 0.0, 0.0],
            grad: [[CS * ds, 0.0, 0.0], [0.0; 3], [0.0; 3]],
            grho: [ds, 0.0, 0.0],
        }
    })
    .unwrap();
}

/// The right- and left-moving parts `drho + u_x / cs`, `drho - u_x / cs` of the real cells
/// that hold the level-0 cell centres of a line along x, with the x of the cells sampled.
fn wave_line(ml: &MultiLevel, len: f64) -> Vec<(f64, f64, f64)> {
    (0..len as usize)
        .map(|i| {
            let (centre, m) = ml.sample([i as f64 + 0.5, 3.5, 3.5]).unwrap();
            (centre[0], m[0] + m[1] / CS, m[0] - m[1] / CS)
        })
        .collect()
}

/// Least-squares amplitude and phase of `v = A sin(k x + phi)` at the points `x`.
fn fit(points: &[(f64, f64)], k: f64) -> (f64, f64) {
    let (mut ss, mut cc, mut sc, mut vs, mut vc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(x, v) in points {
        let (s, c) = (k * x).sin_cos();
        ss += s * s;
        cc += c * c;
        sc += s * c;
        vs += v * s;
        vc += v * c;
    }
    let det = ss * cc - sc * sc;
    let a = (vs * cc - vc * sc) / det; // coefficient of sin
    let b = (vc * ss - vs * sc) / det; // coefficient of cos
    ((a * a + b * b).sqrt(), b.atan2(a))
}

#[test]
fn a_plane_wave_crosses_two_interfaces() {
    let n0 = [16, 2, 2];
    let len = 64.0;
    let amp = 1.0e-4;
    let k = 2.0 * PI / len;
    let steps = (len / CS).round() as u64; // one period
    let p0 = Params::new(0.002, 0.6);

    let mut uni = grid(
        &Topology::uniform(Domain::new(n0, [true; 3]).unwrap()).unwrap(),
        &p0,
    );
    init_wave(&mut uni, len, amp);
    for _ in 0..steps {
        uni.step().unwrap();
    }
    let ref_line = wave_line(&uni, len);

    let topo = slab(n0, 6..10);
    let mut ml = grid(&topo, &p0);
    assert!(ml.stencil_violations().is_empty());
    init_wave(&mut ml, len, amp);
    let mass0 = ml.mass();
    for _ in 0..steps {
        ml.step().unwrap();
    }
    let line = wave_line(&ml, len);
    let mass1 = ml.mass();
    assert_eq!(ml.fallback_cells().unwrap(), 0);

    let right_ref: Vec<(f64, f64)> = ref_line.iter().map(|&(x, r, _)| (x, r)).collect();
    let right: Vec<(f64, f64)> = line.iter().map(|&(x, r, _)| (x, r)).collect();
    let (a_ref, ph_ref) = fit(&right_ref, k);
    let (a, ph) = fit(&right, k);
    let refl_ref = ref_line.iter().map(|t| t.2.abs()).fold(0.0, f64::max) / (2.0 * amp);
    let refl = line.iter().map(|t| t.2.abs()).fold(0.0, f64::max) / (2.0 * amp);
    // the wave on the level-0 cells outside the refined slab
    let coarse_err = line
        .iter()
        .zip(&ref_line)
        .filter(|(t, _)| !(24.0..40.0).contains(&t.0))
        .map(|(t, r)| (t.1 - r.1).abs())
        .fold(0.0, f64::max)
        / (2.0 * amp);
    println!(
        "plane wave, {steps} steps: amplitude {:.6} (uniform {:.6}), phase {:+.3e} rad \
         (uniform {:+.3e}), left-moving part {:.3e} (uniform {:.3e}), largest difference on \
         level 0 {:.3e}, mass {:.3e} -> {:.3e}",
        a / (2.0 * amp),
        a_ref / (2.0 * amp),
        ph,
        ph_ref,
        refl,
        refl_ref,
        coarse_err,
        mass0,
        mass1
    );
    assert!(refl < 2e-3, "reflected part {refl:e}");
    assert!(
        (a - a_ref).abs() / a_ref < 2e-3,
        "amplitude {a} against {a_ref}"
    );
    assert!((ph - ph_ref).abs() < 2e-3, "phase {ph} against {ph_ref}");
}

#[test]
fn poisoned_ghost_and_covered_cells_are_never_read() {
    let topo = boxed([6, 6, 6], [2, 2, 2], [4, 4, 4]);
    let p0 = Params::new(0.002, 0.6);
    let field = |x: [f64; 3]| {
        let r2 = (x[0] - 10.0).powi(2) + (x[1] - 11.0).powi(2) + (x[2] - 12.0).powi(2);
        CellState::uniform(1e-3 * (-r2 / 18.0).exp(), [0.01, -0.005, 0.002])
    };
    let mut runs = Vec::new();
    for poisoned in [false, true] {
        let mut ml = grid(&topo, &p0);
        ml.init(field).unwrap();
        ml.set_poison(poisoned);
        for _ in 0..6 {
            ml.step().unwrap();
        }
        let mut bits = Vec::new();
        for level in &ml.levels {
            for p in level.real.clone() {
                for c in 0..PATCH_CELLS {
                    bits.extend(level.host.cell_df(p, c).map(f64::to_bits));
                }
            }
        }
        runs.push(bits);
    }
    assert!(runs[0].iter().all(|b| f64::from_bits(*b).is_finite()));
    assert!(
        runs[0] == runs[1],
        "real cells differ with poisoned ghost or covered cells"
    );
}

#[test]
fn a_uniform_flow_stays_uniform_across_the_interface() {
    let topo = boxed([6, 6, 6], [2, 2, 2], [4, 4, 4]);
    let p0 = Params::new(0.002, 0.6);
    let mut ml = grid(&topo, &p0);
    let u = [0.05, -0.03, 0.02];
    ml.init(|_| CellState::uniform(0.0, u)).unwrap();
    for _ in 0..20 {
        ml.step().unwrap();
    }
    let mut worst = 0.0f64;
    for level in &ml.levels {
        for p in level.real.clone() {
            for c in 0..PATCH_CELLS {
                let m = level.macro_now(p, c);
                worst = worst.max(m[0].abs());
                for a in 0..3 {
                    worst = worst.max((m[1 + a] - u[a]).abs());
                }
            }
        }
    }
    assert!(worst < 1e-14, "largest deviation {worst:e}");
}

#[test]
fn level_parameters_scale_viscosity_and_force() {
    let p0 = Params {
        force: ForceStep::uniform([1e-6, 0.0, -2e-6], [1e-6, 0.0, -2e-6]),
        ..Params::new(0.001, 0.6)
    };
    let p2 = level_params(&p0, 2).unwrap();
    assert_eq!(p2.nu, 0.004);
    assert_eq!(p2.force.now.a0, [2.5e-7, 0.0, -5e-7]);
    assert_eq!(p2.force.prev.a0, [2.5e-7, 0.0, -5e-7]);
    assert!(
        level_params(
            &Params {
                omega2: Some(1.5),
                ..p0
            },
            1
        )
        .is_err()
    );
}

/// Reflection, amplitude and phase of a plane wave after one period on a box of `nx`
/// level-0 patches along x whose middle quarter is refined, against the same box unrefined.
fn wave_errors(nx: u32) -> (f64, f64, f64, f64) {
    let n0 = [nx, 2, 2];
    let len = 4.0 * nx as f64;
    let amp = 1.0e-4;
    let k = 2.0 * PI / len;
    let steps = (len / CS).round() as u64;
    let p0 = Params::new(0.002, 0.6);
    let mut uni = grid(
        &Topology::uniform(Domain::new(n0, [true; 3]).unwrap()).unwrap(),
        &p0,
    );
    init_wave(&mut uni, len, amp);
    let mut ml = grid(&slab(n0, 3 * nx / 8..5 * nx / 8), &p0);
    init_wave(&mut ml, len, amp);
    for _ in 0..steps {
        uni.step().unwrap();
        ml.step().unwrap();
    }
    let (r, a) = (wave_line(&uni, len), wave_line(&ml, len));
    let right = |v: &[(f64, f64, f64)]| v.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>();
    let (a_ref, ph_ref) = fit(&right(&r), k);
    let (a_ml, ph_ml) = fit(&right(&a), k);
    let refl = a.iter().map(|t| t.2.abs()).fold(0.0, f64::max) / (2.0 * amp);
    let refl_ref = r.iter().map(|t| t.2.abs()).fold(0.0, f64::max) / (2.0 * amp);
    (
        refl,
        refl_ref,
        (a_ml - a_ref).abs() / a_ref,
        (ph_ml - ph_ref).abs(),
    )
}

#[test]
fn the_interface_errors_fall_with_resolution() {
    let mut rows = Vec::new();
    for nx in [8u32, 16, 32] {
        let e = wave_errors(nx);
        println!(
            "wavelength {:>3} level-0 cells: reflected {:.3e} (unrefined {:.3e}), amplitude \
             {:.3e}, phase {:.3e}",
            4 * nx,
            e.0,
            e.1,
            e.2,
            e.3
        );
        rows.push(e);
    }
    for w in rows.windows(2) {
        let order = (w[0].0 / w[1].0).log2();
        println!("order of the reflected part: {order:.2}");
        assert!(
            order > 1.5,
            "the reflected part falls with order {order:.2}"
        );
    }
}

/// `wave_errors` with the fine-to-coarse operator `restriction` (None: the kernels').
fn wave_errors_with(nx: u32, restriction: Option<lbm_amr::RestrictFn>) -> (f64, f64, f64) {
    let n0 = [nx, 2, 2];
    let len = 4.0 * nx as f64;
    let amp = 1.0e-4;
    let k = 2.0 * PI / len;
    let steps = (len / CS).round() as u64;
    let p0 = Params::new(0.002, 0.6);
    let mut uni = grid(
        &Topology::uniform(Domain::new(n0, [true; 3]).unwrap()).unwrap(),
        &p0,
    );
    init_wave(&mut uni, len, amp);
    let mut ml = grid(&slab(n0, 3 * nx / 8..5 * nx / 8), &p0);
    ml.set_restriction(restriction);
    init_wave(&mut ml, len, amp);
    for _ in 0..steps {
        uni.step().unwrap();
        ml.step().unwrap();
    }
    let (r, a) = (wave_line(&uni, len), wave_line(&ml, len));
    let right = |v: &[(f64, f64, f64)]| v.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>();
    let (a_ref, ph_ref) = fit(&right(&r), k);
    let (a_ml, ph_ml) = fit(&right(&a), k);
    let refl = a.iter().map(|t| t.2.abs()).fold(0.0, f64::max) / (2.0 * amp);
    (refl, (a_ml - a_ref).abs() / a_ref, (ph_ml - ph_ref).abs())
}

#[test]
fn the_reference_average_agrees_with_the_kernels() {
    let topo = boxed([6, 6, 6], [2, 2, 2], [4, 4, 4]);
    let p0 = Params::new(0.002, 0.6);
    let field = |x: [f64; 3]| {
        let r2 = (x[0] - 10.0).powi(2) + (x[1] - 11.0).powi(2) + (x[2] - 12.0).powi(2);
        CellState::uniform(1e-3 * (-r2 / 18.0).exp(), [0.01, -0.005, 0.002])
    };
    let mut runs = Vec::new();
    for r in [
        None,
        Some(lbm_amr::reference::restrict_average as lbm_amr::RestrictFn),
    ] {
        let mut ml = grid(&topo, &p0);
        ml.init(field).unwrap();
        ml.set_restriction(r);
        for _ in 0..4 {
            ml.step().unwrap();
        }
        let mut v = Vec::new();
        for level in &ml.levels {
            for p in level.real.clone() {
                for c in 0..PATCH_CELLS {
                    v.extend(level.host.cell_df(p, c));
                }
            }
        }
        runs.push(v);
    }
    let d = max_abs_diff(&runs[0], &runs[1]);
    assert!(d < 1e-17, "kernel and reference differ by {d:e}");
}

/// An experiment, reported in docs/reports/multilevel.md: run with `--ignored --nocapture`.
#[test]
#[ignore]
fn a_curvature_corrected_average_against_the_plain_one() {
    for nx in [8u32, 16, 32] {
        let plain = wave_errors_with(nx, None);
        let curved = wave_errors_with(nx, Some(lbm_amr::reference::restrict_curved));
        println!(
            "wavelength {:>3}: reflected {:.3e} -> {:.3e}, amplitude {:.3e} -> {:.3e}, phase \
             {:.3e} -> {:.3e}",
            4 * nx,
            plain.0,
            curved.0,
            plain.1,
            curved.1,
            plain.2,
            curved.2
        );
    }
}

/// The reflected part of a plane wave on an unrefined box of `nx` patches along x whose
/// cells with x in `band` are rebuilt from their own density and velocity after every step
/// (gradients by fourth-order central differences): what the reconstruction alone reflects.
fn rebuild_band_reflection(nx: u32, band: std::ops::Range<f64>) -> f64 {
    let n0 = [nx, 2, 2];
    let len = 4.0 * nx as f64;
    let amp = 1.0e-4;
    let steps = (len / CS).round() as u64;
    let p0 = Params::new(0.002, 0.6);
    let mut ml = grid(
        &Topology::uniform(Domain::new(n0, [true; 3]).unwrap()).unwrap(),
        &p0,
    );
    init_wave(&mut ml, len, amp);
    for _ in 0..steps {
        ml.step().unwrap();
        let level = &ml.levels[0];
        let mut writes = Vec::new();
        for p in level.real.clone() {
            for c in 0..PATCH_CELLS {
                let x = level.centre(p, c);
                if !band.contains(&x[0]) {
                    continue;
                }
                let at = |dx: f64| {
                    let xs = [(x[0] + dx).rem_euclid(len), x[1], x[2]];
                    ml.sample(xs).unwrap().1
                };
                let (m2, m1, p1, p2) = (at(-2.0), at(-1.0), at(1.0), at(2.0));
                let d = |i: usize| (m2[i] - 8.0 * m1[i] + 8.0 * p1[i] - p2[i]) / 12.0;
                let m = level.macro_now(p, c);
                let mut grad = [[0.0; 3]; 3];
                grad[0] = [d(1), d(2), d(3)];
                let df = rebuild_cell(
                    &level.params,
                    m[0],
                    [m[1], m[2], m[3]],
                    &grad,
                    [d(0), 0.0, 0.0],
                )
                .unwrap();
                writes.push((p, c, df));
            }
        }
        for (p, c, df) in writes {
            ml.levels[0].host.set_cell_df(p, c, &df);
        }
    }
    wave_line(&ml, len)
        .iter()
        .map(|t| t.2.abs())
        .fold(0.0, f64::max)
        / (2.0 * amp)
}

/// An experiment, reported in docs/reports/multilevel.md: run with `--ignored --nocapture`.
#[test]
#[ignore]
fn what_the_reconstruction_alone_reflects() {
    for nx in [8u32, 16, 32] {
        let len = 4.0 * nx as f64;
        let r = rebuild_band_reflection(nx, 0.375 * len..0.375 * len + 2.0);
        println!(
            "wavelength {:>3}: a band of 2 rebuilt cells reflects {r:.3e}",
            4 * nx
        );
    }
}

/// Level-0 patches `n0`, periodic; `boxes[l]` (patch coordinates of level `l`, low and
/// high) is refined from level `l` to `l + 1`.
fn nested(n0: [u32; 3], boxes: &[([u32; 3], [u32; 3])]) -> Topology {
    let domain = Domain::new(n0, [true; 3]).unwrap();
    let mut leaves = Vec::new();
    fn walk(k: PatchKey, boxes: &[([u32; 3], [u32; 3])], out: &mut Vec<PatchKey>) {
        let l = k.level as usize;
        let inside = l < boxes.len()
            && (0..3).all(|a| k.coords[a] >= boxes[l].0[a] && k.coords[a] < boxes[l].1[a]);
        if inside {
            for o in 0..8u32 {
                let c = [0, 1, 2].map(|a| 2 * k.coords[a] + ((o >> a) & 1));
                walk(PatchKey::new(k.level + 1, c[0], c[1], c[2]), boxes, out);
            }
        } else {
            out.push(k);
        }
    }
    for z in 0..n0[2] {
        for y in 0..n0[1] {
            for x in 0..n0[0] {
                walk(PatchKey::new(0, x, y, z), boxes, &mut leaves);
            }
        }
    }
    Topology::from_leaves(domain, &leaves).unwrap()
}

#[test]
fn an_oblique_wave_crosses_the_faces_edges_and_corners_of_a_box() {
    let n0 = [16, 16, 2];
    let len = 64.0;
    let amp = 1.0e-4;
    let kk = 2.0 * PI / len;
    let nrm = std::f64::consts::FRAC_1_SQRT_2;
    let p0 = Params::new(0.002, 0.6);
    let init = |ml: &mut MultiLevel| {
        ml.init(|x| {
            let ph = kk * (x[0] + x[1]);
            let (s, c) = ph.sin_cos();
            let (v, dv) = (amp * s, amp * kk * c);
            let un = CS * v * nrm;
            let dun = CS * dv * nrm;
            CellState {
                drho: v,
                u: [un, un, 0.0],
                grad: [[dun, dun, 0.0], [dun, dun, 0.0], [0.0; 3]],
                grho: [dv, dv, 0.0],
            }
        })
        .unwrap()
    };
    // one period: the wavelength is len / sqrt(2)
    let steps = (len * nrm / CS).round() as u64;
    let left = |ml: &MultiLevel| {
        let mut worst = 0.0f64;
        for i in 0..64 {
            for j in 0..64 {
                let (_, m) = ml.sample([i as f64 + 0.5, j as f64 + 0.5, 3.5]).unwrap();
                worst = worst.max((m[0] - (m[1] + m[2]) * nrm / CS).abs());
            }
        }
        worst / (2.0 * amp)
    };
    let mut uni = grid(
        &Topology::uniform(Domain::new(n0, [true; 3]).unwrap()).unwrap(),
        &p0,
    );
    init(&mut uni);
    let mut ml = grid(&nested(n0, &[([6, 6, 0], [10, 10, 2])]), &p0);
    assert!(ml.stencil_violations().is_empty());
    init(&mut ml);
    for _ in 0..steps {
        uni.step().unwrap();
        ml.step().unwrap();
    }
    let (r_uni, r_ml) = (left(&uni), left(&ml));
    println!("oblique wave, {steps} steps: left-moving part {r_ml:.3e} (unrefined {r_uni:.3e})");
    assert_eq!(ml.fallback_cells().unwrap(), 0);
    assert!(r_ml < 2e-3, "left-moving part {r_ml:e}");
}

#[test]
fn a_pulse_leaves_three_nested_levels_symmetrically() {
    // level 1 over level-0 cells 8..24, level 2 over level-0 cells 12..20, pulse at 16
    let n0 = [8, 8, 8];
    let topo = nested(n0, &[([2, 2, 2], [6, 6, 6]), ([6, 6, 6], [10, 10, 10])]);
    assert_eq!(topo.num_levels(), 3);
    let p0 = Params::new(0.002, 0.6);
    let pulse = |x: [f64; 3]| {
        let r2: f64 = (0..3).map(|a| (x[a] - 16.0).powi(2)).sum();
        CellState::uniform(1e-4 * (-r2 / 18.0).exp(), [0.0; 3])
    };
    let mut ml = grid(&topo, &p0);
    assert!(ml.stencil_violations().is_empty());
    ml.init(pulse).unwrap();
    let mass0 = ml.mass();
    let steps = 24; // the front reaches about 14 level-0 cells from the centre
    for _ in 0..steps {
        ml.step().unwrap();
    }
    assert_eq!(ml.fallback_cells().unwrap(), 0);
    // every real cell of every level against its mirror image and its axis rotation
    let mut peak = 0.0f64;
    let mut asym = 0.0f64;
    for level in &ml.levels {
        for p in level.real.clone() {
            for c in 0..PATCH_CELLS {
                let x = level.centre(p, c);
                let m = level.macro_now(p, c);
                peak = peak.max(m[0].abs());
                for y in [[32.0 - x[0], x[1], x[2]], [x[1], x[2], x[0]]] {
                    let (cy, my) = ml.sample(y).unwrap();
                    assert!(
                        (0..3).all(|a| (cy[a] - y[a]).abs() < 1e-12),
                        "{x:?} -> {y:?}"
                    );
                    asym = asym.max((m[0] - my[0]).abs());
                }
            }
        }
    }
    let mass1 = ml.mass();
    println!(
        "pulse through 3 levels, {steps} steps: asymmetry {:.3e} of the peak {peak:.3e}, mass {mass0:.6e} -> {mass1:.6e}",
        asym / peak
    );
    assert!(asym / peak < 1e-10, "asymmetry {:.3e}", asym / peak);
    assert!(((mass1 - mass0) / mass0).abs() < 2e-2);
}

#[test]
#[ignore]
fn mass_of_a_pulse_on_two_and_three_levels() {
    let n0 = [8, 8, 8];
    let p0 = Params::new(0.002, 0.6);
    let pulse = |x: [f64; 3]| {
        let r2: f64 = (0..3).map(|a| (x[a] - 16.0).powi(2)).sum();
        CellState::uniform(1e-4 * (-r2 / 18.0).exp(), [0.0; 3])
    };
    for (name, boxes) in [
        ("1 level", vec![]),
        ("2 levels", vec![([2, 2, 2], [6, 6, 6])]),
        (
            "3 levels",
            vec![([2, 2, 2], [6, 6, 6]), ([6, 6, 6], [10, 10, 10])],
        ),
    ] {
        let mut ml = grid(&nested(n0, &boxes), &p0);
        ml.init(pulse).unwrap();
        let m0 = ml.mass();
        let mut line = format!("{name}: mass {m0:.6e}, change");
        for s in 1..=32 {
            ml.step().unwrap();
            if s % 4 == 0 {
                line += &format!(" {:+.2e}", (ml.mass() - m0) / m0);
            }
        }
        println!("{line}");
    }
}

#[test]
#[ignore]
fn mass_of_pulses_of_two_widths_over_a_long_run() {
    let n0 = [8, 8, 8];
    let p0 = Params::new(0.002, 0.6);
    for sigma in [3.0f64, 6.0] {
        let pulse = move |x: [f64; 3]| {
            let r2: f64 = (0..3).map(|a| (x[a] - 16.0).powi(2)).sum();
            CellState::uniform(1e-4 * (-r2 / (2.0 * sigma * sigma)).exp(), [0.0; 3])
        };
        let mut ml = grid(&nested(n0, &[([2, 2, 2], [6, 6, 6])]), &p0);
        ml.init(pulse).unwrap();
        let m0 = ml.mass();
        let mut worst = 0.0f64;
        let mut line = format!("sigma {sigma}: mass {m0:.6e}, change every 64 steps");
        for s in 1..=512 {
            ml.step().unwrap();
            let d = (ml.mass() - m0) / m0;
            worst = worst.max(d.abs());
            if s % 64 == 0 {
                line += &format!(" {d:+.2e}");
            }
        }
        println!("{line}; largest {worst:.2e}");
    }
}
