//! The integer arithmetic of `docs/spec/fixedpoint.md` (`Arithmetic::Int64`): the required
//! checks of its section 12 for the C++ kernels on the CPU and the GPU, against the Rust
//! reference `lbm_fxexp::intk` and the double-double operator of `lbm_ref`.

mod common;

use common::{SplitMix64, count_diff};
use lbm_core::{
    C, FLAG_FLUID, FLAG_INACTIVE, NBR, PATCH_CELLS, Q, W, cell_coords, cell_index, f_index,
    macro_index, nbr_index,
};
use lbm_fxexp::intk::{self, IntGrad, IntKernel, IntNb, Recip, V};
use lbm_kernels::cell::{self, IntGradients};
use lbm_kernels::force::ForceStep;
use lbm_kernels::{
    Arithmetic, AxisBc, CoupledLevel, CpuStepper, ExchangeMode, GpuLevel, HostLevel, NbrIx, Params,
    RangeCheck, Storage, UniformBox, range,
};
use lbm_ref::Dd;

/// The normative format: S = W = 60 (`S`, `WB`; `W` is the lattice weights).
const S: u8 = 60;
const WB: u8 = 60;
const STORAGE: Storage = Storage::Fx64 { frac: S };
const ONE: i64 = 1 << WB;

/// Integer parameters with the uniform force `accel` in this step and the one before, so that
/// the kick is `accel` (`docs/spec/force.md` 2.1).
fn int_params(nu: f64, r_zeta: f64, sigma: f64, c_wale: f64, accel: [f64; 3]) -> Params {
    Params {
        sigma,
        c_wale,
        force: ForceStep::uniform(accel, accel),
        arithmetic: Arithmetic::INT64,
        ..Params::new(nu, r_zeta)
    }
}

fn with_check(p: &Params, check: RangeCheck) -> Params {
    Params {
        arithmetic: Arithmetic::Int64 {
            unit_bits: WB,
            check,
        },
        ..*p
    }
}

fn ref_params(p: &Params) -> lbm_ref::Params<Dd> {
    lbm_ref::Params {
        nu: Dd::from_f64(p.nu),
        bulk_ratio: Dd::from_f64(p.r_zeta),
        omega2: p.omega2.map(Dd::from_f64),
        sigma: Dd::from_f64(p.sigma),
        c_wale: Dd::from_f64(p.c_wale),
        galilean_correction: true,
        fd_defect: true,
        momentum_closure: false,
        rest_from_sum: false,
        post_correction: true,
    }
}

/// The Rust reference of the integer kernel for the same parameters.
fn ref_kernel(p: &Params) -> IntKernel {
    IntKernel::new(&ref_params(p), S.into(), WB.into(), Recip::Series).unwrap()
}

fn accel_fix(p: &Params) -> [i64; 3] {
    p.force.now.a0.map(|a| cell::to_fix(a, S))
}

/// `A_prev` of `p`: the previous step's acceleration in the format `s`.
fn prev_at(p: &Params, s: u8) -> [i64; 3] {
    p.force.prev.a0.map(|a| cell::to_fix(a, s))
}

/// The integer kick `K = half2(A_prev, A)` of the uniform force of `p` in the format `s`
/// (`docs/spec/force.md` 2.4): what the kernel adds to `w = j / rho`.
fn kick_at(p: &Params, s: u8) -> [i64; 3] {
    intk::kick_of(&prev_at(p, s), &p.force.now.a0.map(|a| cell::to_fix(a, s)))
}

fn kick_fix(p: &Params) -> [i64; 3] {
    kick_at(p, S)
}

/// `mul(a, b, W)` of the specification (W = `WB`).
fn mul_w(a: i64, b: i64) -> i64 {
    ((i128::from(a) * i128::from(b) + (1i128 << (WB - 1))) >> WB) as i64
}

fn mass_and_momentum(f: &[i64; Q]) -> (i128, [i128; 3]) {
    let mut m = 0i128;
    let mut j = [0i128; 3];
    for (q, &v) in f.iter().enumerate() {
        m += i128::from(v);
        for a in 0..3 {
            j[a] += i128::from(C[q][a]) * i128::from(v);
        }
    }
    (m, j)
}

/// A random state near an equilibrium of density `1 + rho_amp r` and velocity `u_amp r`,
/// with a non-equilibrium part of relative size `neq`, as integers of the normative format.
fn random_state(rng: &mut SplitMix64, rho_amp: f64, u_amp: f64, neq: f64) -> [i64; Q] {
    let rho = 1.0 + rng.range(-rho_amp, rho_amp);
    let u = [0, 1, 2].map(|_| rng.range(-u_amp, u_amp));
    let eq = cell::equilibrium(rho, u).unwrap();
    std::array::from_fn(|q| cell::to_fix(eq[q] + neq * W[q] * rng.range(-1.0, 1.0), S))
}

fn random_gradients(rng: &mut SplitMix64, amp: f64) -> IntGradients {
    IntGradients {
        velocity: [0, 1, 2].map(|_| [0, 1, 2].map(|_| cell::to_fix(rng.range(-amp, amp), S))),
        density: [0, 1, 2].map(|_| cell::to_fix(rng.range(-amp, amp), S)),
    }
}

fn ref_grad(g: &IntGradients) -> IntGrad {
    IntGrad {
        u: g.velocity.map(|row| row.map(V)),
        rho: g.density.map(V),
    }
}

// ------------------------------------------------------------------ constants

#[test]
fn constants_match_the_reference() {
    let mut cases = 0;
    for nu in [1.0 / 1024.0, 0.01, 1e-5, 0.125, 0.1, 3e-4] {
        for r_zeta in [0.625, 2.0 / 3.0, 1.0, 0.0] {
            for sigma in [1.0, 0.98, 0.0, 63.0 / 64.0] {
                for omega2 in [None, Some(1.0), Some(1.7), Some(0.95)] {
                    let p = Params {
                        omega2,
                        ..int_params(nu, r_zeta, sigma, 0.0, [0.0; 3])
                    };
                    let k = p.int_constants(S).unwrap();
                    let r = ref_kernel(&p).constants();
                    let got = [
                        k.one,
                        k.third,
                        k.ninth,
                        k.two_ninths,
                        k.two_thirds,
                        k.four_thirds,
                        k.inv27,
                        k.one_m_w1,
                        k.one_m_w2,
                        k.inv_w1,
                        k.inv_w2,
                        k.inv_3w1,
                        k.two_9w2,
                        k.half_w1,
                        k.half_w2,
                        k.one_m_hw1,
                        k.one_m_hw2,
                        k.sigma_c,
                        k.six_w[0],
                        k.six_w[1],
                        k.six_w[2],
                    ];
                    let want = [
                        r.one,
                        r.third,
                        r.ninth,
                        r.two_ninths,
                        r.two_thirds,
                        r.four_thirds,
                        r.inv27,
                        r.one_m_w1,
                        r.one_m_w2,
                        r.inv_w1,
                        r.inv_w2,
                        r.inv_3w1,
                        r.two_9w2,
                        r.half_w1,
                        r.half_w2,
                        r.one_m_hw1,
                        r.one_m_hw2,
                        r.sigma_c,
                        r.four_ninths,
                        r.ninth,
                        r.inv36,
                    ];
                    assert_eq!(
                        got, want,
                        "nu {nu} r_zeta {r_zeta} sigma {sigma} omega2 {omega2:?}"
                    );
                    assert_eq!(k.k, r.k);
                    cases += 1;
                }
            }
        }
    }
    println!(
        "constants: {cases} parameter sets, 21 constants and 27 line constants each, all equal"
    );
}

#[test]
fn parameters_outside_the_range_are_refused() {
    let ok = int_params(0.01, 1.0, 0.98, 0.325, [0.0; 3]);
    assert!(ok.int_constants(S).is_ok());
    let bad = [
        ("nu = 0", Params { nu: 0.0, ..ok }),
        ("nu above 1/8", Params { nu: 0.1251, ..ok }),
        (
            "r_zeta nu above 1/8",
            Params {
                nu: 0.1,
                r_zeta: 1.3,
                ..ok
            },
        ),
        ("sigma above 1", Params { sigma: 1.01, ..ok }),
        ("sigma below 0", Params { sigma: -0.01, ..ok }),
        (
            "omega2 = 2",
            Params {
                omega2: Some(2.0),
                ..ok
            },
        ),
        (
            "omega2 below 16/17",
            Params {
                omega2: Some(0.94),
                ..ok
            },
        ),
        (
            "force above 1/64",
            Params {
                force: ForceStep::uniform([0.0, 0.016, 0.0], [0.0; 3]),
                ..ok
            },
        ),
        (
            "previous force above 1/64",
            Params {
                force: ForceStep::uniform([0.0; 3], [0.0, -0.016, 0.0]),
                ..ok
            },
        ),
        (
            "force not a number",
            Params {
                force: ForceStep::uniform([f64::NAN, 0.0, 0.0], [0.0; 3]),
                ..ok
            },
        ),
    ];
    for (what, p) in bad {
        let err = p.int_constants(S).unwrap_err();
        println!("{what}: {err}");
    }
    // the limits themselves are inside
    for p in [
        Params { nu: 0.125, ..ok },
        Params {
            force: ForceStep::uniform(
                [1.0 / 64.0, -1.0 / 64.0, 0.0],
                [-1.0 / 64.0, 0.0, 1.0 / 64.0],
            ),
            ..ok
        },
        Params {
            sigma: 0.0,
            r_zeta: 0.0,
            ..ok
        },
    ] {
        p.int_constants(S).unwrap();
    }
    // integer arithmetic needs fixed-point slots
    let grid = UniformBox::new([2, 2, 2], [AxisBc::Periodic; 3], false).unwrap();
    let mut level = grid.build(Storage::Fp64, vec![]).unwrap();
    let err = CpuStepper::new(1)
        .unwrap()
        .step(&mut level, &ok)
        .unwrap_err();
    println!("fp64 slots: {err}");
}

// ------------------------------------------------------------------ single cell

/// The collision settings the single-cell comparisons run through: name, parameters, whether
/// the gradients are passed.
fn cell_settings() -> Vec<(&'static str, Params, bool)> {
    let a = [1e-5, -2.5e-5, 4e-6];
    vec![
        (
            "cumulant only",
            int_params(1e-3, 1.0, 1.0, 0.0, [0.0; 3]),
            false,
        ),
        (
            "blend 0.98",
            int_params(1e-3, 0.625, 0.98, 0.0, [0.0; 3]),
            true,
        ),
        ("blend 0, force", int_params(0.02, 1.0, 0.0, 0.0, a), true),
        (
            "blend 63/64, WALE, force",
            int_params(1e-4, 2.0 / 3.0, 63.0 / 64.0, 0.325, a),
            true,
        ),
        (
            "WALE only",
            int_params(1e-5, 1.0, 1.0, 0.325, [0.0; 3]),
            true,
        ),
        (
            "blend, force, no gradient",
            int_params(1e-3, 1.0, 0.98, 0.0, a),
            false,
        ),
        (
            "omega2 given, WALE, blend",
            Params {
                omega2: Some(1.25),
                ..int_params(5e-3, 1.0, 0.9, 0.5, a)
            },
            true,
        ),
        (
            "largest force",
            int_params(0.125, 1.0, 0.98, 0.0, [1.0 / 64.0, -1.0 / 64.0, 1.0 / 64.0]),
            true,
        ),
    ]
}

#[test]
fn collision_matches_the_rust_reference() {
    const CASES: usize = 3000;
    println!("setting                      cases  in range  bits differing");
    for (name, p, with_grad) in cell_settings() {
        let k = ref_kernel(&p);
        let a = kick_fix(&p);
        let mut rng = SplitMix64(17);
        let mut in_range = 0;
        for i in 0..CASES {
            // every fourth case is far from equilibrium
            let (rho_amp, u_amp, neq, g_amp) = if i % 4 == 3 {
                (0.2, 0.2, 0.3, 0.1)
            } else {
                (0.05, 0.1, 0.02, 0.01)
            };
            let df = random_state(&mut rng, rho_amp, u_amp, neq);
            let g = random_gradients(&mut rng, g_amp);
            let got = cell::int_collide(&p, S, &df, with_grad.then_some(&g)).unwrap();
            let rg = ref_grad(&g);
            let want = k.collide_cell(&df, with_grad.then_some(&rg), &a);
            assert_eq!(got.macros, k.macros_with(&df, &a), "{name}: M of case {i}");
            // a cell outside the range is void; the implementations agree on whether it is
            assert_eq!(got.flags == 0, want.range == 0, "{name}: range of case {i}");
            if got.flags != 0 {
                continue;
            }
            in_range += 1;
            assert_eq!(got.df, want.f, "{name}: case {i}");
            // mass unchanged, momentum changed by the integer ra = su(K, rho)
            let (m_in, j_in) = mass_and_momentum(&df);
            let (m_out, j_out) = mass_and_momentum(&got.df);
            let ra = a.map(|a| mul_w(a, want.rho));
            assert_eq!(got.force, ra, "{name}: ra of case {i}");
            assert_eq!(m_out, m_in, "{name}: mass of case {i}");
            for c in 0..3 {
                assert_eq!(j_out[c] - j_in[c], i128::from(ra[c]), "{name}: momentum");
            }
        }
        println!("{name:27}  {CASES:5}  {in_range:8}  0");
        assert!(in_range > CASES / 2, "{name}: too few cases in range");
    }
}

/// The formats other than the normative one are not used by the solver, but the kernel takes
/// them: they must follow the same text.
#[test]
fn other_binary_points_match_the_rust_reference() {
    const CASES: usize = 600;
    println!("s   w   setting                      cases  in range  bits differing");
    for (s, w) in [(60u8, 62u8), (56, 60), (62, 61), (48, 62)] {
        for (name, p, with_grad) in cell_settings().into_iter().step_by(3) {
            let p = Params {
                arithmetic: Arithmetic::Int64 {
                    unit_bits: w,
                    check: RangeCheck::On,
                },
                ..p
            };
            let k =
                IntKernel::new(&ref_params(&p), u32::from(s), u32::from(w), Recip::Series).unwrap();
            let a = kick_at(&p, s);
            let narrow = |v: i64| v >> (S - s);
            let mut rng = SplitMix64(23);
            let mut in_range = 0;
            for i in 0..CASES {
                let df = random_state(&mut rng, 0.05, 0.1, 0.02).map(narrow);
                let mut g = random_gradients(&mut rng, 0.01);
                g.velocity = g.velocity.map(|row| row.map(narrow));
                g.density = g.density.map(narrow);
                let got = cell::int_collide(&p, s, &df, with_grad.then_some(&g)).unwrap();
                let rg = ref_grad(&g);
                let want = k.collide_cell(&df, with_grad.then_some(&rg), &a);
                assert_eq!(
                    got.macros,
                    k.macros_with(&df, &a),
                    "{s}/{w} {name}: M of case {i}"
                );
                assert_eq!(
                    got.flags,
                    u32::from(want.range),
                    "{s}/{w} {name}: range of case {i}"
                );
                if got.flags == 0 {
                    in_range += 1;
                    assert_eq!(got.df, want.f, "{s}/{w} {name}: case {i}");
                }
            }
            println!("{s:2}  {w:2}  {name:27}  {CASES:5}  {in_range:8}  0");
            assert!(in_range > CASES / 2);
        }
    }
}

#[test]
fn collision_is_close_to_the_double_double_operator() {
    const CASES: usize = 400;
    const LIMIT: f64 = 32.0;
    let lat = lbm_ref::Lattice::<Dd>::new();
    println!(
        "setting                      largest error  rms error   (units of 2^-{S}, limit {LIMIT})"
    );
    for (name, p, with_grad) in cell_settings() {
        let par = ref_params(&p);
        let (a_prev, a) = (prev_at(&p, S), accel_fix(&p));
        let to_dd = |v: i64| Dd::from_i64(v).scale2(-i32::from(S));
        let force = lbm_ref::CellForce::uniform(a_prev.map(to_dd), a.map(to_dd));
        let mut rng = SplitMix64(5);
        let (mut worst, mut sum_sq, mut n) = (0.0f64, 0.0f64, 0usize);
        for _ in 0..CASES {
            let df = random_state(&mut rng, 0.02, 0.05, 1e-3);
            let g = random_gradients(&mut rng, 1e-3);
            let got = cell::int_collide(&p, S, &df, with_grad.then_some(&g)).unwrap();
            assert_eq!(got.flags, 0);
            let gd = lbm_ref::Gradients {
                u: g.velocity.map(|row| row.map(to_dd)),
                rho: g.density.map(to_dd),
            };
            let want = lbm_ref::collide(
                &lat,
                &df.map(to_dd),
                with_grad.then_some(&gd),
                &force,
                &par,
            )
            .f;
            for q in 0..Q {
                let e = (to_dd(got.df[q]) - want[q]).scale2(i32::from(S)).to_f64();
                worst = worst.max(e.abs());
                sum_sq += e * e;
                n += 1;
            }
        }
        let rms = (sum_sq / n as f64).sqrt();
        println!("{name:27}  {worst:13.2}  {rms:9.3}");
        assert!(
            worst <= LIMIT,
            "{name}: {worst} ulp above the limit {LIMIT}"
        );
    }
}

// ------------------------------------------------------------------ whole steps

/// Patch and cell `d` cells away from cell `(p, c)`, through the neighbour table.
fn neighbour(nbr: &[NbrIx], p: usize, c: usize, d: [i32; 3]) -> Option<(usize, usize)> {
    let x = cell_coords(c);
    let mut o = [0i32; 3];
    let mut t = [0usize; 3];
    for a in 0..3 {
        let v = x[a] as i32 + d[a];
        o[a] = v.div_euclid(4);
        t[a] = v.rem_euclid(4) as usize;
    }
    let pn = nbr[p * NBR + nbr_index(o[0], o[1], o[2])];
    (pn >= 0).then(|| (pn as usize, cell_index(t[0], t[1], t[2])))
}

/// A level stepped by the Rust reference kernel: the two phases written out cell by cell
/// from `docs/spec/fixedpoint.md` sections 4 to 6 and the two-buffer layout.
struct RefLevel {
    flags: Vec<u8>,
    nbr: Vec<NbrIx>,
    wall: Vec<[i64; 3]>,
    f: [Vec<i64>; 2],
    src: usize,
    m: Vec<i64>,
    range: u8,
}

impl RefLevel {
    fn from_host(level: &HostLevel) -> Self {
        let ints = |bits: &[u64]| bits.iter().map(|&b| b as i64).collect::<Vec<_>>();
        RefLevel {
            flags: level.flags().to_vec(),
            nbr: level.nbr().to_vec(),
            wall: level
                .wall_u()
                .iter()
                .map(|u| u.map(|c| intk::to_fix(c, S.into()).unwrap()))
                .collect(),
            f: [ints(level.f_src_bits()), ints(level.f_dst_bits())],
            src: 0,
            m: level.m().iter().map(|v| v.to_bits() as i64).collect(),
            range: 0,
        }
    }

    fn n_patches(&self) -> usize {
        self.flags.len() / PATCH_CELLS
    }

    fn cell(&self, p: usize, c: usize) -> [i64; Q] {
        std::array::from_fn(|q| self.f[self.src][f_index(p, q, c)])
    }

    fn macros(&self, p: usize, c: usize) -> [i64; 4] {
        std::array::from_fn(|i| self.m[macro_index(p, i, c)])
    }

    fn along(&self, p: usize, c: usize, d: [i32; 3]) -> IntNb {
        match neighbour(&self.nbr, p, c, d) {
            None => IntNb::Missing,
            Some((pn, tc)) => match self.flags[pn * PATCH_CELLS + tc] {
                FLAG_FLUID => IntNb::Fluid(self.macros(pn, tc)),
                FLAG_INACTIVE => IntNb::Missing,
                flag => IntNb::Solid(self.wall[flag as usize - 1]),
            },
        }
    }

    fn step(&mut self, k: &IntKernel, kick: &[i64; 3], has_grad: bool) {
        // phase (a)
        for p in 0..self.n_patches() {
            for c in 0..PATCH_CELLS {
                let m = match self.flags[p * PATCH_CELLS + c] {
                    FLAG_FLUID => {
                        let m = k.macros_with(&self.cell(p, c), kick);
                        let w = [0, 1, 2].map(|a| m[a + 1] - kick[a]);
                        self.range |= k.macro_range(&m) | k.stored_velocity_range(&w);
                        m
                    }
                    FLAG_INACTIVE => continue,
                    flag => {
                        let w = self.wall[flag as usize - 1];
                        [0, w[0], w[1], w[2]]
                    }
                };
                for (i, v) in m.iter().enumerate() {
                    self.m[macro_index(p, i, c)] = *v;
                }
            }
        }
        // phase (b)
        let dst = 1 - self.src;
        for p in 0..self.n_patches() {
            for c in 0..PATCH_CELLS {
                if self.flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                    continue;
                }
                let grad = has_grad.then(|| {
                    let own = self.macros(p, c);
                    let mut g = IntGrad::default();
                    for axis in 0..3 {
                        let mut d = [0i32; 3];
                        d[axis] = -1;
                        let minus = self.along(p, c, d);
                        d[axis] = 1;
                        let plus = self.along(p, c, d);
                        (g.u[axis], g.rho[axis]) = k.gradient_axis(&own, &minus, &plus);
                    }
                    g
                });
                let out = k.collide_cell(&self.cell(p, c), grad.as_ref(), kick);
                self.range |= out.range;
                for q in 0..Q {
                    let Some((pn, tc)) = neighbour(&self.nbr, p, c, C[q]) else {
                        continue;
                    };
                    match self.flags[pn * PATCH_CELLS + tc] {
                        FLAG_FLUID => self.f[dst][f_index(pn, q, tc)] = out.f[q],
                        FLAG_INACTIVE => {}
                        flag => {
                            let back =
                                k.reflect(out.f[q], q, out.rho, &self.wall[flag as usize - 1]);
                            self.range |= k.stored_range(q, back);
                            self.f[dst][f_index(p, Q - 1 - q, c)] = back;
                        }
                    }
                }
            }
        }
        self.src = dst;
    }

    fn f_bits(&self) -> Vec<u64> {
        self.f[self.src].iter().map(|&v| v as u64).collect()
    }

    fn m_bits(&self) -> Vec<u64> {
        self.m.iter().map(|&v| v as u64).collect()
    }
}

/// Fills the fluid cells of `F_src` with the equilibrium of a smooth field plus a random
/// non-equilibrium part, converted with `to_fix`.
fn init_field(grid: &UniformBox, level: &mut HostLevel, seed: u64, u_amp: f64, neq: f64) {
    let n = grid.n_cells();
    let mut rng = SplitMix64(seed);
    let tau = std::f64::consts::TAU;
    for p in 0..level.n_patches() {
        for c in 0..PATCH_CELLS {
            if level.flags()[p * PATCH_CELLS + c] != FLAG_FLUID {
                continue;
            }
            let x = grid.position(p, c);
            let ph: [f64; 3] = std::array::from_fn(|a| tau * (x[a] as f64 + 0.5) / n[a] as f64);
            let rho = 1.0 + 0.02 * ph[0].sin() * ph[1].cos();
            let u = [
                u_amp * ph[1].sin() * ph[2].cos(),
                u_amp * ph[2].sin() * ph[0].cos(),
                u_amp * ph[0].sin() * ph[1].cos(),
            ];
            let eq = cell::equilibrium(rho, u).unwrap();
            for q in 0..Q {
                let v = eq[q] + neq * W[q] * rng.range(-1.0, 1.0);
                level.f_src_bits_mut()[f_index(p, q, c)] = cell::to_fix(v, S) as u64;
            }
        }
    }
}

/// A box with everything the specification asks the bit comparison to contain: a wall at
/// rest, a wall moving in its plane, a wall with a velocity component along its normal, and
/// a block of inactive cells.
fn mixed_box(np: [usize; 3]) -> (UniformBox, HostLevel) {
    let bc = [
        AxisBc::Periodic,
        AxisBc::Walls { lo: 0, hi: 1 },
        AxisBc::Walls { lo: 2, hi: 3 },
    ];
    let wall_u = vec![
        [0.0; 3],
        [0.05, 0.0, 0.02],
        [0.03, -0.02, 0.0],
        [0.01, 0.01, 0.01],
    ];
    let grid = UniformBox::new(np, bc, true).unwrap();
    let mut level = grid.build(STORAGE, wall_u).unwrap();
    // a block of 3 x 2 x 2 inactive cells in the fluid, across a patch boundary
    for x in 3..6 {
        for y in 5..7 {
            for z in 3..5 {
                let (p, c) = grid.locate([x, y, z]);
                level.flags_mut()[p * PATCH_CELLS + c] = FLAG_INACTIVE;
            }
        }
    }
    level.validate().unwrap();
    init_field(&grid, &mut level, 3, 0.04, 2e-3);
    (grid, level)
}

fn mixed_params() -> Params {
    int_params(2e-3, 1.0, 0.98, 0.325, [1e-5, -2e-5, 3e-6])
}

fn m_bits(level: &HostLevel) -> Vec<u64> {
    level.m().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn steps_match_the_rust_reference_on_cpu_and_gpu() {
    const STEPS: usize = 30;
    let (_, level) = mixed_box([3, 3, 2]);
    let p = mixed_params();
    let n = level.n_patches();
    assert_eq!(level.stored_range_flags(), 0);

    let k = ref_kernel(&p);
    let mut reference = RefLevel::from_host(&level);
    for _ in 0..STEPS {
        reference.step(&k, &kick_fix(&p), p.has_grad());
    }
    assert_eq!(reference.range, 0, "reference: range record");

    println!(
        "{n} patches, {STEPS} steps, walls (rest, in plane, with normal part), inactive cells, force, WALE, blend 0.98"
    );
    println!("implementation        F slots differing  M entries differing  range record");
    let report = |name: &str, got: &HostLevel, flags: u32| {
        let (df, _) = count_diff(&reference.f_bits(), got.f_src_bits());
        let (dm, _) = count_diff(&reference.m_bits(), &m_bits(got));
        println!("{name:20}  {df:17}  {dm:19}  {flags:12}");
        assert_eq!((df, dm, flags), (0, 0, 0), "{name}");
    };

    for (name, threads, check) in [
        ("CPU 1 thread", 1, RangeCheck::On),
        ("CPU 8 threads", 8, RangeCheck::On),
        ("CPU unchecked", 8, RangeCheck::Off),
        ("CPU every operation", 8, RangeCheck::Full),
    ] {
        let mut cpu = level.clone();
        let stepper = CpuStepper::new(threads).unwrap();
        let pc = with_check(&p, check);
        for _ in 0..STEPS {
            stepper.step(&mut cpu, &pc).unwrap();
        }
        let flags = cpu.range_flags();
        report(name, &cpu, flags);
    }

    if !lbm_kernels::gpu_for_test() {
        return;
    }
    for (name, check) in [
        ("GPU", RangeCheck::On),
        ("GPU unchecked", RangeCheck::Off),
        ("GPU every operation", RangeCheck::Full),
    ] {
        let mut host = level.clone();
        let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
        let pc = with_check(&p, check);
        for _ in 0..STEPS {
            gpu.step(&pc).unwrap();
        }
        gpu.download_f(&mut host, 0..n).unwrap();
        gpu.download_m(&mut host, 0..n).unwrap();
        let flags = gpu.range_flags().unwrap();
        report(name, &host, flags);
    }
}

#[test]
fn split_run_equals_the_single_device_run() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    const STEPS: usize = 24;
    let (_, level) = mixed_box([6, 4, 3]);
    let p = mixed_params();
    let n = level.n_patches();
    let mut single = level.clone();
    let stepper = CpuStepper::new(8).unwrap();
    for _ in 0..STEPS {
        stepper.step(&mut single, &p).unwrap();
    }
    assert_eq!(single.range_flags(), 0);
    println!("{n} patches, {STEPS} steps");
    println!("GPU|CPU patches  mode         F slots differing  M entries differing  range record");
    for (share, mode) in [
        (0.5, ExchangeMode::Synchronous),
        (0.5, ExchangeMode::Overlapped),
        (0.8, ExchangeMode::Overlapped),
        (0.15, ExchangeMode::Overlapped),
    ] {
        let split = (share * n as f64) as usize;
        let owner: Vec<u8> = (0..n).map(|i| (i >= split) as u8).collect();
        let mut pair = CoupledLevel::new(0, &level, &owner, 8).unwrap();
        for _ in 0..STEPS {
            pair.step(&p, mode).unwrap();
        }
        let mut got = level.clone();
        pair.collect(&mut got).unwrap();
        let flags = pair.range_flags().unwrap();
        let (df, _) = count_diff(single.f_src_bits(), got.f_src_bits());
        let (dm, _) = count_diff(&m_bits(&single), &m_bits(&got));
        println!(
            "{split:7}|{:<7}  {:11}  {df:17}  {dm:19}  {flags:12}",
            n - split,
            format!("{mode:?}").to_lowercase()
        );
        assert_eq!((df, dm, flags), (0, 0, 0));
    }
}

#[test]
fn checkpoint_of_the_integers_continues_bit_for_bit() {
    let (grid, level) = mixed_box([3, 3, 2]);
    let p = mixed_params();
    let stepper = CpuStepper::new(4).unwrap();
    let mut straight = level.clone();
    for _ in 0..20 {
        stepper.step(&mut straight, &p).unwrap();
    }
    let mut first = level.clone();
    for _ in 0..10 {
        stepper.step(&mut first, &p).unwrap();
    }
    // the checkpoint: the raw integers of F_src; M is not kept
    let saved: Vec<u64> = first.f_src_bits().to_vec();
    let mut resumed = grid.build(STORAGE, level.wall_u().to_vec()).unwrap();
    resumed.flags_mut().copy_from_slice(level.flags());
    resumed.f_src_bits_mut().copy_from_slice(&saved);
    for _ in 0..10 {
        stepper.step(&mut resumed, &p).unwrap();
    }
    let (df, _) = count_diff(straight.f_src_bits(), resumed.f_src_bits());
    let (dm, _) = count_diff(&m_bits(&straight), &m_bits(&resumed));
    println!("20 steps against 10 + checkpoint + 10: {df} F slots and {dm} M entries differ");
    assert_eq!((df, dm), (0, 0));
}

// ------------------------------------------------------------------ conservation

/// Sum of the stored integers of the fluid cells and of their first moments.
fn totals(level: &HostLevel) -> (i128, [i128; 3]) {
    let f = level.f_src_bits();
    let mut m = 0i128;
    let mut j = [0i128; 3];
    for p in 0..level.n_patches() {
        for c in 0..PATCH_CELLS {
            if level.flags()[p * PATCH_CELLS + c] != FLAG_FLUID {
                continue;
            }
            for q in 0..Q {
                let v = i128::from(f[f_index(p, q, c)] as i64);
                m += v;
                for a in 0..3 {
                    j[a] += i128::from(C[q][a]) * v;
                }
            }
        }
    }
    (m, j)
}

/// Sum over the fluid cells of `ra = su(A, rho)`, from the M buffer of the step.
/// The sum of `su(K, rho)` over the fluid cells, `K` the kick: what a collision pass adds to
/// the momentum.
fn force_sum(level: &HostLevel, a: &[i64; 3]) -> [i128; 3] {
    let mut sum = [0i128; 3];
    for p in 0..level.n_patches() {
        for c in 0..PATCH_CELLS {
            if level.flags()[p * PATCH_CELLS + c] != FLAG_FLUID {
                continue;
            }
            let rho = ONE + level.macro_at_int(p, c)[0];
            for i in 0..3 {
                if a[i] != 0 {
                    sum[i] += i128::from(mul_w(a[i], rho));
                }
            }
        }
    }
    sum
}

#[test]
fn mass_and_momentum_are_conserved_to_the_bit() {
    const STEPS: usize = 200;
    let stepper = CpuStepper::new(8).unwrap();
    println!(
        "case                              steps  mass change  momentum change less the force"
    );

    // periodic box, no force: nothing changes
    let grid = UniformBox::new([4, 4, 4], [AxisBc::Periodic; 3], true).unwrap();
    for (name, p) in [
        (
            "periodic, blend, WALE",
            int_params(1e-3, 1.0, 0.98, 0.325, [0.0; 3]),
        ),
        (
            "periodic, cumulant only",
            int_params(1e-4, 0.625, 1.0, 0.0, [0.0; 3]),
        ),
        (
            "periodic, blend, WALE, force",
            int_params(1e-3, 1.0, 0.98, 0.325, [2e-5, -1e-5, 7e-6]),
        ),
    ] {
        let mut level = grid.build(STORAGE, vec![]).unwrap();
        init_field(&grid, &mut level, 9, 0.05, 2e-3);
        let a = kick_fix(&p);
        let (m0, _) = totals(&level);
        let mut worst = 0i128;
        for _ in 0..STEPS {
            let (_, j_before) = totals(&level);
            stepper.macro_pass(&mut level, &p).unwrap();
            let ra = force_sum(&level, &a);
            stepper.collide_push(&mut level, &p).unwrap();
            level.swap();
            let (m, j) = totals(&level);
            assert_eq!(m, m0, "{name}: mass");
            for c in 0..3 {
                worst = worst.max((j[c] - j_before[c] - ra[c]).abs());
            }
        }
        println!("{name:32}  {STEPS:5}  {:11}  {worst}", 0);
        assert_eq!(worst, 0, "{name}: momentum");
        assert_eq!(level.range_flags(), 0, "{name}: range record");
    }

    // walls at rest and plane walls moving in their plane change no mass; the velocities
    // 1/16 and 1/32 make ties in the wall term common
    let walls = [
        AxisBc::Periodic,
        AxisBc::Walls { lo: 0, hi: 1 },
        AxisBc::Periodic,
    ];
    let grid = UniformBox::new([4, 3, 4], walls, true).unwrap();
    for (name, wall_u, accel) in [
        (
            "walls at rest, force",
            vec![[0.0; 3], [0.0; 3]],
            [3e-5, 0.0, -1e-5],
        ),
        (
            "moving walls, ties",
            vec![[0.0625, 0.0, -0.03125], [-0.125, 0.0, 0.0625]],
            [0.0; 3],
        ),
        (
            "moving walls, general",
            vec![[0.0437, 0.0, 0.0213], [-0.0391, 0.0, 0.0127]],
            [1e-5, 0.0, 0.0],
        ),
    ] {
        let p = int_params(2e-3, 1.0, 0.98, 0.325, accel);
        let mut level = grid.build(STORAGE, wall_u).unwrap();
        init_field(&grid, &mut level, 21, 0.03, 2e-3);
        let (m0, _) = totals(&level);
        for _ in 0..STEPS {
            stepper.step(&mut level, &p).unwrap();
            assert_eq!(totals(&level).0, m0, "{name}: mass");
        }
        println!("{name:32}  {STEPS:5}  {:11}  (walls give momentum)", 0);
        assert_eq!(level.range_flags(), 0, "{name}: range record");
    }

    if !lbm_kernels::gpu_for_test() {
        return;
    }
    // the same on the GPU: periodic with force, and the moving walls
    let grid = UniformBox::new([4, 4, 4], [AxisBc::Periodic; 3], true).unwrap();
    let p = int_params(1e-3, 1.0, 0.98, 0.325, [2e-5, -1e-5, 7e-6]);
    let mut host = grid.build(STORAGE, vec![]).unwrap();
    init_field(&grid, &mut host, 9, 0.05, 2e-3);
    let n = host.n_patches();
    let a = kick_fix(&p);
    let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
    let (m0, mut j_before) = totals(&host);
    let mut worst = 0i128;
    for _ in 0..50 {
        gpu.macro_pass(&p).unwrap();
        gpu.download_m(&mut host, 0..n).unwrap();
        let ra = force_sum(&host, &a);
        gpu.collide_push(&p).unwrap();
        gpu.swap().unwrap();
        gpu.download_f(&mut host, 0..n).unwrap();
        let (m, j) = totals(&host);
        assert_eq!(m, m0, "GPU: mass");
        for c in 0..3 {
            worst = worst.max((j[c] - j_before[c] - ra[c]).abs());
        }
        j_before = j;
    }
    println!("{:32}  {:5}  {:11}  {worst}", "GPU periodic, force", 50, 0);
    assert_eq!(worst, 0);
    assert_eq!(gpu.range_flags().unwrap(), 0);
}

// ------------------------------------------------------------------ range record

/// One cell of an 8^3 periodic box at rest is replaced by `df`; the record after one step.
fn record_of_one_cell(df: &[i64; Q], p: &Params) -> (u32, u32, u8) {
    let grid = UniformBox::new([2, 2, 2], [AxisBc::Periodic; 3], false).unwrap();
    let mut level = grid.build(STORAGE, vec![]).unwrap();
    let (pp, c) = grid.locate([3, 4, 2]);
    for (q, &v) in df.iter().enumerate() {
        level.f_src_bits_mut()[f_index(pp, q, c)] = v as u64;
    }
    let mut reference = RefLevel::from_host(&level);
    reference.step(&ref_kernel(p), &kick_fix(p), p.has_grad());
    let mut host = level.clone();
    let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
    gpu.step(p).unwrap();
    let on_gpu = gpu.range_flags().unwrap();
    gpu.clear_range_flags().unwrap();
    assert_eq!(gpu.range_flags().unwrap(), 0);
    CpuStepper::new(4).unwrap().step(&mut level, p).unwrap();
    let on_cpu = level.range_flags();
    level.clear_range_flags();
    assert_eq!(level.range_flags(), 0);
    (on_cpu, on_gpu, reference.range)
}

#[test]
fn each_range_check_is_recorded() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let fix = |v: [f64; Q]| v.map(|x| cell::to_fix(x, S));
    let plain = int_params(1e-3, 1.0, 1.0, 0.0, [0.0; 3]);
    println!("violation                       CPU  GPU  Rust reference  expected");
    let report = |name: &str, got: (u32, u32, u8), bit: u32| {
        println!("{name:30}  {:3}  {:3}  {:14}  {bit}", got.0, got.1, got.2);
        assert_eq!(got, (bit, bit, bit as u8), "{name}");
    };

    // R1: density deviation 0.66 (the limit is 5/8)
    let df = fix(cell::equilibrium(1.66, [0.0; 3]).unwrap());
    report(
        "R1 drho = 0.66",
        record_of_one_cell(&df, &plain),
        range::DENSITY,
    );

    // R2: velocity 0.8 at density 0.6, whose stored values stay inside R5
    let df = fix(cell::equilibrium(0.6, [0.8, 0.0, 0.0]).unwrap());
    report(
        "R2 u_x = 0.8",
        record_of_one_cell(&df, &plain),
        range::VELOCITY,
    );

    // R3: P_xx = 0.3 with no mass and no momentum
    let mut v = [0.0; Q];
    v[lbm_core::dir_index(1, 0, 0)] = 0.15;
    v[lbm_core::dir_index(-1, 0, 0)] = 0.15;
    v[lbm_core::dir_index(0, 0, 0)] = -0.3;
    report(
        "R3 N_xx = 0.3",
        record_of_one_cell(&fix(v), &plain),
        range::STRESS,
    );

    // R5: an equilibrium inside R1 and R2 (drho 0.45, u 0.3 along the diagonal) has
    // corner-direction values above 1/32
    let df = fix(cell::equilibrium(1.45, [0.3; 3]).unwrap());
    report(
        "R5 corner values",
        record_of_one_cell(&df, &plain),
        range::VALUE,
    );

    // nothing: the same box at rest with one cell slightly disturbed
    let df = fix(cell::equilibrium(1.01, [0.02, -0.01, 0.0]).unwrap());
    report("none", record_of_one_cell(&df, &plain), 0);

    // R4: a rough velocity field with a large WALE constant
    let p = int_params(1e-3, 1.0, 1.0, 2.0, [0.0; 3]);
    let grid = UniformBox::new([2, 2, 2], [AxisBc::Periodic; 3], false).unwrap();
    let mut level = grid.build(STORAGE, vec![]).unwrap();
    let mut rng = SplitMix64(8);
    for pp in 0..level.n_patches() {
        for c in 0..PATCH_CELLS {
            let u = [0, 1, 2].map(|_| rng.range(-0.15, 0.15));
            let df = fix(cell::equilibrium(1.0, u).unwrap());
            for (q, &v) in df.iter().enumerate() {
                level.f_src_bits_mut()[f_index(pp, q, c)] = v as u64;
            }
        }
    }
    assert_eq!(level.stored_range_flags(), 0);
    let mut reference = RefLevel::from_host(&level);
    reference.step(&ref_kernel(&p), &[0; 3], true);
    let mut host = level.clone();
    let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
    gpu.step(&p).unwrap();
    CpuStepper::new(4).unwrap().step(&mut level, &p).unwrap();
    let got = (
        level.range_flags(),
        gpu.range_flags().unwrap(),
        reference.range,
    );
    println!(
        "{:30}  {:3}  {:3}  {:14}  {} set",
        "R4 nu_t above 1/8",
        got.0,
        got.1,
        got.2,
        range::VISCOSITY
    );
    for bits in [got.0, got.1, u32::from(got.2)] {
        assert_ne!(bits & range::VISCOSITY, 0);
    }

    // R5 by a reflected value: fluid moving at -0.2 along the diagonal toward a wall at the
    // limit of wall velocities, 1/4 along the diagonal. The corner value toward the wall,
    // 0.014, is inside its limit 1/32; reflected, the wall adds 0.75 / 36 = 0.021.
    let walls = [
        AxisBc::Periodic,
        AxisBc::Walls { lo: 0, hi: 1 },
        AxisBc::Periodic,
    ];
    let grid = UniformBox::new([2, 2, 2], walls, false).unwrap();
    let mut level = grid.build(STORAGE, vec![[0.25; 3], [0.0; 3]]).unwrap();
    let moving = fix(cell::equilibrium(1.0, [-0.2; 3]).unwrap());
    for pp in 0..level.n_patches() {
        for c in 0..PATCH_CELLS {
            if level.flags()[pp * PATCH_CELLS + c] != FLAG_FLUID {
                continue;
            }
            for (q, &v) in moving.iter().enumerate() {
                level.f_src_bits_mut()[f_index(pp, q, c)] = v as u64;
            }
        }
    }
    assert_eq!(level.stored_range_flags(), 0);
    let mut reference = RefLevel::from_host(&level);
    reference.step(&ref_kernel(&plain), &[0; 3], false);
    let mut host = level.clone();
    let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
    gpu.step(&plain).unwrap();
    CpuStepper::new(4)
        .unwrap()
        .step(&mut level, &plain)
        .unwrap();
    report(
        "R5 reflected value",
        (
            level.range_flags(),
            gpu.range_flags().unwrap(),
            reference.range,
        ),
        range::VALUE,
    );

    // a wall faster than 1/4 is refused by the host stepper, and recorded as R2 by the GPU
    let mut level = grid
        .build(STORAGE, vec![[0.0; 3], [0.3, 0.0, 0.0]])
        .unwrap();
    let err = CpuStepper::new(1)
        .unwrap()
        .step(&mut level, &plain)
        .unwrap_err();
    println!("wall velocity 0.3 on the CPU: {err}");
    let mut gpu = GpuLevel::from_host(0, &mut level).unwrap();
    gpu.step(&plain).unwrap();
    let bits = gpu.range_flags().unwrap();
    println!("wall velocity 0.3 on the GPU: record {bits}");
    assert_eq!(bits, range::VELOCITY);

    // the host's check of what it stores itself
    let mut level = grid.build(STORAGE, vec![[0.0; 3]; 2]).unwrap();
    assert_eq!(level.stored_range_flags(), 0);
    let (pp, c) = grid.locate([1, 3, 2]);
    level.f_src_bits_mut()[f_index(pp, lbm_core::dir_index(1, 1, 1), c)] =
        cell::to_fix(0.032, S) as u64;
    assert_eq!(level.stored_range_flags(), range::VALUE);
}

/// A value at the limit `lim` (just inside), or anywhere inside, or small.
fn pick(rng: &mut SplitMix64, lim: f64) -> f64 {
    let edge = lim * (1.0 - 1.0 / (1u64 << 40) as f64);
    match rng.next_u64() % 8 {
        0 | 1 => edge,
        2 | 3 => -edge,
        4 | 5 => rng.range(-lim, lim),
        6 => rng.range(-lim, lim) * 1e-2,
        _ => 0.0,
    }
}

/// Ten raw moments of a cell with the given density deviation, collision velocity and
/// non-equilibrium second moments (`xx, yy, zz, xy, xz, yz`), for the kick `kick`: the stored
/// velocity is `w = u - kick` and the second moments are about it (`docs/spec/force.md` 2.2).
fn moments_of(drho: f64, u: [f64; 3], n: [f64; 6], kick: [f64; 3]) -> [i64; 10] {
    let rho = 1.0 + drho;
    let w: [f64; 3] = std::array::from_fn(|i| u[i] - kick[i]);
    let j: [f64; 3] = std::array::from_fn(|i| w[i] * rho);
    let diag = |i: usize| n[i] + w[i] * (2.0 * j[i] - rho * w[i]) + drho / 3.0;
    let off = |k: usize, a: usize, b: usize| n[k] + w[a] * j[b] + w[b] * (j[a] - rho * w[a]);
    [
        drho,
        j[0],
        j[1],
        j[2],
        diag(0),
        diag(1),
        diag(2),
        off(3, 0, 1),
        off(4, 0, 2),
        off(5, 1, 2),
    ]
    .map(|v| cell::to_fix(v, S))
}

#[test]
fn no_operation_leaves_64_bits_inside_the_working_range() {
    const CASES: usize = 40_000;
    // nu, r_zeta, sigma, C_w
    let settings = [
        (0.125, 1.0, 0.0, 0.0),
        (0.125, 1.0, 63.0 / 64.0, 0.0),
        (0.125, 2.0 / 3.0, 1.0, 0.0),
        (1e-5, 1.0, 0.0, 0.0),
        (1e-5, 1000.0, 63.0 / 64.0, 0.0),
        (1e-5, 1.0, 1.0, 0.0),
        (1e-3, 1.0, 0.98, 0.325),
        // with the subgrid model nu must leave room for nu_t
        (0.05, 1.0, 0.5, 0.325),
    ];
    let inside_bits = range::DENSITY | range::VELOCITY | range::STRESS | range::VISCOSITY;
    println!("nu       r_zeta  sigma   C_w    cases  inside R1-R4  wrapped inside  R5 set inside");
    let mut rng = SplitMix64(4);
    for (nu, r_zeta, sigma, c_wale) in settings {
        let (mut inside, mut wrapped, mut r5) = (0usize, 0usize, 0usize);
        for _ in 0..CASES {
            let a = [0, 1, 2].map(|_| pick(&mut rng, 1.0 / 64.0));
            let p = int_params(nu, r_zeta, sigma, c_wale, a);
            let mo = moments_of(
                pick(&mut rng, 0.625),
                [0, 1, 2].map(|_| pick(&mut rng, 0.75)),
                [0; 6].map(|_| pick(&mut rng, 0.25)),
                a,
            );
            let g = IntGradients {
                velocity: [0, 1, 2]
                    .map(|_| [0, 1, 2].map(|_| cell::to_fix(pick(&mut rng, 4.0 / 3.0), S))),
                density: [0, 1, 2].map(|_| cell::to_fix(pick(&mut rng, 0.625), S)),
            };
            let grad = p.has_grad().then_some(&g);
            let (df_on, flags_on) = cell::int_collide_moments(&p, S, &mo, grad).unwrap();
            let (df_full, flags_full) =
                cell::int_collide_moments(&with_check(&p, RangeCheck::Full), S, &mo, grad).unwrap();
            assert_eq!(flags_full & !range::WRAPPED, flags_on);
            if flags_on & inside_bits != 0 {
                continue;
            }
            inside += 1;
            wrapped += (flags_full & range::WRAPPED != 0) as usize;
            r5 += (flags_on & range::VALUE != 0) as usize;
            assert_eq!(df_full, df_on);
        }
        println!(
            "{nu:<7}  {r_zeta:<6.3}  {sigma:<6.4}  {c_wale:<5}  {CASES:5}  {inside:12}  {wrapped:14}  {r5:13}"
        );
        assert_eq!(wrapped, 0, "an operation wrapped inside the working range");
        // at sigma 0 and nu 1/8 the finite-difference stress of steep gradients leaves R3 after
        // blending, so only a few per cent of these draws stay inside
        assert!(inside > CASES / 50, "too few cases inside the range");
    }

    // the check itself: far outside the range it does report
    let p = with_check(
        &int_params(0.125, 1.0, 63.0 / 64.0, 0.0, [0.0; 3]),
        RangeCheck::Full,
    );
    let mo = moments_of(0.0, [0.0; 3], [3.9, -3.9, 3.9, 3.9, -3.9, 3.9], [0.0; 3]);
    let g = IntGradients {
        velocity: [[cell::to_fix(7.9, S); 3]; 3],
        density: [0; 3],
    };
    let (_, flags) = cell::int_collide_moments(&p, S, &mo, Some(&g)).unwrap();
    println!("N = 3.9, gradient 7.9, sigma = 63/64: flags {flags}");
    assert_ne!(flags & range::WRAPPED, 0);
    assert_ne!(flags & range::STRESS, 0);
}

// ------------------------------------------------------------------ against fp64

#[test]
fn integer_and_fp64_kernels_agree() {
    const STEPS: usize = 100;
    const LIMIT: f64 = 1e-12;
    let (grid, level) = mixed_box([3, 3, 2]);
    let p = mixed_params();
    let fp = Params {
        arithmetic: Arithmetic::Fp64,
        ..p
    };
    // the same initial state in fp64 slots
    let mut level_fp = grid.build(Storage::Fp64, level.wall_u().to_vec()).unwrap();
    level_fp.flags_mut().copy_from_slice(level.flags());
    for (dst, &src) in level_fp.f_src_bits_mut().iter_mut().zip(level.f_src_bits()) {
        *dst = cell::to_f64(src as i64, S).to_bits();
    }
    let mut level = level;
    let stepper = CpuStepper::new(8).unwrap();
    for _ in 0..STEPS {
        stepper.step(&mut level, &p).unwrap();
        stepper.step(&mut level_fp, &fp).unwrap();
    }
    let mut worst = [0.0f64; 2];
    for pp in 0..level.n_patches() {
        for c in 0..PATCH_CELLS {
            if level.flags()[pp * PATCH_CELLS + c] != FLAG_FLUID {
                continue;
            }
            let a = level.macro_at_with(pp, c, p.arithmetic);
            let b = level_fp.macro_at(pp, c);
            worst[0] = worst[0].max((a[0] - b[0]).abs());
            for i in 1..4 {
                worst[1] = worst[1].max((a[i] - b[i]).abs());
            }
        }
    }
    println!(
        "after {STEPS} steps: largest difference of drho {:.3e}, of a velocity component {:.3e} (limit {LIMIT:e})",
        worst[0], worst[1]
    );
    assert!(worst[0] < LIMIT && worst[1] < LIMIT);
    assert_eq!(level.range_flags(), 0);
}
