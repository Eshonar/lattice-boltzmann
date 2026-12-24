//! Level coupling of the compressible model, one cell at a time (`docs/spec/compressible.md`
//! section 15, checks of 15.7 that need no kernels; the C++ = Rust bit comparison is in
//! `kernels.rs`).

use lbm_comp::force::{kick_velocity, pend_velocity, unpend_velocity};
use lbm_comp::level::{
    CellState, Children, LevelParams, OCTANTS, PROLONG_QUANTITIES, ProlongInput, STENCIL,
    defect_source, prolong_cell, prolong_state, rebuild_cell_at, reflux_cell,
    restrict_cell, theta_of,
};
use lbm_comp::{
    CellExtras, CompParams, CompSim, ENERGY_NONE, Force, ForceStep, collide_at, energy_to_f64,
    energy_to_fix, entropy_of, internal_energy, kinematic_viscosity, kinetic_energy, rates,
    rho_pow, sensor_of,
};
use lbm_core::{C, Q};
use lbm_ref::{Gradients, Lattice, wale};

/// xorshift64*, uniform in [-1, 1).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        v as f64 / (1u64 << 52) as f64 - 1.0
    }
}

fn air() -> CompParams {
    let mut par = CompParams::air(2e-3, 0.6);
    par.base.c_wale = 0.325;
    par
}

fn level(par: CompParams, force: ForceStep) -> LevelParams {
    LevelParams {
        par,
        force,
        use_grad: true,
        sa: None,
        sst: false,
    }
}

/// A rotating frame whose rate changes, at level `l` (force.md 5.1, 5.2): a field, a spin now
/// and a spin before.
fn frame(l: usize) -> ForceStep {
    let f = |omega_z: f64| {
        Force::frame([0.0, -3e-6, 1e-6], [1e-4, -5e-5, omega_z], [2e-7, 0.0, 1e-6], [6.0, 4.0, 4.0])
            .at_level(l)
    };
    ForceStep::new(&f(2e-4), &f(1.99e-4), l).expect("frame")
}

/// Mass, collision velocity `u = kick(w)` of the cell at `x` and the stress `N` (xx, yy, zz,
/// xy, xz, yz) the collision reads from a stored distribution at the temperature ratio
/// `theta`: the second central moments about the stored velocity `w = j / rho` (force.md 2.4).
fn read(f: &[f64; Q], force: &ForceStep, x: [f64; 3], theta: f64) -> (f64, [f64; 3], [f64; 6]) {
    let mut drho = 0.0;
    let mut j = [0.0; 3];
    let mut p = [[0.0; 3]; 3];
    for q in 0..Q {
        drho += f[q];
        for a in 0..3 {
            let ca = f64::from(C[q][a]);
            j[a] += ca * f[q];
            for b in 0..3 {
                p[a][b] += ca * f64::from(C[q][b]) * f[q];
            }
        }
    }
    let rho = 1.0 + drho;
    let w = [0, 1, 2].map(|a| j[a] / rho);
    let u = kick_velocity(force, x, w);
    let m = |a: usize, b: usize| p[a][b] - w[a] * j[b] - w[b] * j[a] + rho * w[a] * w[b];
    let e = drho / 3.0 + rho * (theta - 1.0) / 3.0;
    (
        drho,
        u,
        [m(0, 0) - e, m(1, 1) - e, m(2, 2) - e, m(0, 1), m(0, 2), m(1, 2)],
    )
}

/// `N^FD` of spec 5.1 written out (no Galilean terms: `cubic_fd`), with the rates of the
/// cell's first collision.
fn n_fd(lv: &LevelParams, s: &CellState, src: &[f64; 3]) -> [f64; 6] {
    let par = &lv.par;
    let rho = 1.0 + s.drho;
    let g = &s.grad_u;
    let nu_t = wale(g, par.base.c_wale);
    let (_, zeta_a) = sensor_of(g, s.theta, par.gamma, &par.sensor);
    let nu = kinematic_viscosity(par, rho, s.theta) + nu_t;
    let (w1, w2, _) = rates(par, s.theta, nu, zeta_a);
    let tr = g[0][0] + g[1][1] + g[2][2];
    let shear = rho * s.theta / (3.0 * w1);
    let bulk = 2.0 * rho * s.theta * par.bulk_factor() / (9.0 * w2) * tr;
    let diag = |a: usize| -2.0 * shear * (g[a][a] - tr / 3.0) - bulk - src[a] / 2.0;
    [
        diag(0),
        diag(1),
        diag(2),
        -shear * (g[0][1] + g[1][0]),
        -shear * (g[0][2] + g[2][0]),
        -shear * (g[1][2] + g[2][1]),
    ]
}

fn random_state(rng: &mut Rng, grad: f64) -> CellState {
    let mut s = CellState {
        drho: 0.1 * rng.next(),
        u: [0.3 * rng.next(), 0.3 * rng.next(), 0.3 * rng.next()],
        theta: 0.55 + 0.2 * rng.next(),
        ..CellState::default()
    };
    for a in 0..3 {
        for b in 0..3 {
            s.grad_u[a][b] = grad * rng.next();
        }
        s.grad_rho[a] = grad * rng.next();
        s.grad_theta[a] = grad * rng.next();
    }
    s
}

#[test]
fn rebuilt_cell_reads_back_its_state_and_stress() {
    let lat = Lattice::<f64>::new();
    let lv = level(air(), frame(0));
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let (mut e_mass, mut e_u, mut e_n) = (0.0f64, 0.0f64, 0.0f64);
    let mut sensed = 0;
    for i in 0..2000 {
        // every fourth sample in a compression that the shock sensor sees
        let mut s = random_state(&mut rng, 0.02);
        if i % 4 == 0 {
            for a in 0..3 {
                s.grad_u[a][a] = -0.03 - 0.02 * rng.next().abs();
            }
        }
        let src = defect_source(&lv, &s);
        if sensor_of(&s.grad_u, s.theta, lv.par.gamma, &lv.par.sensor).1 > 0.0 {
            sensed += 1;
        }
        let x = [6.0 + 6.0 * rng.next(), 4.0 + 4.0 * rng.next(), 4.0 + 4.0 * rng.next()];
        let f = rebuild_cell_at(&lat, &lv, &s, x, &src);
        let (drho, u, n) = read(&f, &lv.force, x, s.theta);
        let want = n_fd(&lv, &s, &src);
        e_mass = e_mass.max((drho - s.drho).abs());
        for a in 0..3 {
            e_u = e_u.max((u[a] - s.u[a]).abs());
        }
        for k in 0..6 {
            e_n = e_n.max((n[k] - want[k]).abs());
        }
    }
    println!(
        "rebuild read back over 2000 cells ({sensed} with the sensor): |d drho| {e_mass:.1e}, \
         |d u| {e_u:.1e}, |N - N^FD| {e_n:.1e} (tol 1e-15)"
    );
    assert!(sensed > 300);
    assert!(e_mass < 1e-15 && e_u < 1e-15 && e_n < 1e-15);
}

#[test]
fn the_collision_reads_the_rebuilt_stress_as_its_own() {
    // A rebuilt cell holds N = N^FD, so the blend of the collision changes nothing: the
    // collisions with sigma 0 (all N^FD) and sigma 1 (all N read) agree to rounding, and the
    // relaxed stress is N* = (1 - omega) N + (1 - omega / 2) S of the cell.
    let lat = Lattice::<f64>::new();
    let accel = [2e-5, 0.0, -1e-5];
    let lv = level(air(), ForceStep::uniform(accel, accel));
    let mut rng = Rng(0x0dd_ba11_cafe_f00d);
    let mut worst = 0.0f64;
    let mut worst_star = 0.0f64;
    for _ in 0..1000 {
        let s = random_state(&mut rng, 0.02);
        let src = defect_source(&lv, &s);
        let f = rebuild_cell_at(&lat, &lv, &s, [0.0; 3], &src);
        let rho = 1.0 + s.drho;
        let (_, zeta_a) = sensor_of(&s.grad_u, s.theta, lv.par.gamma, &lv.par.sensor);
        let ex = |sigma: f64| CellExtras {
            theta: s.theta,
            nu: kinematic_viscosity(&lv.par, rho, s.theta),
            source: src,
            zeta_a,
            sigma,
        };
        let grad = Gradients {
            u: s.grad_u,
            rho: s.grad_rho,
        };
        let mut par = lv.par;
        par.base.post_correction = false;
        let c0 = collide_at(&lat, &f, &ex(0.0), Some(&grad), &lv.force, [0.0; 3], &par);
        let c1 = collide_at(&lat, &f, &ex(1.0), Some(&grad), &lv.force, [0.0; 3], &par);
        for q in 0..Q {
            worst = worst.max((c0.f[q] - c1.f[q]).abs());
        }
        // the relaxed stress about the collision velocity u: the collision closed the
        // momentum on rho u (force.md 2.4), so u = j_post / rho
        let (_, _, nstar) = read(&c1.f, &ForceStep::NONE, [0.0; 3], s.theta);
        let n = n_fd(&lv, &s, &src);
        let (w1, w2) = (c1.omega1, c1.omega2);
        let tr = n[0] + n[1] + n[2];
        let str_ = src[0] + src[1] + src[2];
        for a in 0..3 {
            let dev = n[a] - tr / 3.0;
            let sdev = src[a] - str_ / 3.0;
            let want = (1.0 - w1) * dev + (1.0 - w1 / 2.0) * sdev
                + ((1.0 - w2) * tr + (1.0 - w2 / 2.0) * str_) / 3.0;
            worst_star = worst_star.max((nstar[a] - want).abs());
        }
        for k in 3..6 {
            worst_star = worst_star.max((nstar[k] - (1.0 - w1) * n[k]).abs());
        }
    }
    println!(
        "collision of rebuilt cells: |f(sigma 0) - f(sigma 1)| {worst:.1e} (tol 1e-15), \
         |N* - relation| {worst_star:.1e} (tol 1e-14)"
    );
    assert!(worst < 1e-15);
    assert!(worst_star < 1e-14);
}

/// Value and derivatives of a polynomial with terms up to cubic in each coordinate.
struct Poly {
    c: [[[f64; 4]; 4]; 4],
}

impl Poly {
    fn random(rng: &mut Rng, base: f64, scale: f64) -> Self {
        let mut c = [[[0.0; 4]; 4]; 4];
        for (i, ci) in c.iter_mut().enumerate() {
            for (j, cj) in ci.iter_mut().enumerate() {
                for (k, ck) in cj.iter_mut().enumerate() {
                    let order = (i + j + k) as i32;
                    *ck = scale * rng.next() * 0.5f64.powi(order);
                }
            }
        }
        c[0][0][0] = base;
        Poly { c }
    }

    fn eval(&self, x: [f64; 3]) -> (f64, [f64; 3]) {
        let pw = |v: f64, n: usize| v.powi(n as i32);
        let dpw = |v: f64, n: usize| if n == 0 { 0.0 } else { n as f64 * v.powi(n as i32 - 1) };
        let (mut v, mut d) = (0.0, [0.0; 3]);
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    let c = self.c[i][j][k];
                    v += c * pw(x[0], i) * pw(x[1], j) * pw(x[2], k);
                    d[0] += c * dpw(x[0], i) * pw(x[1], j) * pw(x[2], k);
                    d[1] += c * pw(x[0], i) * dpw(x[1], j) * pw(x[2], k);
                    d[2] += c * pw(x[0], i) * pw(x[1], j) * dpw(x[2], k);
                }
            }
        }
        (v, d)
    }
}

#[test]
fn ghost_of_a_cubic_field_is_exact() {
    let lv = level(air(), ForceStep::NONE);
    let gamma = lv.par.gamma;
    let mut rng = Rng(0x5eed_0f_c0ffee);
    let mut worst_v = 0.0f64;
    let mut worst_d = 0.0f64;
    for case in 0..64 {
        let fields = [
            Poly::random(&mut rng, 0.0, 0.02),
            Poly::random(&mut rng, 0.1, 0.05),
            Poly::random(&mut rng, -0.05, 0.05),
            Poly::random(&mut rng, 0.02, 0.05),
            Poly::random(&mut rng, 0.6, 0.02),
        ];
        let high = [case & 1 != 0, case & 2 != 0, case & 4 != 0];
        // coarse centres at integer positions around the nearest one at 0; the fine centre at
        // +-1/4; stencil cells -1 .. 2 (high) or -2 .. 1 (low)
        let first = high.map(|h| if h { -1.0 } else { -2.0 });
        let target = high.map(|h| if h { 0.25 } else { -0.25 });
        let mut stencil = [[0.0; STENCIL]; PROLONG_QUANTITIES];
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    let p = [first[0] + x as f64, first[1] + y as f64, first[2] + z as f64];
                    for (k, st) in stencil.iter_mut().enumerate() {
                        st[x + 4 * y + 16 * z] = fields[k].eval(p).0;
                    }
                }
            }
        }
        let inp = ProlongInput {
            stencil: Some(stencil),
            high,
            holder: [0.0; PROLONG_QUANTITIES],
            x: [0.0; 3],
            nt: [0.0; STENCIL],
            nt_holder: 0.0,
            sst: [[0.0; STENCIL]; 2],
            sst_holder: [0.0; 2],
        };
        let (s, a, used, _) = prolong_state(&lv, &lv, &inp);
        assert!(used);
        let ev = fields.each_ref().map(|p| p.eval(target));
        let rho = 1.0 + ev[0].0;
        let a_want = ev[4].0;
        let theta_want = a_want * rho.powf(gamma - 1.0);
        // d theta / dx in coarse units, then half for the fine level
        let dtheta = [0, 1, 2].map(|ax| {
            rho.powf(gamma - 1.0) * ev[4].1[ax]
                + (gamma - 1.0) * a_want * rho.powf(gamma - 2.0) * ev[0].1[ax]
        });
        worst_v = worst_v
            .max((s.drho - ev[0].0).abs())
            .max((a - a_want).abs())
            .max((s.theta - theta_want).abs());
        for b in 0..3 {
            worst_v = worst_v.max((s.u[b] - ev[1 + b].0).abs());
        }
        for ax in 0..3 {
            worst_d = worst_d
                .max((s.grad_rho[ax] - 0.5 * ev[0].1[ax]).abs())
                .max((s.grad_theta[ax] - 0.5 * dtheta[ax]).abs());
            for b in 0..3 {
                worst_d = worst_d.max((s.grad_u[ax][b] - 0.5 * ev[1 + b].1[ax]).abs());
            }
        }
    }
    println!(
        "ghost of cubic fields, 64 cases: values {worst_v:.1e}, fine-unit derivatives \
         {worst_d:.1e} (tol 1e-14)"
    );
    assert!(worst_v < 1e-14 && worst_d < 1e-14);
}

#[test]
fn ghost_falls_back_to_the_holder_cell() {
    let lat = Lattice::<f64>::new();
    let lv = level(air(), ForceStep::NONE);
    let holder = [0.01, 0.1, 0.0, -0.05, 0.6];
    // a stencil whose interpolated A is negative
    let mut stencil = [[0.0; STENCIL]; PROLONG_QUANTITIES];
    stencil[4] = [-1.0; STENCIL];
    let inp = ProlongInput {
        stencil: Some(stencil),
        high: [true, false, true],
        holder,
        x: [0.0; 3],
        nt: [0.0; STENCIL],
        nt_holder: 0.0,
        sst: [[0.0; STENCIL]; 2],
        sst_holder: [0.0; 2],
    };
    let g = prolong_cell(&lat, &lv, &lv, &inp);
    let missing = prolong_cell(
        &lat,
        &lv,
        &lv,
        &ProlongInput {
            stencil: None,
            ..inp.clone()
        },
    );
    assert!(!g.from_stencil && !missing.from_stencil);
    assert_eq!(g, missing);
    assert_eq!(g.a, holder[4]);
    let theta = holder[4] * rho_pow(1.0 + holder[0], lv.par.gamma);
    let (drho, u, n) = read(&g.f, &lv.force, [0.0; 3], theta);
    assert!((drho - holder[0]).abs() < 1e-16);
    for b in 0..3 {
        assert!((u[b] - holder[1 + b]).abs() < 1e-16);
    }
    // no gradient: no stress
    assert!(n.iter().all(|v| v.abs() < 1e-16), "{n:?}");
}

/// The total energy of a cell, `E` from `A` as the macroscopic pass writes it.
fn energy_of(par: &CompParams, rho: f64, u: &[f64; 3], theta: f64) -> i64 {
    energy_to_fix(internal_energy(rho, theta, par.gamma) + kinetic_energy(rho, u))
}

#[test]
fn uniform_state_passes_the_interface_unchanged() {
    let lat = Lattice::<f64>::new();
    let coarse = level(air(), ForceStep::NONE);
    let mut fine_par = air();
    fine_par.base.nu = coarse.par.base.nu * 2.0; // the fine level's lattice viscosity
    let fine = level(fine_par, ForceStep::NONE);
    let s = CellState {
        drho: 0.03,
        u: [0.2, -0.1, 0.05],
        theta: 0.55,
        ..CellState::default()
    };
    let rho = 1.0 + s.drho;
    let a = entropy_of(rho, s.theta, coarse.par.gamma);
    let e = energy_of(&coarse.par, rho, &s.u, s.theta);

    // coarse to fine
    let mut stencil = [[0.0; STENCIL]; PROLONG_QUANTITIES];
    let vals = [s.drho, s.u[0], s.u[1], s.u[2], a];
    for k in 0..PROLONG_QUANTITIES {
        stencil[k] = [vals[k]; STENCIL];
    }
    let ghost = prolong_cell(
        &lat,
        &fine,
        &coarse,
        &ProlongInput {
            stencil: Some(stencil),
            high: [false, true, false],
            holder: vals,
            x: [0.0; 3],
            nt: [0.0; STENCIL],
            nt_holder: 0.0,
            sst: [[0.0; STENCIL]; 2],
            sst_holder: [0.0; 2],
        },
    );
    assert!(ghost.from_stencil);
    let (drho_g, u_g, n_g) = read(&ghost.f, &fine.force, [0.0; 3], s.theta);
    let mut worst = (drho_g - s.drho).abs().max((ghost.a - a).abs());
    for b in 0..3 {
        worst = worst.max((u_g[b] - s.u[b]).abs());
    }
    for v in n_g {
        worst = worst.max(v.abs());
    }

    // fine to coarse: eight equal children with the same energy density
    let ch = Children {
        f: [ghost.f; OCTANTS],
        e: [e; OCTANTS],
        r: [0; OCTANTS],
        a: [a; OCTANTS],
        fluid: [true; OCTANTS],
        x: [0.0; 3],
        nt: [0.0; OCTANTS],
        sst: [[0.0; OCTANTS]; 2],
    };
    let cov = restrict_cell(&lat, &fine, &coarse, &ch, 1).expect("fluid children");
    assert_eq!((cov.e, cov.r), (e, 0));
    let theta_c = theta_of(&coarse.par, rho, &s.u, e, a);
    let (drho_c, u_c, n_c) = read(&cov.f, &coarse.force, [0.0; 3], cov.theta);
    worst = worst
        .max((drho_c - s.drho).abs())
        .max((cov.theta - theta_c).abs())
        .max((cov.theta - s.theta).abs())
        .max((cov.a - a).abs());
    for b in 0..3 {
        worst = worst.max((u_c[b] - s.u[b]).abs());
    }
    for v in n_c {
        worst = worst.max(v.abs());
    }

    // flux correction without a mismatch
    let mut f = cov.f;
    reflux_cell(cov.theta, 0.0, &[0.0; 3], &mut f);
    assert_eq!(f, cov.f);
    println!("uniform state through ghost and covered cell: worst {worst:.1e} (tol 1e-15)");
    assert!(worst < 1e-15);
}

/// The stored velocity `w = j / rho` and the density of a stored distribution.
fn stored(f: &[f64; Q]) -> (f64, [f64; 3]) {
    let (mut drho, mut j) = (0.0, [0.0; 3]);
    for q in 0..Q {
        drho += f[q];
        for a in 0..3 {
            j[a] += f64::from(C[q][a]) * f[q];
        }
    }
    let rho = 1.0 + drho;
    (rho, j.map(|v| v / rho))
}

/// A uniform physical velocity `V` crosses the interface as `V` (force.md 3, 5.3; F-T3 and
/// F-T8 one cell at a time): with a rotating frame (a field, a spin now and a spin before) on
/// both levels, a ghost made from a coarse stencil that holds `V` at every centre, and a
/// covered cell made from children that hold `V` at their centres, hold `V` again; the covered
/// cell keeps the children's internal energy (E moves as E + h, force.md 2.3) and so their
/// temperature.
#[test]
fn a_uniform_velocity_crosses_the_interface_with_a_force() {
    let lat = Lattice::<f64>::new();
    let coarse = level(air(), frame(0));
    let mut fine_par = air();
    fine_par.base.nu = coarse.par.base.nu * 2.0;
    let fine = level(fine_par, frame(1));
    let v = [0.12, -0.05, 0.03];
    let (drho, theta) = (0.02, 0.6);
    let rho = 1.0 + drho;
    let gamma = coarse.par.gamma;
    let a = entropy_of(rho, theta, gamma);
    let rho_e = internal_energy(rho, theta, gamma);
    let mut rng = Rng(0x0bad_cafe_1234_5678);
    let (mut worst_v, mut worst_e, mut worst_theta) = (0.0f64, 0.0f64, 0.0f64);
    for case in 0..64 {
        // the nearest coarse centre (level 0: centres at n + 1/2), the fine centre a quarter
        // of a coarse cell off it, stencil cells -1 .. 2 (high) or -2 .. 1 (low)
        let x0 = [6.5, 4.5, 3.5].map(|c: f64| c + (2.0 * rng.next()).round());
        let high = [case & 1 != 0, case & 2 != 0, case & 4 != 0];
        let first = high.map(|h| if h { -1.0 } else { -2.0 });
        let xf = [0, 1, 2].map(|k| x0[k] + if high[k] { 0.25 } else { -0.25 });
        let mut stencil = [[0.0; STENCIL]; PROLONG_QUANTITIES];
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    let off = [x, y, z];
                    let xc = [0, 1, 2].map(|k| x0[k] + first[k] + off[k] as f64);
                    // the collision velocity of a coarse cell whose physical velocity is V
                    let u = kick_velocity(&coarse.force, xc, unpend_velocity(&coarse.force, xc, v));
                    let i = x + 4 * y + 16 * z;
                    stencil[0][i] = drho;
                    for b in 0..3 {
                        stencil[1 + b][i] = u[b];
                    }
                    stencil[4][i] = a;
                }
            }
        }
        let inp = ProlongInput {
            stencil: Some(stencil),
            high,
            holder: [0.0; PROLONG_QUANTITIES],
            x: xf,
            nt: [0.0; STENCIL],
            nt_holder: 0.0,
            sst: [[0.0; STENCIL]; 2],
            sst_holder: [0.0; 2],
        };
        let ghost = prolong_cell(&lat, &fine, &coarse, &inp);
        assert!(ghost.from_stencil);
        let v_g = pend_velocity(&fine.force, xf, stored(&ghost.f).1);
        for b in 0..3 {
            worst_v = worst_v.max((v_g[b] - v[b]).abs());
        }

        // eight children of the coarse cell at x0 that hold V and the same internal energy
        let mut ch = Children {
            f: [[0.0; Q]; OCTANTS],
            e: [0; OCTANTS],
            r: [0; OCTANTS],
            a: [a; OCTANTS],
            fluid: [true; OCTANTS],
            x: x0,
            nt: [0.0; OCTANTS],
            sst: [[0.0; OCTANTS]; 2],
        };
        for k in 0..OCTANTS {
            let xk = [0, 1, 2].map(|ax| x0[ax] + if (k >> ax) & 1 == 1 { 0.25 } else { -0.25 });
            let w = unpend_velocity(&fine.force, xk, v);
            let s = CellState {
                drho,
                u: kick_velocity(&fine.force, xk, w),
                theta,
                ..CellState::default()
            };
            ch.f[k] = rebuild_cell_at(&lat, &fine, &s, xk, &[0.0; 3]);
            ch.e[k] = energy_to_fix(rho_e + kinetic_energy(rho, &w));
        }
        let cov = restrict_cell(&lat, &fine, &coarse, &ch, 1).expect("fluid children");
        let (rho_c, w_c) = stored(&cov.f);
        let v_c = pend_velocity(&coarse.force, x0, w_c);
        for b in 0..3 {
            worst_v = worst_v.max((v_c[b] - v[b]).abs());
        }
        assert_ne!(cov.e, ENERGY_NONE);
        worst_e = worst_e.max((energy_to_f64(cov.e) - kinetic_energy(rho_c, &w_c) - rho_e).abs());
        worst_theta = worst_theta.max((cov.theta - theta).abs());
    }
    println!(
        "uniform V through ghost and covered cell in a rotating frame, 64 cases: |V - V0| \
         {worst_v:.1e} (tol 1e-15), internal energy {worst_e:.1e}, theta {worst_theta:.1e} \
         (tol 1e-14)"
    );
    assert!(worst_v < 1e-15 && worst_e < 1e-14 && worst_theta < 1e-14);
}

#[test]
fn covered_cell_without_a_fluid_child_set() {
    let lat = Lattice::<f64>::new();
    let lv = level(air(), ForceStep::NONE);
    let ch = Children {
        f: [[0.0; Q]; OCTANTS],
        e: [ENERGY_NONE; OCTANTS],
        r: [0; OCTANTS],
        a: [1.0; OCTANTS],
        fluid: [false; OCTANTS],
        x: [0.0; 3],
        nt: [0.0; OCTANTS],
        sst: [[0.0; OCTANTS]; 2],
    };
    assert!(restrict_cell(&lat, &lv, &lv, &ch, 1).is_none());
    // one solid child: E is not kept, the gradient is zero, A is the mean of the others
    let mut rng = Rng(77);
    let mut ch = ch;
    for k in 0..OCTANTS {
        let s = CellState {
            drho: 0.01 * rng.next(),
            u: [0.1 * rng.next(), 0.1 * rng.next(), 0.0],
            theta: 0.55,
            ..CellState::default()
        };
        ch.f[k] = rebuild_cell_at(&lat, &lv, &s, [0.0; 3], &[0.0; 3]);
        ch.a[k] = entropy_of(1.0 + s.drho, s.theta, lv.par.gamma);
        ch.e[k] = energy_of(&lv.par, 1.0 + s.drho, &s.u, s.theta);
        ch.fluid[k] = k != 5;
    }
    let cov = restrict_cell(&lat, &lv, &lv, &ch, 1).expect("fluid children");
    assert_eq!(cov.e, ENERGY_NONE);
    let (_, _, n) = read(&cov.f, &lv.force, [0.0; 3], cov.theta);
    assert!(n.iter().all(|v| v.abs() < 1e-16), "{n:?}");
}

#[test]
fn flux_correction_moves_mass_and_momentum_and_keeps_the_stress() {
    let lat = Lattice::<f64>::new();
    let lv = level(air(), ForceStep::NONE);
    let mut rng = Rng(0xfeed_beef_0123_4567);
    let (mut e_m, mut e_j, mut e_n, mut e_iso) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for _ in 0..1000 {
        let s = random_state(&mut rng, 0.02);
        let src = defect_source(&lv, &s);
        let f0 = rebuild_cell_at(&lat, &lv, &s, [0.0; 3], &src);
        let dm = 2e-3 * rng.next();
        let dj = [2e-3 * rng.next(), 2e-3 * rng.next(), 2e-3 * rng.next()];
        let mut f = f0;
        reflux_cell(s.theta, dm, &dj, &mut f);
        let (drho0, u0, n0) = read(&f0, &lv.force, [0.0; 3], s.theta);
        let (drho1, u1, n1) = read(&f, &lv.force, [0.0; 3], s.theta);
        e_m = e_m.max((drho1 - drho0 - dm).abs());
        for a in 0..3 {
            let j0 = (1.0 + drho0) * u0[a];
            let j1 = (1.0 + drho1) * u1[a];
            e_j = e_j.max((j1 - j0 - dj[a]).abs());
        }
        for k in 0..6 {
            e_n = e_n.max((n1[k] - n0[k]).abs());
        }
        // the isothermal shape for comparison: w_q dm and +-dj/2 on the axis directions
        let mut g = f0;
        for q in 0..Q {
            g[q] += lat.w[q] * dm;
        }
        for a in 0..3 {
            let mut plus = [1i32, 1, 1];
            plus[a] = 2;
            let mut minus = [1i32, 1, 1];
            minus[a] = 0;
            let ix = |c: [i32; 3]| (c[0] + 3 * c[1] + 9 * c[2]) as usize;
            g[ix(plus)] += 0.5 * dj[a];
            g[ix(minus)] -= 0.5 * dj[a];
        }
        let (_, _, ng) = read(&g, &lv.force, [0.0; 3], s.theta);
        for k in 0..6 {
            e_iso = e_iso.max((ng[k] - n0[k]).abs());
        }
    }
    println!(
        "flux correction, |dm|, |dj| <= 2e-3, theta 0.35..0.75, |u| <= 0.3: mass {e_m:.1e}, \
         momentum {e_j:.1e}, |dN| {e_n:.1e} (tol 4e-16, the rounding of the reading); isothermal \n         shape |dN| \
         {e_iso:.1e}"
    );
    assert!(e_m < 4e-16 && e_j < 4e-16 && e_n < 4e-16);
}

/// Box with a shear wave and a sound wave on a mean flow at theta 0.55.
fn developed(n: usize) -> CompSim {
    let par = air();
    let gamma = par.gamma;
    let mut sim = CompSim::new(n, n, n, par);
    let k = 2.0 * std::f64::consts::PI / n as f64;
    let theta0 = 0.55;
    let c = (gamma * theta0 / 3.0).sqrt();
    sim.set_state(|x, y, z| {
        let (x, y, z) = (x as f64, y as f64, z as f64);
        let shear = 0.05 * (k * x).sin() + 0.03 * (k * z).cos();
        let p = 0.01 * (k * (y + z)).sin();
        let rho = 1.0 + p;
        let theta = theta0 * rho.powf(gamma - 1.0);
        let un = c * p / std::f64::consts::SQRT_2;
        (rho, [0.1, 0.05 + shear + un, -0.03 + un], theta)
    });
    sim
}

/// Copies the populations, entropy variables and total energies of `from`.
fn copy_state(from: &CompSim, to: &mut CompSim) {
    to.populations_mut().copy_from_slice(from.populations());
    to.entropy_mut().copy_from_slice(from.entropy());
    to.energy_state_mut().copy_from_slice(from.stored_energy());
}

/// Differences of density and velocity between two boxes: `[max drho, max u, rms drho,
/// rms u]` (the velocity over its three components).
fn distance(a: &CompSim, b: &CompSim) -> [f64; 4] {
    let (ma, mb) = (a.macroscopic(), b.macroscopic());
    let mut d = [0.0f64; 4];
    for (x, y) in ma.iter().zip(&mb) {
        let dr = (x[0] - y[0]).abs();
        d[0] = d[0].max(dr);
        d[2] += dr * dr;
        for k in 1..4 {
            let du = (x[k] - y[k]).abs();
            d[1] = d[1].max(du);
            d[3] += du * du;
        }
    }
    d[2] = (d[2] / ma.len() as f64).sqrt();
    d[3] = (d[3] / (3 * ma.len()) as f64).sqrt();
    d
}

#[test]
fn restart_from_rebuilt_cells_follows_the_developed_flow() {
    let n = 32;
    let lat = Lattice::<f64>::new();
    let mut run = developed(n);
    run.run(200);
    let lv = level(*run.params(), ForceStep::NONE);
    // the state the next macroscopic pass will see
    let mac = run.macroscopic();
    let at = |x: usize, y: usize, z: usize| run.index(x % n, y % n, z % n);
    let mut rebuilt = developed(n);
    let mut equil = developed(n);
    copy_state(&run, &mut rebuilt);
    copy_state(&run, &mut equil);
    for i in 0..run.cells() {
        let [x, y, z] = run.coords(i);
        let m = &mac[i];
        let mut s = CellState {
            drho: m[0],
            u: [m[1], m[2], m[3]],
            theta: m[4],
            ..CellState::default()
        };
        for ax in 0..3 {
            let mut p = [x, y, z];
            p[ax] += 1;
            let ip = at(p[0], p[1], p[2]);
            p[ax] += n - 2;
            let im = at(p[0], p[1], p[2]);
            s.grad_rho[ax] = (mac[ip][0] - mac[im][0]) * 0.5;
            s.grad_theta[ax] = (mac[ip][4] - mac[im][4]) * 0.5;
            for b in 0..3 {
                s.grad_u[ax][b] = (mac[ip][1 + b] - mac[im][1 + b]) * 0.5;
            }
        }
        let src = defect_source(&lv, &s);
        rebuilt.populations_mut()[i] = rebuild_cell_at(&lat, &lv, &s, [0.0; 3], &src);
        let rho = 1.0 + s.drho;
        equil.populations_mut()[i] = lbm_comp::equilibrium(&lat, rho, &s.u, s.theta);
    }
    let (r0, e0) = (distance(&run, &rebuilt), distance(&run, &equil));
    println!(
        "at the restart: rebuilt max drho {:.1e} u {:.1e}, equilibrium max drho {:.1e} u {:.1e}",
        r0[0], r0[1], e0[0], e0[1]
    );
    println!("    steps   rebuilt / equilibrium: max drho   max u   rms drho   rms u");
    let mut worst_rms = 0.0f64;
    for k in [1usize, 5, 20, 50] {
        let done = run.steps() as usize - 200;
        for sim in [&mut run, &mut rebuilt, &mut equil] {
            sim.run(k - done.min(k));
        }
        let (r, e) = (distance(&run, &rebuilt), distance(&run, &equil));
        let q = [0, 1, 2, 3].map(|i| r[i] / e[i]);
        worst_rms = worst_rms.max(q[2]).max(q[3]);
        println!(
            "    {k:5}   {:>32.3} {:>7.3} {:>10.3} {:>7.3}   (equilibrium rms drho {:.1e}, u {:.1e})",
            q[0], q[1], q[2], q[3], e[2], e[3]
        );
    }
    println!("    accepted: rms ratios below 0.1");
    assert!(worst_rms < 0.1, "rebuilt restart not ten times closer: {worst_rms}");
}

/// Relative rms difference between the stored stress of a developed flow and `N^FD` from the
/// lattice gradients: `[trace, deviatoric diagonal, off-diagonal]`.
fn stress_gap(n: usize, steps: usize) -> [f64; 3] {
    let mut sim = developed(n);
    sim.run(steps);
    let lv = level(*sim.params(), ForceStep::NONE);
    let mac = sim.macroscopic();
    let at = |x: usize, y: usize, z: usize| sim.index(x % n, y % n, z % n);
    let (mut dd, mut nn) = ([0.0f64; 3], [0.0f64; 3]);
    for i in 0..sim.cells() {
        let [x, y, z] = sim.coords(i);
        let m = &mac[i];
        let mut s = CellState {
            drho: m[0],
            u: [m[1], m[2], m[3]],
            theta: m[4],
            ..CellState::default()
        };
        for ax in 0..3 {
            let mut p = [x, y, z];
            p[ax] += 1;
            let ip = at(p[0], p[1], p[2]);
            p[ax] += n - 2;
            let im = at(p[0], p[1], p[2]);
            s.grad_rho[ax] = (mac[ip][0] - mac[im][0]) * 0.5;
            s.grad_theta[ax] = (mac[ip][4] - mac[im][4]) * 0.5;
            for b in 0..3 {
                s.grad_u[ax][b] = (mac[ip][1 + b] - mac[im][1 + b]) * 0.5;
            }
        }
        let src = defect_source(&lv, &s);
        let want = n_fd(&lv, &s, &src);
        let (_, _, got) = read(&sim.populations()[i], &ForceStep::NONE, [0.0; 3], s.theta);
        let (tw, tg) = (want[0] + want[1] + want[2], got[0] + got[1] + got[2]);
        dd[0] += (tg - tw).powi(2);
        nn[0] += tg * tg;
        for a in 0..3 {
            let (dw, dg) = (want[a] - tw / 3.0, got[a] - tg / 3.0);
            dd[1] += (dg - dw).powi(2);
            nn[1] += dg * dg;
        }
        for k in 3..6 {
            dd[2] += (got[k] - want[k]).powi(2);
            nn[2] += got[k] * got[k];
        }
    }
    [0, 1, 2].map(|k| (dd[k] / nn[k]).sqrt())
}

#[test]
fn stored_stress_of_a_developed_flow_approaches_n_fd_with_resolution() {
    // N^FD is the steady state; a moving or oscillating flow adds the delay of the stress,
    // first order in the wavenumber (as in the isothermal model, reconstruct.md). The gap
    // must shrink at least as the cell size.
    let coarse = stress_gap(16, 100);
    let fine = stress_gap(32, 200);
    println!("shear and sound waves on a mean flow, theta 0.55: relative rms |N - N^FD|");
    println!("    cells   trace   deviatoric diagonal   off-diagonal");
    println!("    16      {:.3}   {:.3}                 {:.3}", coarse[0], coarse[1], coarse[2]);
    println!("    32      {:.3}   {:.3}                 {:.3}", fine[0], fine[1], fine[2]);
    println!("    accepted: every gap at 32 cells at most half of that at 16");
    for k in 0..3 {
        assert!(fine[k] <= 0.5 * coarse[k], "{coarse:?} -> {fine:?}");
    }
}
