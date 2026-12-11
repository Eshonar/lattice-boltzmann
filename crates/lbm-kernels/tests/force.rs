//! F-T0 (`docs/spec/force.md` section 6): the force function and the maps of the two half
//! steps (`lbm/force.h`) give the same bits on the CPU, on the GPU and in the Rust copy
//! (`lbm_kernels::force`), the uniform case is the kick of before bit for bit, and the
//! inverse maps undo the forward ones.

use lbm_kernels::force::{Force, ForceStep, LBM_FORCE_FIELD, LBM_FORCE_SPIN, LBM_FORCE_SPIN_PREV};
use lbm_kernels::{check, ffi};

/// SplitMix64: small deterministic generator, so the test needs no dependency.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.next() >> 11) as f64 / (1u64 << 53) as f64)
    }
}

const N: usize = 4096;

struct Cells {
    origin: Vec<i32>,
    cell: Vec<u32>,
    w: Vec<f64>,
    wi: Vec<i64>,
}

fn cells(seed: u64, vbits: u32) -> Cells {
    let mut r = SplitMix64(seed);
    let mut c = Cells { origin: vec![], cell: vec![], w: vec![], wi: vec![] };
    for _ in 0..N {
        for _ in 0..3 {
            c.origin.push((r.next() % 401) as i32 - 200);
        }
        c.cell.push((r.next() % 64) as u32);
        for _ in 0..3 {
            let w = r.range(-0.3, 0.3);
            c.w.push(w);
            c.wi.push(lbm_kernels::force::fx_from_f64(w, vbits));
        }
    }
    c
}

struct Maps {
    out: Vec<f64>,
    out_i: Vec<i64>,
}

fn run(s: &ForceStep, c: &Cells, vbits: i32, mbits: i32, device: Option<i32>) -> Maps {
    let mut m = Maps { out: vec![0.0; N * 18], out_i: vec![0; N * 12] };
    // SAFETY: every array holds N cells of the sizes lbm_force.h names.
    let code = unsafe {
        match device {
            None => ffi::lbm_force_maps_cpu(
                s,
                N as u32,
                c.origin.as_ptr(),
                c.cell.as_ptr(),
                c.w.as_ptr(),
                c.wi.as_ptr(),
                vbits,
                mbits,
                m.out.as_mut_ptr(),
                m.out_i.as_mut_ptr(),
            ),
            Some(d) => ffi::lbm_force_maps_gpu(
                d,
                s,
                N as u32,
                c.origin.as_ptr(),
                c.cell.as_ptr(),
                c.w.as_ptr(),
                c.wi.as_ptr(),
                vbits,
                mbits,
                m.out.as_mut_ptr(),
                m.out_i.as_mut_ptr(),
            ),
        }
    };
    check(code).unwrap();
    m
}

/// The Rust copy of `maps_cell`.
fn rust_maps(s: &ForceStep, c: &Cells, vbits: u32, mbits: u32) -> Maps {
    let mut m = Maps { out: Vec::with_capacity(N * 18), out_i: Vec::with_capacity(N * 12) };
    let fx = |v: [f64; 3]| v.map(|a| lbm_kernels::force::fx_from_f64(a, vbits));
    for k in 0..N {
        let o = [c.origin[3 * k], c.origin[3 * k + 1], c.origin[3 * k + 2]];
        let w = [c.w[3 * k], c.w[3 * k + 1], c.w[3 * k + 2]];
        let wi = [c.wi[3 * k], c.wi[3 * k + 1], c.wi[3 * k + 2]];
        let (cp, cn) = s.fields(s.centre(o, c.cell[k]));
        let u = s.kick(cp, cn, w);
        let v = s.pend(cp, w);
        for x in [u, v, s.unpend(cp, v), s.unkick(cp, cn, u), cn, cp] {
            m.out.extend_from_slice(&x);
        }
        let (cpi, cni) = (fx(cp), fx(cn));
        let ui = s.kick_fix(mbits, cpi, cni, wi);
        let pi = s.pend_fix(mbits, cpi, wi);
        for x in [ui, pi, s.unpend_fix(mbits, cpi, pi), s.unkick_fix(mbits, cpi, cni, ui)] {
            m.out_i.extend_from_slice(&x);
        }
    }
    m
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The steps the test runs: (name, step).
fn steps() -> Vec<(&'static str, ForceStep)> {
    let ramp = ForceStep::uniform([1.25e-4, -3.0e-5, 0.0], [1.0e-4, -2.5e-5, 0.0]);
    let first = ForceStep::uniform([2.0e-4, 0.0, -1.0e-5], [0.0; 3]);
    // a rotating frame at level 2: spin up (omega_dot), an axis off the origin
    let x0 = [37.25, -12.5, 3.0];
    let prev = Force::frame([1e-5, 0.0, 0.0], [2e-4, -1e-4, 8e-4], [1e-6, 0.0, 2e-6], x0);
    let now = Force::frame([1e-5, 0.0, 0.0], [2.01e-4, -1e-4, 8.02e-4], [1e-6, 0.0, 2e-6], x0);
    let frame2 = ForceStep::new(&now.at_level(2), &prev.at_level(2), 2).unwrap();
    // the first step of a frame: no spin in the previous step
    let spin_up = ForceStep::new(&now, &Force::NONE, 0).unwrap();
    // a position-dependent force without spin (a field only)
    let field_only = Force { m: [[0.0; 3]; 3], ..now };
    let field1 = ForceStep::new(&field_only.at_level(1), &field_only.at_level(1), 1).unwrap();
    vec![
        ("ramp", ramp),
        ("first", first),
        ("frame2", frame2),
        ("spin_up", spin_up),
        ("field1", field1),
    ]
}

#[test]
fn kinds_are_what_the_forces_need() {
    let s = steps();
    assert_eq!(s[0].1.kind, 0);
    assert_eq!(s[1].1.kind, 0);
    assert_eq!(s[2].1.kind, LBM_FORCE_FIELD | LBM_FORCE_SPIN | LBM_FORCE_SPIN_PREV);
    assert_eq!(s[3].1.kind, LBM_FORCE_FIELD | LBM_FORCE_SPIN);
    assert_eq!(s[4].1.kind, LBM_FORCE_FIELD);
    assert_eq!(s[2].1.cell, 0.25);
    assert_eq!(s[2].1.level(), Some(2));
    // the level scaling is exact
    let f = Force::frame([3e-4, 1e-5, 0.0], [1e-3, 0.0, 0.0], [0.0; 3], [1.0, 2.0, 3.0]);
    let f3 = f.at_level(3);
    assert_eq!(f3.a0[0], f.a0[0] / 8.0);
    assert_eq!(f3.m[1][2], f.m[1][2] / 8.0);
    assert_eq!(f3.x0, f.x0);
}

#[test]
fn cpu_gpu_rust_agree_bit_for_bit() {
    let gpu_there = lbm_kernels::gpu_for_test();
    // (vbits, mbits): the isothermal velocity format with matrices in its bits, the
    // compressible one with 60
    for (vbits, mbits) in [(40u32, 40u32), (60, 60), (48, 60)] {
        for (seed, (name, s)) in steps().into_iter().enumerate() {
            let c = cells(0xF0F0 + seed as u64, vbits);
            let cpu = run(&s, &c, vbits as i32, mbits as i32, None);
            let rs = rust_maps(&s, &c, vbits, mbits);
            assert_eq!(bits(&cpu.out), bits(&rs.out), "{name} {vbits}/{mbits}: fp64 CPU vs Rust");
            assert_eq!(cpu.out_i, rs.out_i, "{name} {vbits}/{mbits}: int CPU vs Rust");
            if gpu_there {
                let gpu = run(&s, &c, vbits as i32, mbits as i32, Some(0));
                assert_eq!(bits(&cpu.out), bits(&gpu.out), "{name} {vbits}/{mbits}: fp64 CPU vs GPU");
                assert_eq!(cpu.out_i, gpu.out_i, "{name} {vbits}/{mbits}: int CPU vs GPU");
            }
        }
    }
}

#[test]
fn uniform_is_the_kick_of_before() {
    let vbits = 44u32;
    for (name, s) in steps().into_iter().take(2) {
        let c = cells(7, vbits);
        let m = run(&s, &c, vbits as i32, vbits as i32, None);
        let a_prev = s.prev.a0.map(|a| lbm_kernels::force::fx_from_f64(a, vbits));
        let a_now = s.now.a0.map(|a| lbm_kernels::force::fx_from_f64(a, vbits));
        for k in 0..N {
            for a in 0..3 {
                let w = c.w[3 * k + a];
                // fp64: u = w + (a_prev + a) / 2, V = w + a_prev / 2
                let u = m.out[18 * k + a];
                assert_eq!(u.to_bits(), (w + (s.prev.a0[a] + s.now.a0[a]) * 0.5).to_bits(), "{name}");
                let v = m.out[18 * k + 3 + a];
                assert_eq!(v.to_bits(), (w + s.prev.a0[a] * 0.5).to_bits(), "{name}");
                // int: U = W + half2(A_prev, A) = W + K of lbm_int_consts
                let wi = c.wi[3 * k + a];
                let k_int = lbm_kernels::force::half2(a_prev[a], a_now[a]);
                assert_eq!(m.out_i[12 * k + a], wi + k_int, "{name}");
                // without a previous force: half(A), the kick of before F
                if s.prev.a0[a] == 0.0 {
                    assert_eq!(k_int, lbm_kernels::force::half(a_now[a]), "{name}");
                }
                // the int inverse maps are exact without a matrix
                assert_eq!(m.out_i[12 * k + 6 + a], wi, "{name}: unpend(pend)");
                assert_eq!(m.out_i[12 * k + 9 + a], wi, "{name}: unkick(kick)");
            }
        }
    }
}

#[test]
fn inverse_maps_undo_the_forward_ones() {
    for (vbits, mbits) in [(40u32, 40u32), (60, 60)] {
        for (name, s) in steps() {
            let c = cells(11, vbits);
            let m = run(&s, &c, vbits as i32, mbits as i32, None);
            let spin = s.kind & (LBM_FORCE_SPIN | LBM_FORCE_SPIN_PREV) != 0;
            for k in 0..N {
                for a in 0..3 {
                    let w = c.w[3 * k + a];
                    for (j, what) in [(6, "unpend(pend)"), (9, "unkick(kick)")] {
                        let back = m.out[18 * k + j + a];
                        assert!((back - w).abs() <= 4e-16, "{name}: fp64 {what} {back} vs {w}");
                    }
                    // the matrices rounded to mbits: a few units of the velocity format. Their
                    // entries come from fp64 (the descriptor's), so where the format is finer
                    // than fp64 the maps undo themselves no better than the fp64 maps (4e-16):
                    // at 60 bits P Q - I is ~2^-53, ~2^7 |w| units
                    let wi = c.wi[3 * k + a];
                    let tol = if spin { 8 + (4e-16 * 2f64.powi(vbits as i32)).ceil() as i64 } else { 0 };
                    for (j, what) in [(6, "unpend(pend)"), (9, "unkick(kick)")] {
                        let back = m.out_i[12 * k + j + a];
                        assert!(
                            (back - wi).abs() <= tol,
                            "{name} {vbits}/{mbits}: int {what} off by {}",
                            back - wi
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn coriolis_keeps_the_kinetic_energy() {
    // with the same spin in both halves P Q is the Cayley rotation: |u| = |w| when only the
    // velocity part acts
    let f = Force {
        g: [[0.0; 3]; 3],
        ..Force::frame([0.0; 3], [3e-4, -2e-4, 1e-3], [0.0; 3], [0.0; 3])
    };
    let s = ForceStep::new(&f, &f, 0).unwrap();
    let c = cells(3, 40);
    let m = run(&s, &c, 40, 40, None);
    for k in 0..N {
        let w = &c.w[3 * k..3 * k + 3];
        let u = &m.out[18 * k..18 * k + 3];
        let n = |v: &[f64]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        assert!((n(u) - n(w)).abs() <= 4e-16, "{} vs {}", n(u), n(w));
    }
}
