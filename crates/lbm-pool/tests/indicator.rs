//! The refinement indicator (`docs/spec/amr_pool.md` section 12): the acoustic demand finds
//! the wave number and the amplitude of plane waves independently of the phase, the shock
//! band follows the sensor, and the CPU with several splits and the GPU give the same bits.

use lbm_kernels::comp::{CompParams, flag};
use lbm_pool::Split;
use lbm_pool::indicator::{IndicatorParams, LevelFields, PatchIndicator, cpu_indicator, gpu_indicator};

const CELLS: usize = 64;

fn gpu_present() -> bool {
    lbm_kernels::gpu_count().unwrap_or(0) >= 1
}

/// A periodic box of n[0] x n[1] x n[2] patches of one level.
struct Level {
    n: [usize; 3],
    m: Vec<f64>,
    flags: Vec<u8>,
    nbr: Vec<i64>,
    n_macro: usize,
}

impl Level {
    fn periodic(n: [usize; 3], n_macro: usize) -> Level {
        let np = n[0] * n[1] * n[2];
        let mut nbr = vec![0i64; np * 27];
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let p = i + n[0] * (j + n[1] * k);
                    for s in 0..27 {
                        let d = [s % 3, (s / 3) % 3, s / 9];
                        let q = [
                            (i + n[0] + d[0] - 1) % n[0],
                            (j + n[1] + d[1] - 1) % n[1],
                            (k + n[2] + d[2] - 1) % n[2],
                        ];
                        nbr[p * 27 + s] = (q[0] + n[0] * (q[1] + n[1] * q[2])) as i64;
                    }
                }
            }
        }
        Level {
            n,
            m: vec![0.0; np * n_macro * CELLS],
            flags: vec![0; np * CELLS],
            nbr,
            n_macro,
        }
    }

    fn patches(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }

    /// Sets M of every cell from its global cell coordinates: `f` gives the M entries.
    fn fill(&mut self, f: impl Fn([f64; 3]) -> Vec<f64>) {
        let nm = self.n_macro;
        for p in 0..self.patches() {
            let pi = [p % self.n[0], (p / self.n[0]) % self.n[1], p / (self.n[0] * self.n[1])];
            for c in 0..CELLS {
                let x = [(4 * pi[0] + c % 4) as f64, (4 * pi[1] + (c / 4) % 4) as f64, (4 * pi[2] + c / 16) as f64];
                let v = f(x);
                for k in 0..nm {
                    self.m[(p * nm + k) * CELLS + c] = v[k];
                }
            }
        }
    }

    fn fields(&self) -> LevelFields<'_> {
        LevelFields {
            m: &self.m,
            flags: &self.flags,
            nbr: &self.nbr,
            n_macro: self.n_macro,
        }
    }
}

fn params(amp_min: f64) -> IndicatorParams {
    IndicatorParams {
        amp_min,
        cells_per_wave: 16.0,
        ..IndicatorParams::default()
    }
}

/// A plane wave of drho amplitude `a` along the lattice vector `dir` with `per` cells per
/// wavelength along each axis it moves on. Returns the patches' values and the expected
/// k^2 of the discrete operators, sum over axes of 2 - 2 cos k_a.
fn plane_wave(n: [usize; 3], dir: [f64; 3], per: f64, a: f64, phase: f64, amp_min: f64) -> (Vec<PatchIndicator>, f64) {
    let mut lv = Level::periodic(n, 4);
    let k: Vec<f64> = dir.iter().map(|d| d * 2.0 * std::f64::consts::PI / per).collect();
    lv.fill(|x| {
        let ph = k[0] * x[0] + k[1] * x[1] + k[2] * x[2] + phase;
        vec![a * ph.sin(), 0.0, 0.0, 0.0]
    });
    let out = cpu_indicator(&lv.fields(), &params(amp_min), None, lv.patches() as u64, Split::serial()).unwrap();
    let lam: f64 = k.iter().map(|ka| 2.0 - 2.0 * ka.cos()).sum();
    (out, lam)
}

/// k^2 / kappa*^2 = I3 / (kappa*^2 I2) of every demanding cell is the discrete k^2 of the
/// wave whatever the phase, and j is ceil(log2(k / kappa*)).
#[test]
fn plane_waves_give_their_wave_number() {
    let kappa2 = params(0.0).kappa2();
    // (patches along x, y, direction, cells per wavelength, expected j)
    let cases: [([usize; 3], [f64; 3], f64, i32); 5] = [
        ([12, 1, 1], [1.0, 0.0, 0.0], 12.0, 1),
        ([6, 1, 1], [1.0, 0.0, 0.0], 24.0, 0),
        ([10, 1, 1], [1.0, 0.0, 0.0], 40.0, -1),
        ([2, 1, 1], [1.0, 0.0, 0.0], 4.0, 2),
        ([6, 6, 1], [1.0, 1.0, 0.0], 12.0, 1),
    ];
    for (n, dir, per, j) in cases {
        for phase in [0.0, 0.3, 1.1] {
            let a = 3e-4; // pressure amplitude 1e-4
            let (out, lam) = plane_wave(n, dir, per, a, phase, 1e-5);
            let want = lam / kappa2;
            for (p, o) in out.iter().enumerate() {
                assert_eq!(o.j, j, "{per} cells per wave {dir:?}, phase {phase}: patch {p} j");
                assert_eq!(o.shock, 0);
                if j >= 0 {
                    let rel = (o.d2 - want).abs() / want;
                    assert!(rel < 1e-6, "{per} cells per wave {dir:?}: d2 {} for {want}", o.d2);
                } else {
                    assert_eq!(o.d2, 0.0);
                }
            }
        }
    }
}

/// A^2 = I2^3 / I3^2 lies between A^2 sin^2 k / (2 - 2 cos k) and A^2 (exact operators give
/// A^2 at every phase), and the threshold cuts at the amplitude.
#[test]
fn plane_waves_give_their_amplitude() {
    let per = 12.0;
    let k = 2.0 * std::f64::consts::PI / per;
    let lam = 2.0 - 2.0 * k.cos();
    let a = 3e-4;
    let amp = a / 3.0; // p = rho / 3
    let lo = amp * amp * k.sin() * k.sin() / lam;
    let hi = amp * amp;
    let (out, _) = plane_wave([12, 1, 1], [1.0, 0.0, 0.0], per, a, 0.2, 0.0001 * amp);
    for o in &out {
        assert!(o.amp2 >= lo * (1.0 - 1e-6) && o.amp2 <= hi * (1.0 + 1e-6), "amp2 {} not in [{lo}, {hi}]", o.amp2);
        // below the amplitude: 12 cells per wave asks for one level (16 / 12 < 2)
        assert_eq!(o.j, 1, "demand below the amplitude");
    }
    // Every patch holds cells at several phases: its maximum is close to A^2.
    let top = out.iter().map(|o| o.amp2).fold(0.0, f64::max);
    assert!(top > 0.99 * hi, "largest amp2 {top} for {hi}");
    // Above the amplitude: no demand, but still a candidate for the log.
    let (out, _) = plane_wave([12, 1, 1], [1.0, 0.0, 0.0], per, a, 0.2, 1.01 * amp);
    assert!(out.iter().all(|o| o.j == -1 && o.d2 == 0.0 && o.amp2 > 0.0));
    // Off: nothing at all.
    let (out, _) = plane_wave([12, 1, 1], [1.0, 0.0, 0.0], per, a, 0.2, 0.0);
    assert!(out.iter().all(|o| o.j == -1 && o.d2 == 0.0 && o.amp2 == 0.0));
}

/// eta of the wave: max(sqrt(3) |grad u|, |grad rho| / rho), central differences.
#[test]
fn eta_of_a_shear_and_a_density_wave() {
    let mut lv = Level::periodic([8, 1, 1], 4);
    let k = 2.0 * std::f64::consts::PI / 32.0;
    lv.fill(|x| vec![0.0, 0.0, 0.01 * (k * x[0]).sin(), 0.0]);
    let out = cpu_indicator(&lv.fields(), &params(0.0), None, 8, Split::serial()).unwrap();
    let want = 3f64.sqrt() * 0.01 * k.sin(); // largest central difference of u_y
    let top = out.iter().map(|o| o.eta).fold(0.0, f64::max);
    assert!((top - want).abs() < 1e-3 * want, "eta {top} for {want}");
}

/// The weights of the density and the temperature (14.58): eta is the largest of the velocity's
/// part and the weighted parts of the other two, weight 1 gives the bits of the plain maximum
/// and weight 0 leaves the variable out.
#[test]
fn each_variable_has_its_own_weight() {
    let k = 2.0 * std::f64::consts::PI / 32.0;
    let (u, r, t) = (0.001, 0.004, 0.002);
    let eta = |amp: [f64; 3], weights: [f64; 2]| {
        let mut lv = Level::periodic([8, 1, 1], 6);
        // one wave in every variable, so all gradients are largest in the same cells
        lv.fill(|x| {
            let w = (k * x[0]).sin();
            vec![amp[1] * w, 0.0, amp[0] * w, 0.0, 1.0 + amp[2] * w, 1.0]
        });
        let prm = IndicatorParams {
            rho_weight: weights[0],
            theta_weight: weights[1],
            ..params(0.0)
        };
        let out = cpu_indicator(&lv.fields(), &prm, None, 8, Split::serial()).unwrap();
        out.iter().map(|o| o.eta).collect::<Vec<_>>()
    };
    let top = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    let only_u = eta([u, 0.0, 0.0], [1.0, 1.0]);
    let only_r = eta([0.0, r, 0.0], [1.0, 1.0]);
    let only_t = eta([0.0, 0.0, t], [1.0, 1.0]);
    // density above velocity (1.7e-3) and temperature here
    let all = eta([u, r, t], [1.0, 1.0]);
    for p in 0..8 {
        let want = only_u[p].max(only_r[p]).max(only_t[p]);
        assert_eq!(all[p].to_bits(), want.to_bits(), "patch {p}: weight 1 is the plain maximum");
    }
    assert_eq!(eta([u, r, t], [0.0, 1.0]), only_t, "density left out: the temperature leads");
    assert_eq!(eta([u, r, t], [0.0, 0.0]), only_u, "only the velocity is left");
    let twice = eta([0.0, r, 0.0], [2.0, 1.0]);
    assert!((top(&twice) / top(&only_r) - 2.0).abs() < 1e-12);
    let five = eta([u, r, t], [1.0, 5.0]);
    assert!((top(&five) / top(&only_t) - 5.0).abs() < 1e-12);
}

/// A compression ramp with the sensor on: the shock band is the patches where psi > 0, and
/// those cells ask nothing of the acoustic demand.
#[test]
fn the_shock_band_follows_the_sensor() {
    let mut lv = Level::periodic([16, 1, 1], 6);
    let mid = 32.0;
    lv.fill(|x| {
        let u = -0.1 * ((x[0] - mid) / 2.0).tanh();
        vec![0.0, u, 0.0, 0.0, 1.0, 1.0]
    });
    let mut prm = params(1e-6);
    prm.comp = CompParams {
        gamma: 1.4,
        sensor_s0: 0.02,
        sensor_s1: 0.06,
        flags: flag::SENSOR | flag::DUCROS,
        ..CompParams::default()
    };
    let out = cpu_indicator(&lv.fields(), &prm, None, 16, Split::serial()).unwrap();
    let band: Vec<usize> = (0..16).filter(|&p| out[p].shock == 1).collect();
    assert!(!band.is_empty(), "no shock band");
    // The ramp sits at x = 32 (patch 8); with periodicity the expansion at x = 0 is no shock.
    assert!(band.iter().all(|&p| (6..=9).contains(&p)), "band {band:?}");
}

/// Random fields with walls and missing patches, the compressible layout with the sensor
/// on, a list of patches: the CPU with several splits and the GPU give the same bits.
#[test]
fn cpu_splits_and_gpu_agree() {
    let gpu = gpu_present();
    let mut s = 0x1234_5678_9abc_def0u64;
    let mut rnd = move || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    for n_macro in [4usize, 6] {
        let mut lv = Level::periodic([6, 5, 4], n_macro);
        let np = lv.patches();
        let k = [0.31, 0.17, 0.53];
        let mut noise = Vec::new();
        for _ in 0..np * CELLS {
            noise.push(rnd());
        }
        let mut i = 0;
        lv.fill(|x| {
            let ph = k[0] * x[0] + k[1] * x[1] + k[2] * x[2];
            let mut v = vec![2e-3 * ph.sin(), 0.05 * ph.cos(), 0.01 * (2.0 * ph).sin(), 0.0];
            if n_macro == 6 {
                v.push(1.0 + 0.01 * ph.cos());
                v.push(1.0);
            }
            v
        });
        for v in lv.m.iter_mut() {
            *v += 1e-5 * (noise[i % noise.len()] - 0.5);
            i += 1;
        }
        // Walls in some cells, a few missing neighbours.
        for c in 0..lv.flags.len() {
            if rnd() < 0.03 {
                lv.flags[c] = 1;
            }
        }
        for e in lv.nbr.iter_mut() {
            if rnd() < 0.01 {
                *e = -1;
            }
        }
        for p in 0..np {
            lv.nbr[p * 27 + 13] = p as i64;
        }
        let mut prm = params(1e-7);
        if n_macro == 6 {
            prm.comp = CompParams {
                gamma: 1.4,
                sensor_s0: 0.02,
                sensor_s1: 0.06,
                flags: flag::SENSOR | flag::DUCROS,
                ..CompParams::default()
            };
            (prm.rho_weight, prm.theta_weight) = (30.0, 7.0);
        }
        let list: Vec<u64> = (0..np as u64).filter(|p| p % 3 != 1).rev().collect();
        let f = lv.fields();
        let base = cpu_indicator(&f, &prm, Some(&list), 0, Split::serial()).unwrap();
        assert!(base.iter().any(|o| o.j >= 0), "n_macro {n_macro}: no acoustic demand");
        let bits = |v: &[PatchIndicator]| -> Vec<(u64, u64, u64, i32, i32)> {
            v.iter().map(|o| (o.eta.to_bits(), o.d2.to_bits(), o.amp2.to_bits(), o.j, o.shock)).collect()
        };
        for split in [Split { threads: 5, grain: 1 }, Split { threads: 64, grain: 1 }] {
            let o = cpu_indicator(&f, &prm, Some(&list), 0, split).unwrap();
            assert_eq!(bits(&o), bits(&base), "n_macro {n_macro}: {split:?}");
        }
        if gpu {
            let o = gpu_indicator(0, &f, &prm, Some(&list), 0).unwrap();
            assert_eq!(bits(&o), bits(&base), "n_macro {n_macro}: gpu");
            let all = cpu_indicator(&f, &prm, None, np as u64, Split::serial()).unwrap();
            let o = gpu_indicator(0, &f, &prm, None, np as u64).unwrap();
            assert_eq!(bits(&o), bits(&all), "n_macro {n_macro}: gpu, every patch");
        }
    }
    // Built with CUDA, a machine without a device fails the test here.
    lbm_kernels::gpu_for_test();
}
