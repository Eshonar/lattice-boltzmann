//! Refluxing (docs/spec/coupling.md section 7) and the coupled levels on the GPU.

use std::f64::consts::PI;

use lbm_amr::{CellState, Device, MultiLevel, Reflux};
use lbm_core::{FLAG_FLUID, PATCH_CELLS};
use lbm_kernels::{Params, Storage, gpu_count, gpu_fmad_enabled};
use lbm_mesh::{Domain, PatchKey, Topology};

const THREADS: usize = 8;
const CS: f64 = 0.577_350_269_189_625_8; // 1 / sqrt(3)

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

fn grid(topo: &Topology, storage: Storage, p0: &Params) -> MultiLevel {
    MultiLevel::new(
        topo,
        storage,
        p0,
        vec![[0.0; 3]],
        |_, _| FLAG_FLUID,
        THREADS,
    )
    .unwrap()
}

/// A Gaussian pulse of width `sigma` at `centre`, carried by the flow `u`.
fn pulse(centre: [f64; 3], sigma: f64, u: [f64; 3]) -> impl Fn([f64; 3]) -> CellState {
    move |x| {
        let r2: f64 = (0..3).map(|a| (x[a] - centre[a]).powi(2)).sum();
        CellState::uniform(1e-4 * (-r2 / (2.0 * sigma * sigma)).exp(), u)
    }
}

/// An off-centre box of level 1 and an off-centre box of level 2 inside it, so that the
/// interfaces have faces, edges and corners of both kinds and nothing is symmetric.
fn three_levels() -> Topology {
    nested(
        [8, 8, 8],
        &[([1, 2, 2], [5, 6, 7]), ([4, 6, 6], [8, 10, 10])],
    )
}

fn gpu_ok() -> bool {
    if gpu_count().map(|n| n < 1).unwrap_or(true) {
        println!("no CUDA device: GPU part skipped");
        return false;
    }
    if gpu_fmad_enabled() {
        println!("GPU built with FMA contraction: bit comparison skipped");
        return false;
    }
    true
}

/// Every slot of `F_src` of every patch of every level, as bits.
fn all_bits(ml: &MultiLevel) -> Vec<u64> {
    let mut out = Vec::new();
    for level in &ml.levels {
        out.extend_from_slice(level.host.f_src_bits());
    }
    out
}

#[test]
fn mass_and_momentum_are_conserved_on_three_levels() {
    let topo = three_levels();
    let p0 = Params::new(0.002, 0.6);
    let u = [0.03, -0.02, 0.01];
    // The momentum is mostly that of the uniform flow (about 1e3), so its change is compared
    // with the total: the sums are compensated, and what is left is the rounding of the steps.
    for (reflux, tol_m, tol_j) in [
        (Reflux::MassMomentum, 1e-12, 1e-14),
        (Reflux::Mass, 1e-12, f64::INFINITY),
    ] {
        let mut ml = grid(&topo, Storage::Fp64, &p0);
        assert!(ml.stencil_violations().is_empty());
        ml.set_reflux(reflux);
        ml.init(pulse([15.0, 21.0, 22.0], 3.0, u)).unwrap();
        let (m0, j0) = ml.mass_momentum();
        let jn = j0.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        let mut worst_m = 0.0f64;
        let mut worst_j = 0.0f64;
        for _ in 0..40 {
            ml.step().unwrap();
            let (m, j) = ml.mass_momentum();
            worst_m = worst_m.max((m - m0).abs() / m0.abs());
            for a in 0..3 {
                worst_j = worst_j.max((j[a] - j0[a]).abs() / jn);
            }
        }
        println!(
            "{reflux:?}, 3 levels, 40 steps: mass change {worst_m:.2e} of the pulse mass \
             {m0:.4e} (tolerance {tol_m:.0e}), momentum change {worst_j:.2e} of the momentum \
             {jn:.4e}, {:.2e} of the pulse mass (tolerance {tol_j:.0e})",
            worst_j * jn / m0.abs()
        );
        assert_eq!(ml.fallback_cells().unwrap(), 0);
        assert!(worst_m < tol_m, "mass change {worst_m:e}");
        assert!(worst_j < tol_j, "momentum change {worst_j:e}");
    }
}

#[test]
fn without_refluxing_the_mass_drifts() {
    // the measurement of docs/reports/multilevel.md section 6 that refluxing removes
    let topo = nested([8, 8, 8], &[([2, 2, 2], [6, 6, 6])]);
    let p0 = Params::new(0.002, 0.6);
    let mut ml = grid(&topo, Storage::Fp64, &p0);
    ml.set_reflux(Reflux::Off);
    ml.init(pulse([16.0; 3], 3.0, [0.0; 3])).unwrap();
    let m0 = ml.mass();
    let mut worst = 0.0f64;
    for _ in 0..32 {
        ml.step().unwrap();
        worst = worst.max(((ml.mass() - m0) / m0).abs());
    }
    println!("refluxing off, 2 levels, 32 steps: mass change up to {worst:.2e} of the pulse");
    assert!(
        worst > 1e-4,
        "mass change {worst:e}: the check no longer sees the drift"
    );
}

#[test]
fn the_balance_of_a_uniform_state_is_zero_cell_by_cell() {
    // In a uniform flow the coarse and fine exchanges of every interface cell are equal, so
    // the correction is rounding only (a cell-level mismatch of the charging rule would
    // show here as a correction of the size of the populations).
    let topo = three_levels();
    let p0 = Params::new(0.002, 0.6);
    let mut ml = grid(&topo, Storage::Fp64, &p0);
    let u = [0.05, -0.03, 0.02];
    ml.init(|_| CellState::uniform(0.0, u)).unwrap();
    ml.step().unwrap();
    let balance = ml.reflux_balance().unwrap();
    for (l, b) in balance.iter().enumerate() {
        println!(
            "levels {l}/{}: coarse {:?}, fine {:?}",
            l + 1,
            b.coarse,
            b.fine
        );
        for k in 0..4 {
            // the exchange itself is not zero: the flow carries mass across the interface
            assert!(
                (b.coarse[k] + b.fine[k]).abs() < 1e-14,
                "pair {l}, component {k}"
            );
        }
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
fn fixed_point_slots_conserve_mass_to_their_resolution() {
    let topo = nested([8, 8, 8], &[([2, 2, 2], [6, 6, 6])]);
    let p0 = Params::new(0.002, 0.6);
    let frac = 60u8;
    let mut ml = grid(&topo, Storage::Fx64 { frac }, &p0);
    ml.init(pulse([16.0; 3], 3.0, [0.02, 0.0, -0.01])).unwrap();
    let m0 = ml.mass();
    let mut worst = 0.0f64;
    for _ in 0..24 {
        ml.step().unwrap();
        worst = worst.max((ml.mass() - m0).abs());
    }
    // a slot holds 2^-frac; every store of the interface correction rounds once per slot
    let cells: usize = ml.levels.iter().map(|l| l.real.len() * PATCH_CELLS).sum();
    let tol = 24.0 * cells as f64 * 27.0 * 2f64.powi(-(frac as i32));
    println!("Fx64 frac {frac}, 24 steps: mass change {worst:.2e} (tolerance {tol:.2e})");
    assert!(worst < tol);
}

#[test]
fn the_gpu_runs_the_levels_bit_for_bit_like_the_cpu() {
    if !gpu_ok() {
        return;
    }
    let topo = three_levels();
    for (storage, reflux, params) in [
        (Storage::Fp64, Reflux::MassMomentum, Params::new(0.002, 0.6)),
        (Storage::Fp64, Reflux::Off, Params::new(0.002, 0.6)),
        (
            Storage::Fx64 { frac: 60 },
            Reflux::Mass,
            Params::without_gradient(0.004, 0.6),
        ),
    ] {
        let init = pulse([15.0, 21.0, 22.0], 3.0, [0.03, -0.02, 0.01]);
        let mut cpu = grid(&topo, storage, &params);
        cpu.set_reflux(reflux);
        cpu.init(&init).unwrap();
        let mut gpu = grid(&topo, storage, &params);
        gpu.set_reflux(reflux);
        gpu.to_gpu(0).unwrap();
        gpu.init(&init).unwrap();
        assert_eq!(gpu.device(), Device::Gpu(0));
        for _ in 0..6 {
            cpu.step().unwrap();
            gpu.step().unwrap();
        }
        gpu.download().unwrap();
        let (a, b) = (all_bits(&cpu), all_bits(&gpu));
        let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        let balance_cpu = cpu.reflux_balance().unwrap();
        let balance_gpu = gpu.reflux_balance().unwrap();
        println!(
            "{storage:?}, {reflux:?}: {differ} of {} slots differ; balance of the last step \
             {:?} (cpu) {:?} (gpu)",
            a.len(),
            balance_cpu.first().map(|b| b.coarse[0]),
            balance_gpu.first().map(|b| b.coarse[0]),
        );
        assert_eq!(differ, 0, "{storage:?}, {reflux:?}");
        assert_eq!(balance_cpu, balance_gpu);
        assert_eq!(cpu.fallback_cells().unwrap(), gpu.fallback_cells().unwrap());
    }
}

#[test]
fn poisoned_ghost_and_covered_cells_are_never_read_on_the_gpu() {
    if !gpu_ok() {
        return;
    }
    let topo = three_levels();
    let p0 = Params::new(0.002, 0.6);
    let mut runs = Vec::new();
    for poisoned in [false, true] {
        let mut ml = grid(&topo, Storage::Fp64, &p0);
        ml.to_gpu(0).unwrap();
        ml.init(pulse([15.0, 21.0, 22.0], 3.0, [0.01, -0.005, 0.002]))
            .unwrap();
        ml.set_poison(poisoned);
        for _ in 0..4 {
            ml.step().unwrap();
        }
        ml.download().unwrap();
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

// ------------------------------------------------------------------------- experiments

/// Mass of pulses of two widths on two levels over a long run, with and without refluxing,
/// on the GPU (on the CPU without one).
#[test]
#[ignore]
fn long_run_mass_with_and_without_refluxing() {
    let steps: u64 = std::env::var("LBM_REFLUX_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);
    let on_gpu = gpu_count().map(|n| n > 0).unwrap_or(false);
    let topo = nested([8, 8, 8], &[([2, 2, 2], [6, 6, 6])]);
    let p0 = Params::new(0.002, 0.6);
    for sigma in [3.0f64, 6.0] {
        for reflux in [Reflux::Off, Reflux::Mass, Reflux::MassMomentum] {
            for u in [[0.0; 3], [0.05, 0.03, 0.0]] {
                let mut ml = grid(&topo, Storage::Fp64, &p0);
                ml.set_reflux(reflux);
                if on_gpu {
                    ml.to_gpu(0).unwrap();
                }
                ml.init(pulse([16.0; 3], sigma, u)).unwrap();
                ml.download().unwrap();
                let (m0, j0) = ml.mass_momentum();
                let mut line = format!(
                    "sigma {sigma}, u {u:?}, {reflux:?}: pulse mass {m0:.6e}, change every \
                     {} steps",
                    steps / 8
                );
                let mut worst = 0.0f64;
                let mut worst_j = 0.0f64;
                let every = 64;
                for s in 1..=steps {
                    ml.step().unwrap();
                    if s % every == 0 {
                        ml.download().unwrap();
                        let (m, j) = ml.mass_momentum();
                        let d = (m - m0) / m0;
                        worst = worst.max(d.abs());
                        for a in 0..3 {
                            worst_j = worst_j.max((j[a] - j0[a]).abs() / m0);
                        }
                        if s % (steps / 8) == 0 {
                            line += &format!(" {d:+.2e}");
                        }
                    }
                }
                println!(
                    "{line}; largest mass change {worst:.2e}, momentum {worst_j:.2e} \
                     (sampled every {every} steps, {})",
                    if on_gpu { "GPU" } else { "CPU" }
                );
            }
        }
    }
}

/// Plane sound wave through a refined slab: reflection, amplitude and phase against the
/// unrefined grid, with each refluxing mode.
#[test]
#[ignore]
fn plane_wave_with_each_refluxing_mode() {
    let n0 = [16, 2, 2];
    let amp = 1.0e-4;
    for len in [32.0f64, 64.0, 128.0] {
        let n0 = [n0[0] * (len as u32) / 64, n0[1], n0[2]];
        let k = 2.0 * PI / len;
        let steps = (len / CS).round() as u64;
        let p0 = Params::new(0.002, 0.6);
        let init = |ml: &mut MultiLevel| {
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
            .unwrap()
        };
        let line = |ml: &MultiLevel| -> Vec<(f64, f64, f64)> {
            (0..len as usize)
                .map(|i| {
                    let (c, m) = ml.sample([i as f64 + 0.5, 3.5, 3.5]).unwrap();
                    (c[0], m[0] + m[1] / CS, m[0] - m[1] / CS)
                })
                .collect()
        };
        let fit = |pts: &[(f64, f64)]| {
            let (mut ss, mut cc, mut sc, mut vs, mut vc) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for &(x, v) in pts {
                let (s, c) = (k * x).sin_cos();
                ss += s * s;
                cc += c * c;
                sc += s * c;
                vs += v * s;
                vc += v * c;
            }
            let det = ss * cc - sc * sc;
            let a = (vs * cc - vc * sc) / det;
            let b = (vc * ss - vs * sc) / det;
            ((a * a + b * b).sqrt(), b.atan2(a))
        };
        let mut uni = grid(
            &Topology::uniform(Domain::new(n0, [true; 3]).unwrap()).unwrap(),
            Storage::Fp64,
            &p0,
        );
        init(&mut uni);
        for _ in 0..steps {
            uni.step().unwrap();
        }
        let ref_line = line(&uni);
        let right: Vec<(f64, f64)> = ref_line.iter().map(|t| (t.0, t.1)).collect();
        let (a_ref, ph_ref) = fit(&right);
        let lo = n0[0] * 3 / 8;
        let hi = n0[0] * 5 / 8;
        let topo = nested(n0, &[([lo, 0, 0], [hi, n0[1], n0[2]])]);
        for reflux in [Reflux::Off, Reflux::Mass, Reflux::MassMomentum] {
            let mut ml = grid(&topo, Storage::Fp64, &p0);
            ml.set_reflux(reflux);
            init(&mut ml);
            let m0 = ml.mass();
            for _ in 0..steps {
                ml.step().unwrap();
            }
            let l = line(&ml);
            let right: Vec<(f64, f64)> = l.iter().map(|t| (t.0, t.1)).collect();
            let (a, ph) = fit(&right);
            let refl = l.iter().map(|t| t.2.abs()).fold(0.0, f64::max) / (2.0 * amp);
            println!(
                "wavelength {len}, {reflux:?}: reflected {refl:.3e}, amplitude {:+.3e}, \
                 phase {:+.3e} rad against the unrefined grid, mass change {:.2e}",
                (a - a_ref) / a_ref,
                ph - ph_ref,
                ml.mass() - m0
            );
        }
    }
}

/// Wall time of the refluxing passes against the steps without them, CPU and GPU.
#[test]
#[ignore]
fn cost_of_refluxing() {
    let topo = nested([8, 8, 8], &[([2, 2, 2], [6, 6, 6])]);
    let p0 = Params::new(0.002, 0.6);
    let on_gpu = gpu_count().map(|n| n > 0).unwrap_or(false);
    for gpu in [false, true] {
        if gpu && !on_gpu {
            continue;
        }
        for reflux in [Reflux::Off, Reflux::MassMomentum] {
            let mut ml = grid(&topo, Storage::Fp64, &p0);
            ml.set_reflux(reflux);
            if gpu {
                ml.to_gpu(0).unwrap();
            }
            ml.init(pulse([16.0; 3], 3.0, [0.0; 3])).unwrap();
            for _ in 0..4 {
                ml.step().unwrap();
            }
            ml.download().unwrap();
            let n = if gpu { 200 } else { 40 };
            let t = std::time::Instant::now();
            for _ in 0..n {
                ml.step().unwrap();
            }
            ml.download().unwrap();
            let per = t.elapsed().as_secs_f64() / n as f64;
            println!(
                "{}, {reflux:?}: {:.3} ms per level-0 step ({} interface patches on level 0)",
                if gpu { "GPU" } else { "CPU" },
                per * 1e3,
                ml.levels[0].reflux_links.len()
            );
        }
    }
}

/// The oblique plane wave of `two_level.rs` through the faces, edges and corners of a refined
/// box, with each refluxing mode: largest and rms left-moving part over the level-0 plane,
/// where the largest sits, and the amplitude against the unrefined grid.
#[test]
#[ignore]
fn oblique_wave_with_each_refluxing_mode() {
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
    let steps = (len * nrm / CS).round() as u64;
    let survey = |ml: &MultiLevel, uni: &MultiLevel| {
        let (mut worst, mut at, mut sq, mut n, mut dmax) = (0.0f64, [0.0; 2], 0.0, 0.0, 0.0f64);
        for i in 0..64 {
            for j in 0..64 {
                let x = [i as f64 + 0.5, j as f64 + 0.5, 3.5];
                let (_, m) = ml.sample(x).unwrap();
                let (_, r) = uni.sample(x).unwrap();
                let left = (m[0] - (m[1] + m[2]) * nrm / CS).abs() / (2.0 * amp);
                sq += left * left;
                n += 1.0;
                if left > worst {
                    worst = left;
                    at = [x[0], x[1]];
                }
                dmax = dmax.max((m[0] - r[0]).abs() / amp);
            }
        }
        (worst, at, (sq / n).sqrt(), dmax)
    };
    let mut uni = grid(
        &Topology::uniform(Domain::new(n0, [true; 3]).unwrap()).unwrap(),
        Storage::Fp64,
        &p0,
    );
    init(&mut uni);
    for _ in 0..steps {
        uni.step().unwrap();
    }
    let (w, at, rms, _) = survey(&uni, &uni);
    println!("unrefined: left-moving largest {w:.3e} at {at:?}, rms {rms:.3e}");
    let topo = nested(n0, &[([6, 6, 0], [10, 10, 2])]);
    for reflux in [Reflux::Off, Reflux::Mass, Reflux::MassMomentum] {
        let mut ml = grid(&topo, Storage::Fp64, &p0);
        ml.set_reflux(reflux);
        init(&mut ml);
        let mut hist = String::new();
        for s in 1..=steps {
            ml.step().unwrap();
            if s % 13 == 0 {
                let (w, _, _, _) = survey(&ml, &ml);
                hist += &format!(" {w:.2e}");
            }
        }
        let (w, at, rms, dmax) = survey(&ml, &uni);
        println!(
            "{reflux:?}: left-moving largest {w:.3e} at {at:?}, rms {rms:.3e}, largest density \
             difference to the unrefined grid {dmax:.3e} of the amplitude; largest every 13 \
             steps:{hist}"
        );
    }
}

/// The corrections of single interface cells while the oblique wave of
/// `oblique_wave_with_each_refluxing_mode` crosses the refined box: rms and largest by kind
/// of cell (next to a face, at the end of a face, diagonal to an edge) and the largest cells.
#[test]
#[ignore]
fn oblique_wave_corrections_by_cell() {
    let n0 = [16, 16, 2];
    let len = 64.0;
    let amp = 1.0e-4;
    let kk = 2.0 * PI / len;
    let nrm = std::f64::consts::FRAC_1_SQRT_2;
    let p0 = Params::new(0.002, 0.6);
    let topo = nested(n0, &[([6, 6, 0], [10, 10, 2])]);
    let mut ml = grid(&topo, Storage::Fp64, &p0);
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
    .unwrap();
    // the box is [24, 40) in x and y, level-0 cells; z is periodic through it
    let kind = |x: [f64; 3]| {
        let out = |v: f64| !(24.0..40.0).contains(&v);
        let end = |v: f64| v < 25.0 || v > 39.0;
        match (out(x[0]), out(x[1])) {
            (true, true) => 2,
            (true, false) if end(x[1]) => 1,
            (false, true) if end(x[0]) => 1,
            _ => 0,
        }
    };
    let names = ["face", "end of a face", "diagonal to an edge"];
    let mut sums = [[0.0f64; 3]; 3]; // per kind: n, sum dm^2, sum |dj|^2
    let mut worst = [[0.0f64; 2]; 3];
    let mut top: Vec<(f64, [f64; 3], [f64; 4])> = Vec::new();
    for s in 1..=60u64 {
        ml.step().unwrap();
        if s < 20 {
            continue;
        }
        for (x, d) in ml.reflux_corrections(0).unwrap() {
            if d == [0.0; 4] {
                continue;
            }
            let k = kind(x);
            let j = (d[1] * d[1] + d[2] * d[2] + d[3] * d[3]).sqrt();
            sums[k][0] += 1.0;
            sums[k][1] += d[0] * d[0];
            sums[k][2] += j * j;
            worst[k][0] = worst[k][0].max(d[0].abs());
            worst[k][1] = worst[k][1].max(j);
            if s == 60 {
                top.push((j, x, d));
            }
        }
    }
    for k in 0..3 {
        let n = sums[k][0].max(1.0);
        println!(
            "{}: {} cell steps, dm rms {:.3e} largest {:.3e}, |dj| rms {:.3e} largest {:.3e} \
             (of the amplitude)",
            names[k],
            sums[k][0],
            (sums[k][1] / n).sqrt() / amp,
            worst[k][0] / amp,
            (sums[k][2] / n).sqrt() / amp,
            worst[k][1] / amp
        );
    }
    top.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (j, x, d) in top.iter().take(12) {
        println!(
            "step 60, {:?} ({}): dm {:+.3e}, dj [{:+.3e}, {:+.3e}, {:+.3e}], |dj| {:.3e}",
            x,
            names[kind(*x)],
            d[0] / amp,
            d[1] / amp,
            d[2] / amp,
            d[3] / amp,
            j / amp
        );
    }
}
