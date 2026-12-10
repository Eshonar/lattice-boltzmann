//! A uniform flow accelerated by a start-up ramp of the body force on two and three levels
//! (milestone M5, `docs/spec/force.md` F-T3): every level starts at the same state `V = U0`
//! with no previous force, and each level-0 step `n` adds `a_n` to the velocity of time t,
//! `V = pend(w)`, on every level, whose own force is `a_n / 2^l` (`force.md` 2.1, 4, 5.2). The
//! coupling moves `V` (`force.md` 3): without refluxing the real and covered cells of every
//! level hold `V(t)` to rounding and the momentum `sum rho V` grows by the mass times `a_n`;
//! with refluxing the mass stays, a slab of faces only keeps a correction of the second order
//! in the force and the edges and corners of a box one of the first (F-T3, `coupling.md`
//! 7.2); the GPU gives the bits of the CPU.

use lbm_amr::{CellState, MultiLevel, Reflux};
use lbm_core::{FLAG_FLUID, PATCH_CELLS};
use lbm_kernels::{Params, Storage};
use lbm_mesh::{Domain, PatchKey, Topology};

const THREADS: usize = 4;
const DRHO: f64 = 0.01;
const U0: [f64; 3] = [0.05, -0.03, 0.02];

/// Level-0 patches 6 x 6 x 6, periodic, level 1 in the level-0 box 2..4 and level 2 in the
/// level-1 box 5..7 of each axis.
fn nested() -> Topology {
    let domain = Domain::new([6, 6, 6], [true; 3]).unwrap();
    let inside = |c: [u32; 3], lo: u32, hi: u32| c.iter().all(|&v| v >= lo && v < hi);
    let child = |c: [u32; 3], o: u32| [2 * c[0] + (o & 1), 2 * c[1] + ((o >> 1) & 1), 2 * c[2] + (o >> 2)];
    let mut leaves = Vec::new();
    for z in 0..6 {
        for y in 0..6 {
            for x in 0..6 {
                let c0 = [x, y, z];
                if !inside(c0, 2, 4) {
                    leaves.push(PatchKey::new(0, x, y, z));
                    continue;
                }
                for o in 0..8 {
                    let c1 = child(c0, o);
                    if !inside(c1, 5, 7) {
                        leaves.push(PatchKey::new(1, c1[0], c1[1], c1[2]));
                        continue;
                    }
                    for o2 in 0..8 {
                        let c2 = child(c1, o2);
                        leaves.push(PatchKey::new(2, c2[0], c2[1], c2[2]));
                    }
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

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The force of level-0 step `n` of a ramp of `n_ramp` steps that changes the velocity by `du`.
fn ramp(du: [f64; 3], n: usize, n_ramp: usize) -> [f64; 3] {
    let (a, b) = (
        smooth(n as f64 / n_ramp as f64),
        smooth((n + 1) as f64 / n_ramp as f64),
    );
    du.map(|d| d * (b - a))
}

/// Every level takes the force `a / 2^l` of the coming level-0 step (`MultiLevel::set_force`).
fn set_force(ml: &mut MultiLevel, a: [f64; 3]) {
    ml.set_force(&lbm_core::force::Force::uniform(a)).unwrap();
}

/// Largest distance of drho and V = pend(w) from the uniform flow `V = v` per level, real and
/// covered cells apart.
fn distances(ml: &MultiLevel, v: [f64; 3]) -> Vec<[f64; 2]> {
    ml.levels
        .iter()
        .map(|level| {
            let of = |range: std::ops::Range<usize>| {
                let mut d = 0.0f64;
                for p in range {
                    for c in 0..PATCH_CELLS {
                        if level.host.flags()[p * PATCH_CELLS + c] != FLAG_FLUID {
                            continue;
                        }
                        let (drho, _, _) = level.state_now(p, c);
                        let vel = level.velocity_now(p, c);
                        d = d.max((drho - DRHO).abs());
                        for a in 0..3 {
                            d = d.max((vel[a] - v[a]).abs());
                        }
                    }
                }
                d
            };
            [of(level.real.clone()), of(level.covered.clone())]
        })
        .collect()
}

/// A compensated sum (Neumaier): a sum of many cells to the rounding of the total.
#[derive(Clone, Copy, Default)]
struct Sum {
    sum: f64,
    err: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        self.err += if self.sum.abs() >= x.abs() { (self.sum - t) + x } else { (x - t) + self.sum };
        self.sum = t;
    }

    fn value(self) -> f64 {
        self.sum + self.err
    }
}

/// Mass deviation and momentum `sum rho V vol` (level-0 cells) of the real fluid cells, each a
/// compensated sum.
fn mass_momentum_v(ml: &MultiLevel) -> (f64, [f64; 3]) {
    let (mut mass, mut mom) = (Sum::default(), [Sum::default(); 3]);
    for level in &ml.levels {
        let vol = level.dx().powi(3);
        for p in level.real.clone() {
            for c in 0..PATCH_CELLS {
                if level.host.flags()[p * PATCH_CELLS + c] != FLAG_FLUID {
                    continue;
                }
                let (drho, _, _) = level.state_now(p, c);
                let vel = level.velocity_now(p, c);
                mass.add(drho * vol);
                for a in 0..3 {
                    mom[a].add((1.0 + drho) * vel[a] * vol);
                }
            }
        }
    }
    (mass.value(), mom.map(Sum::value))
}

/// One ramp `du` with `reflux` and `storage` on the CPU and (if `gpu`) the GPU, which must give
/// the same bits: the largest distance of the real and covered cells, of the momentum growth
/// from the mass times the force and of the mass from its start (both per level-0 cell), the
/// level-0 drho after the first step, and the largest force.
fn ramp_run(
    topo: &Topology,
    storage: Storage,
    reflux: Reflux,
    du: [f64; 3],
    gpu: bool,
) -> (f64, f64, f64, f64, f64) {
    ramp_run_of(topo, storage, reflux, du, gpu, 8, 11)
}

/// [`ramp_run`] with a ramp of `n_ramp` level-0 steps in a run of `steps`.
fn ramp_run_of(
    topo: &Topology,
    storage: Storage,
    reflux: Reflux,
    du: [f64; 3],
    gpu: bool,
    n_ramp: usize,
    steps: usize,
) -> (f64, f64, f64, f64, f64) {
    let p0 = Params::new(0.002, 0.6);
    let make = || {
        let mut ml = MultiLevel::new(
            topo,
            storage,
            &p0,
            vec![[0.0; 3]],
            |_, _| FLAG_FLUID,
            THREADS,
        )
        .unwrap();
        ml.set_reflux(reflux);
        ml.init(|_| CellState::uniform(DRHO, U0)).unwrap();
        ml
    };
    let mut cpu = make();
    let mut dev = gpu.then(|| {
        let mut ml = make();
        ml.to_gpu(0).unwrap();
        ml
    });
    let volume = 64.0 * 6.0 * 6.0 * 6.0;
    let mut v = U0;
    let mut before = mass_momentum_v(&cpu);
    let mass0 = before.0;
    let (mut worst, mut momentum, mut mass_off, mut step1, mut max_a) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for n in 0..steps {
        let a = ramp(du, n, n_ramp);
        max_a = a.iter().fold(max_a, |m, &x| m.max(x.abs()));
        set_force(&mut cpu, a);
        cpu.step().unwrap();
        for k in 0..3 {
            v[k] += a[k];
        }
        let d = distances(&cpu, v);
        if n == 0 {
            step1 = d[0][0];
        }
        for (l, dl) in d.iter().enumerate() {
            // the covered cells of the finest level do not exist
            worst = worst.max(dl[0]);
            if l + 1 < d.len() {
                worst = worst.max(dl[1]);
            }
        }
        let now = mass_momentum_v(&cpu);
        mass_off = mass_off.max((now.0 - mass0).abs() / volume);
        let mass = volume + now.0;
        for k in 0..3 {
            momentum = momentum.max((now.1[k] - before.1[k] - mass * a[k]).abs() / volume);
        }
        before = now;
        if let Some(g) = &mut dev {
            set_force(g, a);
            g.step().unwrap();
            g.download().unwrap();
            for (l, (x, y)) in cpu.levels.iter().zip(&g.levels).enumerate() {
                for p in x.real.clone().chain(x.covered.clone()) {
                    for c in 0..PATCH_CELLS {
                        let (dx, dy) = (x.host.cell_df(p, c), y.host.cell_df(p, c));
                        let same = dx.iter().zip(&dy).all(|(s, t)| s.to_bits() == t.to_bits());
                        assert!(
                            same,
                            "{storage:?} {reflux:?} step {}: level {l} patch {p} cell {c} differs on the GPU",
                            n + 1
                        );
                    }
                }
            }
        }
    }
    (worst, momentum, mass_off, step1, max_a)
}

/// F-T3 (`docs/spec/force.md` 7): without refluxing every level holds V(t) and the momentum
/// sum rho V grows by the mass times the force, both to rounding, on two and three levels.
/// With refluxing the mass stays to rounding and V is off by a term of the second order in the
/// force (the momentum flux rho u u of two fine steps is not that of the coarse step's middle
/// velocity), on the edges and corners of a box as on a slab (faces only): the timing of
/// `coupling.md` 7.2 charges a change in time to both fine steps alike. The momentum then
/// grows by the mass times the force only up to the kicks of the mass the refluxing moves
/// within a step.
#[test]
fn a_ramp_accelerates_a_uniform_flow_alike_on_every_level() {
    let du = [0.02, -0.01, 0.015];
    let gpu = lbm_kernels::gpu_count().is_ok_and(|n| n > 0) && !lbm_kernels::gpu_fmad_enabled();
    if !gpu {
        println!("no CUDA device without FMA contraction: GPU part skipped");
    }
    let bits = if gpu {
        "; the GPU gives the same bits"
    } else {
        ""
    };
    for (name, topo) in [
        ("two levels, a slab (faces only)", boxed([6, 6, 6], [2, 0, 0], [4, 6, 6])),
        ("two levels", boxed([6, 6, 6], [2, 2, 2], [4, 4, 4])),
        ("three levels", nested()),
    ] {
        for storage in [Storage::Fx64 { frac: 60 }, Storage::Fp64] {
            for reflux in [Reflux::Off, Reflux::MassMomentum] {
                let (worst, momentum, mass, step1, max_a) = ramp_run(&topo, storage, reflux, du, gpu);
                println!(
                    "{name}, {storage:?}, {reflux:?}: largest distance of V and drho {worst:.2e} ({:.1e} of the largest force {max_a:.2e}, {:.2} of its square); momentum growth off by {momentum:.1e}, mass by {mass:.1e} per level-0 cell; level-0 distance after the first step {step1:.1e}{bits}",
                    worst / max_a,
                    worst / (max_a * max_a)
                );
                let what = format!("{name} {storage:?} {reflux:?}");
                assert!(mass <= 1e-15, "{what}: mass off by {mass:e}");
                if reflux == Reflux::Off {
                    assert!(worst <= 1e-13, "{what}: distance {worst:e}");
                    assert!(momentum <= 1e-13, "{what}: momentum off by {momentum:e}");
                } else {
                    let bound = 0.25 * max_a * max_a;
                    assert!(worst <= bound, "{what}: distance {worst:e} above {bound:e}");
                    assert!(momentum <= 1e-5 * max_a * max_a, "{what}: momentum off by {momentum:e}");
                }
            }
        }
    }
}

/// Study (not a check): how the distance with refluxing follows the force. The same change of
/// velocity over ramps of 8 to 128 level-0 steps, and the ramp of 8 steps with half and a
/// quarter of the change: a distance of the second order in the force falls with the square
/// of the change.
#[test]
#[ignore]
fn ramp_length_study() {
    let du = [0.02, -0.01, 0.015];
    for (name, topo) in [
        ("two levels, a slab (faces only)", boxed([6, 6, 6], [2, 0, 0], [4, 6, 6])),
        ("two levels", boxed([6, 6, 6], [2, 2, 2], [4, 4, 4])),
        ("three levels", nested()),
    ] {
        for n_ramp in [8usize, 32, 128] {
            let (worst, _, _, _, max_a) =
                ramp_run_of(&topo, Storage::Fp64, Reflux::MassMomentum, du, false, n_ramp, n_ramp + 3);
            println!(
                "{name}, ramp of {n_ramp} steps: largest distance {worst:.2e} = {:.3} of the largest force {max_a:.2e} ({:.2} of its square), {:.2e} of the change {:.2e}",
                worst / max_a,
                worst / (max_a * max_a),
                worst / 0.02,
                0.02
            );
        }
        // The same ramp with a smaller change: a distance of the second order in the force
        // falls with the square of the change.
        for scale in [0.5, 0.25] {
            let small = du.map(|v| scale * v);
            let (worst, _, _, _, max_a) =
                ramp_run_of(&topo, Storage::Fp64, Reflux::MassMomentum, small, false, 8, 11);
            println!(
                "{name}, ramp of 8 steps, {scale} of the change: largest distance {worst:.2e} = {:.2} of the square of the largest force {max_a:.2e}",
                worst / (max_a * max_a)
            );
        }
    }
}
