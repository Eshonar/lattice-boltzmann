//! A patch that is not in memory (neighbour table entry -1) counts as a solid at rest
//! (`docs/spec/layout.md` section 5, `docs/spec/collision.md` section 7): a level without
//! patches whose cells are all flag 1 must step to the same bits as the level that keeps
//! them, in every arithmetic, with the generic and the specialised kernel copies, on the CPU
//! and on the GPU.

mod common;

use common::{SplitMix64, count_diff};
use lbm_core::{FLAG_FLUID, NBR, PATCH_CELLS, Q};
use lbm_kernels::{
    Arithmetic, AxisBc, CpuStepper, GpuLevel, HostLevel, Kernels, NbrIx, Params, Storage,
    UniformBox, gpu_count, gpu_fmad_enabled,
};

const NP: [usize; 3] = [5, 4, 3];
const STEPS: usize = 40;
/// F slots of one patch.
const F_PER_PATCH: usize = Q * PATCH_CELLS;

/// Patch positions made solid at rest: faces, edges and corners of the three touch fluid
/// patches and each other.
const SOLID: [[usize; 3]; 3] = [[1, 1, 1], [2, 1, 1], [2, 2, 1]];

fn params(arithmetic: Arithmetic) -> Params {
    let mut p = Params::new(0.003, 0.6);
    p.sigma = 0.9;
    // a uniform force that differs from the one of the step before (`docs/spec/force.md` 2.1)
    p.force = lbm_kernels::force::ForceStep::uniform([1e-5, -2e-6, 3e-6], [2e-6, 1e-6, -4e-6]);
    p.arithmetic = arithmetic;
    p
}

/// A periodic 20 x 16 x 12 box with the patches of `SOLID` all flag 1 (row 0 of the wall
/// table, at rest) and a moving wall layer at y = 15 (row 1), started from a smooth flow
/// with cell-scale noise. Returns the box, the level and the indices of the solid patches.
fn kept(storage: Storage) -> (UniformBox, HostLevel, Vec<usize>) {
    let grid = UniformBox::new(NP, [AxisBc::Periodic; 3], true).unwrap();
    let wall_u = vec![[0.0; 3], [0.06, 0.0, -0.02]];
    let mut level = grid.build(storage, wall_u).unwrap();
    let solid: Vec<usize> = SOLID.iter().map(|&s| grid.patch_at(s)).collect();
    let n = grid.n_cells();
    for p in 0..grid.n_patches() {
        for c in 0..PATCH_CELLS {
            let x = grid.position(p, c);
            let flag = if solid.contains(&p) {
                1
            } else if x[1] == n[1] - 1 {
                2
            } else {
                FLAG_FLUID
            };
            level.flags_mut()[p * PATCH_CELLS + c] = flag;
        }
    }
    level.validate().unwrap();
    grid.init_equilibrium(&mut level, |x| {
        let mut rng = SplitMix64((x[0] + n[0] * (x[1] + n[1] * x[2])) as u64 ^ 0xA11CE);
        let phase = 2.0 * std::f64::consts::PI * x[0] as f64 / n[0] as f64;
        let rho = 1.0 + 0.01 * rng.range(-1.0, 1.0);
        let u = [
            0.04 * phase.sin() + 0.01 * rng.range(-1.0, 1.0),
            0.03 * phase.cos() + 0.01 * rng.range(-1.0, 1.0),
            0.01 * rng.range(-1.0, 1.0),
        ];
        (rho, u)
    })
    .unwrap();
    (grid, level, solid)
}

/// The same level without the patches `gone`: the others keep their order, and every
/// neighbour entry that named a removed patch becomes -1. Returns the new index of every
/// old patch (None for the removed ones).
fn without(level: &HostLevel, gone: &[usize]) -> (HostLevel, Vec<Option<usize>>) {
    let n = level.n_patches();
    let mut new_of = vec![None; n];
    let mut next = 0;
    for (p, slot) in new_of.iter_mut().enumerate() {
        if !gone.contains(&p) {
            *slot = Some(next);
            next += 1;
        }
    }
    let mut out = HostLevel::new(next, level.storage(), level.wall_u().to_vec()).unwrap();
    for p in 0..n {
        let Some(q) = new_of[p] else { continue };
        out.flags_mut()[q * PATCH_CELLS..(q + 1) * PATCH_CELLS]
            .copy_from_slice(&level.flags()[p * PATCH_CELLS..(p + 1) * PATCH_CELLS]);
        for s in 0..NBR {
            let t = level.nbr()[p * NBR + s];
            out.nbr_mut()[q * NBR + s] = match new_of.get(t as usize) {
                Some(Some(r)) if t >= 0 => *r as NbrIx,
                _ => -1,
            };
        }
        out.f_src_bits_mut()[q * F_PER_PATCH..(q + 1) * F_PER_PATCH]
            .copy_from_slice(&level.f_src_bits()[p * F_PER_PATCH..(p + 1) * F_PER_PATCH]);
    }
    out.validate().unwrap();
    (out, new_of)
}

/// F and M of the kept patches of `full`, in the order of the level without them.
fn kept_bits(full: &HostLevel, new_of: &[Option<usize>]) -> (Vec<u64>, Vec<u64>) {
    let mut f = Vec::new();
    let mut m = Vec::new();
    for (p, q) in new_of.iter().enumerate() {
        if q.is_none() {
            continue;
        }
        f.extend_from_slice(&full.f_src_bits()[p * F_PER_PATCH..(p + 1) * F_PER_PATCH]);
        let mp = 4 * PATCH_CELLS;
        m.extend(full.m()[p * mp..(p + 1) * mp].iter().map(|v| v.to_bits()));
    }
    (f, m)
}

fn m_bits(level: &HostLevel) -> Vec<u64> {
    common::bits_of(level.m())
}

fn run_cpu(level: &mut HostLevel, params: &Params, kernels: Kernels) {
    let mut stepper = CpuStepper::new(8).unwrap();
    stepper.set_kernels(kernels);
    for _ in 0..STEPS {
        stepper.step(level, params).unwrap();
    }
}

/// The deviation of the mass of the fluid cells from the start, summed in the order of the
/// cells.
fn fluid_mass(level: &HostLevel) -> f64 {
    let mut sum = 0.0;
    for p in 0..level.n_patches() {
        for c in 0..PATCH_CELLS {
            if level.flags()[p * PATCH_CELLS + c] == FLAG_FLUID {
                sum += level.cell_df(p, c).iter().sum::<f64>();
            }
        }
    }
    sum
}

const CASES: [(&str, Storage, Arithmetic); 3] = [
    ("fp64", Storage::Fp64, Arithmetic::Fp64),
    ("fx64 store only", Storage::Fx64 { frac: 60 }, Arithmetic::Fp64),
    ("int64", Storage::Fx64 { frac: 60 }, Arithmetic::INT64),
];

#[test]
fn a_missing_patch_steps_like_a_solid_patch_at_rest_on_the_cpu() {
    for (name, storage, arithmetic) in CASES {
        let params = params(arithmetic);
        for kernels in [Kernels::Specialised, Kernels::Generic] {
            let (_, mut full, solid) = kept(storage);
            let (mut holed, new_of) = without(&full, &solid);
            let mass0 = fluid_mass(&holed);
            run_cpu(&mut full, &params, kernels);
            run_cpu(&mut holed, &params, kernels);
            assert_eq!(full.range_flags(), 0, "{name}: left the working range");
            let (f, m) = kept_bits(&full, &new_of);
            let (df, first) = count_diff(&f, holed.f_src_bits());
            let (dm, _) = count_diff(&m, &m_bits(&holed));
            println!(
                "{name} {kernels:?}: {} patches without the {} solid ones vs with them, {STEPS} steps: \
                 {df} of {} F slots and {dm} of {} M values differ (must be 0); fluid mass change {:.2e}",
                holed.n_patches(),
                solid.len(),
                f.len(),
                m.len(),
                fluid_mass(&holed) - mass0
            );
            assert_eq!((df, dm), (0, 0), "first differing F slot: {first:?}");
        }
    }
}

#[test]
fn a_missing_patch_gives_the_same_bits_on_the_gpu() {
    assert!(gpu_count().unwrap() >= 1, "no CUDA device found");
    if gpu_fmad_enabled() {
        println!("GPU built with FMA contraction: bit comparison skipped");
        return;
    }
    for (name, storage, arithmetic) in CASES {
        let params = params(arithmetic);
        let (_, full, solid) = kept(storage);
        let (mut reference, _) = without(&full, &solid);
        run_cpu(&mut reference, &params, Kernels::Specialised);
        for kernels in [Kernels::Specialised, Kernels::Generic] {
            let (mut host, _) = without(&full, &solid);
            let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
            gpu.set_kernels(kernels).unwrap();
            for _ in 0..STEPS {
                gpu.step(&params).unwrap();
            }
            let n = host.n_patches();
            gpu.download_f(&mut host, 0..n).unwrap();
            gpu.download_m(&mut host, 0..n).unwrap();
            let (df, first) = count_diff(reference.f_src_bits(), host.f_src_bits());
            let (dm, _) = count_diff(&m_bits(&reference), &m_bits(&host));
            println!(
                "{name} {kernels:?}: level with missing patches, GPU vs CPU after {STEPS} steps: {df} of {} F \
                 slots and {dm} of {} M values differ (must be 0)",
                host.f_src_bits().len(),
                host.m().len()
            );
            assert_eq!((df, dm), (0, 0), "first differing F slot: {first:?}");
        }
    }
}
