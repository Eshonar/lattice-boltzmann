//! One-buffer (AA pattern) streaming against the two-buffer kernels, which are the reference
//! (`docs/spec/layout.md` section 8, `docs/DESIGN.md` section 4.3).
//!
//! After every step, even and odd, the pre-collision values of every fluid cell (read where
//! the layout of the parity keeps them) and the whole M buffer must equal the two-buffer
//! level bit for bit: in fp64, fx64 store-only and int64 arithmetic, with the specialised,
//! generic and subgrid-pass copies of phase (b), on the CPU and on the GPU. The cases are the
//! box of `tests/devices.rs` (moving walls on two axes, body force, gradient blend, WALE),
//! the level with missing patches of `tests/missing.rs`, and a box with inactive cells
//! enclosed in a solid block.

mod common;

use common::{SplitMix64, count_diff};
use lbm_core::{FLAG_FLUID, FLAG_INACTIVE, NBR, PATCH_CELLS, Q, f_index};
use lbm_kernels::{
    AaLevel, Arithmetic, AxisBc, CpuStepper, GpuAaLevel, GpuLayout, GpuLevel, HostLevel, Kernels,
    NbrIx, Params, Parity, PatchList, Storage, UniformBox, gpu_count, gpu_fmad_enabled,
};

const STEPS: usize = 40;
const F_PER_PATCH: usize = Q * PATCH_CELLS;

const CASES: [(&str, Storage, Arithmetic); 3] = [
    ("fp64", Storage::Fp64, Arithmetic::Fp64),
    (
        "fx64 store only",
        Storage::Fx64 { frac: 60 },
        Arithmetic::Fp64,
    ),
    ("int64", Storage::Fx64 { frac: 60 }, Arithmetic::INT64),
];

const KERNELS: [Kernels; 3] = [Kernels::Specialised, Kernels::Generic, Kernels::SubgridPass];

fn params(arithmetic: Arithmetic) -> Params {
    let mut p = Params::new(0.003, 0.6);
    p.sigma = 0.9;
    // a uniform force that differs from the one of the step before (`docs/spec/force.md` 2.1)
    p.force = lbm_kernels::force::ForceStep::uniform([1e-5, -2e-6, 3e-6], [2e-6, 1e-6, -4e-6]);
    p.arithmetic = arithmetic;
    p
}

/// Equilibrium of a smooth flow with cell-scale noise that depends only on the position.
fn init_flow(grid: &UniformBox, level: &mut HostLevel, seed: u64) {
    let n = grid.n_cells();
    grid.init_equilibrium(level, |x| {
        let mut rng = SplitMix64((x[0] + n[0] * (x[1] + n[1] * x[2])) as u64 ^ seed);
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
}

/// The box of tests/devices.rs: 24 x 16 x 12 cells, periodic along x, moving walls on y and z.
fn walls_case(storage: Storage) -> HostLevel {
    let bc = [
        AxisBc::Periodic,
        AxisBc::Walls { lo: 0, hi: 1 },
        AxisBc::Walls { lo: 2, hi: 3 },
    ];
    let wall_u = vec![
        [0.0; 3],
        [0.08, 0.0, -0.03],
        [0.02, -0.04, 0.0],
        [0.0, 0.05, 0.0],
    ];
    let grid = UniformBox::new([6, 4, 3], bc, true).unwrap();
    let mut level = grid.build(storage, wall_u).unwrap();
    init_flow(&grid, &mut level, 0x5EED);
    level
}

/// A periodic 16 x 16 x 12 box with a solid block of one patch whose inner 2 x 2 x 2 cells
/// are inactive (no fluid cell touches them), and a moving wall layer at y = 15.
fn inactive_case(storage: Storage) -> HostLevel {
    let grid = UniformBox::new([4, 4, 3], [AxisBc::Periodic; 3], true).unwrap();
    let mut level = grid
        .build(storage, vec![[0.0; 3], [0.05, 0.0, 0.02]])
        .unwrap();
    let block = grid.patch_at([1, 1, 1]);
    for p in 0..grid.n_patches() {
        for c in 0..PATCH_CELLS {
            let x = grid.position(p, c);
            let inner = (5..7).contains(&x[0]) && (5..7).contains(&x[1]) && (5..7).contains(&x[2]);
            level.flags_mut()[p * PATCH_CELLS + c] = if p == block {
                if inner { FLAG_INACTIVE } else { 1 }
            } else if x[1] == 15 {
                2
            } else {
                FLAG_FLUID
            };
        }
    }
    level.validate().unwrap();
    init_flow(&grid, &mut level, 0x1AC7);
    level
}

/// Differing fluid F slots (pre-collision values wherever the AA layout keeps them) and
/// differing M values; the number of fluid slots compared; the first differing
/// (patch, cell, q).
struct Diff {
    f: usize,
    m: usize,
    compared: usize,
    first: Option<(usize, usize, usize)>,
}

fn diff(reference: &HostLevel, aa: &AaLevel) -> Diff {
    let mut d = Diff {
        f: 0,
        m: 0,
        compared: 0,
        first: None,
    };
    let fr = reference.f_src_bits();
    for p in 0..reference.n_patches() {
        for c in 0..PATCH_CELLS {
            if reference.flags()[p * PATCH_CELLS + c] != FLAG_FLUID {
                continue;
            }
            let bits = aa.cell_bits(p, c);
            for (q, &b) in bits.iter().enumerate() {
                d.compared += 1;
                if b != fr[f_index(p, q, c)] {
                    d.f += 1;
                    d.first.get_or_insert((p, c, q));
                }
            }
        }
    }
    d.m = count_diff(&common::bits_of(reference.m()), &common::bits_of(aa.m())).0;
    d
}

fn finite(level: &HostLevel) -> bool {
    (0..level.n_patches()).all(|p| {
        (0..PATCH_CELLS).all(|c| {
            level.flags()[p * PATCH_CELLS + c] != FLAG_FLUID
                || level
                    .cell_df(p, c)
                    .iter()
                    .all(|v| v.is_finite() && v.abs() < 1.0)
        })
    })
}

/// Steps the two-buffer reference and the one-buffer level side by side on the CPU and
/// compares after every step. Returns the worst differences seen after even and after odd
/// steps.
fn compare_cpu(
    reference: &mut HostLevel,
    aa: &mut AaLevel,
    params: &Params,
    stepper_ref: &CpuStepper,
    stepper_aa: &CpuStepper,
    steps: usize,
) -> [(usize, usize); 2] {
    let mut worst = [(0usize, 0usize); 2];
    for t in 0..steps {
        assert_eq!(aa.parity(), Parity::of_step(t as u64));
        stepper_ref.step(reference, params).unwrap();
        stepper_aa.aa_step(aa, params).unwrap();
        let d = diff(reference, aa);
        let slot = (t + 1) % 2; // 0: the level is now in the even layout
        worst[slot].0 = worst[slot].0.max(d.f);
        worst[slot].1 = worst[slot].1.max(d.m);
        assert_eq!(
            (d.f, d.m),
            (0, 0),
            "step {}: {} fluid F slots of {} and {} M values differ; first (patch, cell, q) {:?}",
            t + 1,
            d.f,
            d.compared,
            d.m,
            d.first
        );
    }
    worst
}

#[test]
fn cpu_one_buffer_equals_two_buffers_after_every_step() {
    for (name, storage, arithmetic) in CASES {
        let params = params(arithmetic);
        let stepper_ref = CpuStepper::new(8).unwrap();
        for kernels in KERNELS {
            for threads in [1usize, 8] {
                if threads == 1 && kernels != Kernels::Specialised {
                    continue;
                }
                let mut reference = walls_case(storage);
                let mut aa = AaLevel::from_host(&reference).unwrap();
                let mut stepper = CpuStepper::new(threads).unwrap();
                stepper.set_kernels(kernels);
                let worst = compare_cpu(
                    &mut reference,
                    &mut aa,
                    &params,
                    &stepper_ref,
                    &stepper,
                    STEPS,
                );
                assert!(finite(&reference), "{name}: the test case blew up");
                assert_eq!(reference.range_flags(), 0, "{name}: left the working range");
                assert_eq!(aa.range_flags(), reference.range_flags());
                // after an even number of steps the raw buffer itself is the normal layout
                let raw_diff = (0..reference.n_patches())
                    .flat_map(|p| (0..PATCH_CELLS).map(move |c| (p, c)))
                    .filter(|&(p, c)| reference.flags()[p * PATCH_CELLS + c] == FLAG_FLUID)
                    .flat_map(|(p, c)| (0..Q).map(move |q| f_index(p, q, c)))
                    .filter(|&i| aa.f_bits()[i] != reference.f_src_bits()[i])
                    .count();
                println!(
                    "{name} {kernels:?} {threads} threads, walls box, {STEPS} steps: worst after even steps {} F \
                     slots / {} M values, after odd steps {} / {} differ (must be 0); raw buffer after \
                     {STEPS} steps: {raw_diff} fluid slots differ (must be 0)",
                    worst[0].0, worst[0].1, worst[1].0, worst[1].1
                );
                assert_eq!(raw_diff, 0);
            }
        }
    }
}

#[test]
fn cpu_one_buffer_with_inactive_cells_in_a_solid_block() {
    for (name, storage, arithmetic) in CASES {
        let params = params(arithmetic);
        let stepper_ref = CpuStepper::new(8).unwrap();
        for kernels in KERNELS {
            let mut reference = inactive_case(storage);
            let mut aa = AaLevel::from_host(&reference).unwrap();
            let mut stepper = CpuStepper::new(8).unwrap();
            stepper.set_kernels(kernels);
            let m_inactive: Vec<u64> = inactive_m(&aa);
            compare_cpu(
                &mut reference,
                &mut aa,
                &params,
                &stepper_ref,
                &stepper,
                STEPS,
            );
            assert_eq!(reference.range_flags(), 0, "{name}: left the working range");
            let untouched = inactive_m(&aa) == m_inactive;
            println!(
                "{name} {kernels:?}: box with 8 inactive cells inside a solid patch, {STEPS} steps: fluid F and \
                 M equal the two-buffer level after every step; M of the inactive cells untouched: {untouched}"
            );
            assert!(untouched);
        }
    }
}

fn inactive_m(aa: &AaLevel) -> Vec<u64> {
    let mut out = Vec::new();
    for p in 0..aa.n_patches() {
        for c in 0..PATCH_CELLS {
            if aa.flags()[p * PATCH_CELLS + c] == FLAG_INACTIVE {
                out.extend(aa.macro_at(p, c).map(f64::to_bits));
            }
        }
    }
    out
}

#[test]
fn cpu_phases_on_ranges_and_lists_equal_the_full_step() {
    let params = params(Arithmetic::Fp64);
    let stepper = CpuStepper::new(4).unwrap();
    let mut reference = walls_case(Storage::Fp64);
    let mut whole = AaLevel::from_host(&reference).unwrap();
    let mut parts = AaLevel::from_host(&reference).unwrap();
    let n = parts.n_patches();
    let (a, b) = (n / 3, 2 * n / 3 + 1);
    let odd_list = PatchList::new((0..n as u64).filter(|p| p % 2 == 1).collect()).unwrap();
    let even_list = odd_list.complement(n).unwrap();
    for t in 0..4 {
        stepper.step(&mut reference, &params).unwrap();
        stepper.aa_step(&mut whole, &params).unwrap();
        if t % 2 == 0 {
            for r in [b..n, 0..a, a..b] {
                stepper.aa_macro_range(&mut parts, &params, r).unwrap();
            }
            for r in [a..b, b..n, 0..a] {
                stepper
                    .aa_collide_push_range(&mut parts, &params, r)
                    .unwrap();
            }
        } else {
            for l in [&odd_list, &even_list] {
                stepper.aa_macro_list(&mut parts, &params, l).unwrap();
            }
            for l in [&even_list, &odd_list] {
                stepper
                    .aa_collide_push_list(&mut parts, &params, l)
                    .unwrap();
            }
        }
        parts.advance();
        let d = diff(&reference, &parts);
        let raw = count_diff(whole.f_bits(), parts.f_bits()).0;
        println!(
            "step {} ({}) split into {}: {} fluid F slots and {} M values differ from the two-buffer step, \
             {raw} slots of the whole buffer differ from the one-buffer step on all patches (all must be 0)",
            t + 1,
            if t % 2 == 0 { "even" } else { "odd" },
            if t % 2 == 0 {
                "patch ranges"
            } else {
                "patch lists"
            },
            d.f,
            d.m
        );
        assert_eq!((d.f, d.m, raw), (0, 0, 0));
    }
    assert!(
        stepper
            .aa_collide_push_range(&mut parts, &params, 0..n + 1)
            .is_err()
    );
}

#[test]
fn normal_layout_after_an_odd_step_continues_bit_for_bit() {
    for (name, storage, arithmetic) in CASES {
        let params = params(arithmetic);
        let stepper = CpuStepper::new(8).unwrap();
        let mut reference = walls_case(storage);
        let mut aa = AaLevel::from_host(&reference).unwrap();
        for _ in 0..7 {
            stepper.step(&mut reference, &params).unwrap();
            stepper.aa_step(&mut aa, &params).unwrap();
        }
        assert_eq!(aa.parity(), Parity::Odd);
        let normal = aa.normal_f_bits();
        aa.make_even();
        assert_eq!(aa.f_bits(), &normal[..]);
        let before = diff(&reference, &aa);
        for _ in 0..6 {
            stepper.step(&mut reference, &params).unwrap();
            stepper.aa_step(&mut aa, &params).unwrap();
        }
        let after = diff(&reference, &aa);
        println!(
            "{name}: odd layout after 7 steps brought into the normal layout: {} fluid slots differ; 6 more \
             steps from there: {} fluid F slots and {} M values differ (all must be 0)",
            before.f, after.f, after.m
        );
        assert_eq!((before.f, after.f, after.m), (0, 0, 0));
    }
}

// ------------------------------------------------------------------- missing patches

/// Patch positions made solid at rest in the box of tests/missing.rs.
const SOLID: [[usize; 3]; 3] = [[1, 1, 1], [2, 1, 1], [2, 2, 1]];

/// The level of tests/missing.rs: a periodic 20 x 16 x 12 box with the patches of `SOLID`
/// all flag 1 and a moving wall layer at y = 15.
fn kept(storage: Storage) -> (HostLevel, Vec<usize>) {
    let grid = UniformBox::new([5, 4, 3], [AxisBc::Periodic; 3], true).unwrap();
    let mut level = grid
        .build(storage, vec![[0.0; 3], [0.06, 0.0, -0.02]])
        .unwrap();
    let solid: Vec<usize> = SOLID.iter().map(|&s| grid.patch_at(s)).collect();
    let n = grid.n_cells();
    for p in 0..grid.n_patches() {
        for c in 0..PATCH_CELLS {
            let x = grid.position(p, c);
            level.flags_mut()[p * PATCH_CELLS + c] = if solid.contains(&p) {
                1
            } else if x[1] == n[1] - 1 {
                2
            } else {
                FLAG_FLUID
            };
        }
    }
    level.validate().unwrap();
    init_flow(&grid, &mut level, 0xA11CE);
    (level, solid)
}

/// The level without the patches `gone`; entries that named them become -1.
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

/// The kept patches of the full two-buffer level in the order of the level without the
/// solid ones.
fn kept_part(full: &HostLevel, new_of: &[Option<usize>], holed: &HostLevel) -> HostLevel {
    let mut out = holed.clone();
    let mp = 4 * PATCH_CELLS;
    for (p, q) in new_of.iter().enumerate() {
        let Some(q) = *q else { continue };
        out.f_src_bits_mut()[q * F_PER_PATCH..(q + 1) * F_PER_PATCH]
            .copy_from_slice(&full.f_src_bits()[p * F_PER_PATCH..(p + 1) * F_PER_PATCH]);
        out.m_mut()[q * mp..(q + 1) * mp].copy_from_slice(&full.m()[p * mp..(p + 1) * mp]);
    }
    out
}

#[test]
fn missing_patches_on_the_cpu() {
    for (name, storage, arithmetic) in CASES {
        let params = params(arithmetic);
        let stepper_ref = CpuStepper::new(8).unwrap();
        for kernels in KERNELS {
            let (mut full, solid) = kept(storage);
            let (holed, new_of) = without(&full, &solid);
            let mut aa = AaLevel::from_host(&holed).unwrap();
            let mut stepper = CpuStepper::new(8).unwrap();
            stepper.set_kernels(kernels);
            let mut worst = [(0usize, 0usize); 2];
            for t in 0..STEPS {
                stepper_ref.step(&mut full, &params).unwrap();
                stepper.aa_step(&mut aa, &params).unwrap();
                let d = diff(&kept_part(&full, &new_of, &holed), &aa);
                let slot = (t + 1) % 2;
                worst[slot].0 = worst[slot].0.max(d.f);
                worst[slot].1 = worst[slot].1.max(d.m);
            }
            assert_eq!(full.range_flags(), 0, "{name}: left the working range");
            println!(
                "{name} {kernels:?}: one-buffer level without the {} solid patches vs two-buffer level with \
                 them, {STEPS} steps: worst after even steps {} F slots / {} M values, after odd steps {} / {} \
                 differ (must be 0)",
                solid.len(),
                worst[0].0,
                worst[0].1,
                worst[1].0,
                worst[1].1
            );
            assert_eq!(worst, [(0, 0); 2]);
        }
    }
}

// --------------------------------------------------------------------------------- GPU

/// Runs the one-buffer level on the GPU for `STEPS - 1` (odd) and then `STEPS` (even) steps
/// and compares with the two-buffer CPU reference at both points.
fn gpu_against(
    name: &str,
    what: &str,
    reference_at: &[HostLevel; 2],
    start: &HostLevel,
    params: &Params,
    kernels: Kernels,
    layout: GpuLayout,
) {
    let mut host = AaLevel::from_host(start).unwrap();
    let mut gpu = GpuAaLevel::from_host(0, &mut host).unwrap();
    gpu.set_kernels(kernels).unwrap();
    gpu.set_layout(layout).unwrap();
    let mut out = Vec::new();
    for (i, steps) in [STEPS - 1, 1].into_iter().enumerate() {
        for _ in 0..steps {
            gpu.step(params).unwrap();
        }
        gpu.download_level(&mut host).unwrap();
        let d = diff(&reference_at[i], &host);
        out.push((d.f, d.m, d.compared, d.first));
    }
    let flags = gpu.range_flags().unwrap();
    println!(
        "{name} {kernels:?} {layout:?}, {what}, GPU vs two-buffer CPU: after {} steps (odd layout) {} of {} fluid \
         F slots and {} M values differ, after {STEPS} steps {} and {} (all must be 0); range record {flags}",
        STEPS - 1,
        out[0].0,
        out[0].2,
        out[0].1,
        out[1].0,
        out[1].1
    );
    assert_eq!(flags, 0);
    for (f, m, _, first) in out {
        assert_eq!(
            (f, m),
            (0, 0),
            "first differing (patch, cell, q): {first:?}"
        );
    }
}

/// The two-buffer CPU state after STEPS - 1 and STEPS steps.
fn references(start: &HostLevel, params: &Params) -> [HostLevel; 2] {
    let stepper = CpuStepper::new(8).unwrap();
    let mut level = start.clone();
    for _ in 0..STEPS - 1 {
        stepper.step(&mut level, params).unwrap();
    }
    let odd = level.clone();
    stepper.step(&mut level, params).unwrap();
    [odd, level]
}

fn gpu_ready() -> bool {
    if !lbm_kernels::gpu_for_test() {
        return false;
    }
    if gpu_fmad_enabled() {
        println!("GPU built with FMA contraction: bit comparison skipped");
        return false;
    }
    true
}

#[test]
fn gpu_one_buffer_equals_two_buffers() {
    if !gpu_ready() {
        return;
    }
    for (name, storage, arithmetic) in CASES {
        let params = params(arithmetic);
        let start = walls_case(storage);
        let reference = references(&start, &params);
        for kernels in KERNELS {
            for layout in [GpuLayout::PatchPerBlock, GpuLayout::FourPatchesPerBlock] {
                gpu_against(
                    name,
                    "walls box",
                    &reference,
                    &start,
                    &params,
                    kernels,
                    layout,
                );
            }
        }
    }
}

#[test]
fn gpu_one_buffer_with_missing_patches_and_inactive_cells() {
    if !gpu_ready() {
        return;
    }
    for (name, storage, arithmetic) in CASES {
        let params = params(arithmetic);
        // missing patches: the reference steps the level that keeps them
        let (full, solid) = kept(storage);
        let (holed, new_of) = without(&full, &solid);
        let full_ref = references(&full, &params);
        let reference = [
            kept_part(&full_ref[0], &new_of, &holed),
            kept_part(&full_ref[1], &new_of, &holed),
        ];
        // inactive cells in a solid block
        let start_inactive = inactive_case(storage);
        let reference_inactive = references(&start_inactive, &params);
        for kernels in KERNELS {
            gpu_against(
                name,
                "missing patches",
                &reference,
                &holed,
                &params,
                kernels,
                GpuLayout::PatchPerBlock,
            );
            gpu_against(
                name,
                "inactive cells",
                &reference_inactive,
                &start_inactive,
                &params,
                kernels,
                GpuLayout::PatchPerBlock,
            );
        }
    }
}

#[test]
fn gpu_phases_on_ranges_and_lists() {
    if !gpu_ready() {
        return;
    }
    let params = params(Arithmetic::Fp64);
    let start = walls_case(Storage::Fp64);
    let stepper = CpuStepper::new(8).unwrap();
    let mut reference = start.clone();
    let mut host = AaLevel::from_host(&start).unwrap();
    let mut gpu = GpuAaLevel::from_host(0, &mut host).unwrap();
    let n = host.n_patches();
    let (a, b) = (n / 3, 2 * n / 3 + 1);
    let odd = PatchList::new((0..n as u64).filter(|p| p % 2 == 1).collect()).unwrap();
    let even = odd.complement(n).unwrap();
    let (g_odd, g_even) = (
        gpu.create_patch_list(&odd).unwrap(),
        gpu.create_patch_list(&even).unwrap(),
    );
    for t in 0..4 {
        stepper.step(&mut reference, &params).unwrap();
        if t % 2 == 0 {
            for r in [b..n, 0..a, a..b] {
                gpu.macro_range(&params, r).unwrap();
            }
            for r in [a..b, b..n, 0..a] {
                gpu.collide_push_range(&params, r).unwrap();
            }
        } else {
            gpu.macro_list(&params, &g_even).unwrap();
            gpu.macro_list(&params, &g_odd).unwrap();
            gpu.collide_push_list(&params, &g_odd).unwrap();
            gpu.collide_push_list(&params, &g_even).unwrap();
        }
        gpu.advance();
        gpu.download_level(&mut host).unwrap();
        let d = diff(&reference, &host);
        println!(
            "GPU step {} split into {}: {} fluid F slots and {} M values differ from the two-buffer CPU step \
             (must be 0)",
            t + 1,
            if t % 2 == 0 {
                "patch ranges"
            } else {
                "patch lists"
            },
            d.f,
            d.m
        );
        assert_eq!((d.f, d.m), (0, 0));
    }
    gpu.destroy_patch_list(g_odd).unwrap();
    gpu.destroy_patch_list(g_even).unwrap();
}

#[test]
fn memory_per_cell_drops_by_one_f_buffer() {
    let start = walls_case(Storage::Fp64);
    let n = start.n_patches();
    let cells = (n * PATCH_CELLS) as f64;
    let mut host = AaLevel::from_host(&start).unwrap();
    let aa_host = host.bytes();
    // the host two-buffer level: two F buffers, M, flags, neighbour table, interior mask,
    // wall table
    let two_host = n
        * (2 * F_PER_PATCH * 8 + 4 * PATCH_CELLS * 8 + PATCH_CELLS + NBR * size_of::<NbrIx>() + 1)
        + start.wall_u().len() * 24;
    println!(
        "host: two buffers {:.1} bytes per cell, one buffer {:.1} bytes per cell (F buffer = {:.1})",
        two_host as f64 / cells,
        aa_host as f64 / cells,
        (F_PER_PATCH * 8) as f64 / PATCH_CELLS as f64
    );
    assert_eq!(two_host - aa_host, n * F_PER_PATCH * 8);
    if gpu_count().unwrap_or(0) < 1 {
        return;
    }
    let mut start = start;
    let two = GpuLevel::from_host(0, &mut start).unwrap().bytes().unwrap();
    let mut gpu = GpuAaLevel::from_host(0, &mut host).unwrap();
    let one = gpu.bytes().unwrap();
    println!(
        "GPU: two buffers {two} bytes = {:.1} per cell, one buffer {one} bytes = {:.1} per cell; difference \
         {} bytes = one F buffer of {} patches",
        two as f64 / cells,
        one as f64 / cells,
        two - one,
        n
    );
    assert_eq!(two - one, (n * F_PER_PATCH * 8) as u64);
    // the one F buffer is LBM_BUF_F_SRC; there is no F_dst, and only 64-thread layouts run
    assert!(
        gpu.download(lbm_kernels::Buffer::FDst, 0, &mut vec![0u64; F_PER_PATCH])
            .is_err()
    );
    assert!(gpu.set_layout(GpuLayout::WarpPerPatch).is_err());
}

#[test]
fn the_comparison_sees_one_changed_bit_and_a_wrong_parity() {
    let params = params(Arithmetic::Fp64);
    let stepper = CpuStepper::new(8).unwrap();
    let mut reference = walls_case(Storage::Fp64);
    let mut aa = AaLevel::from_host(&reference).unwrap();
    let interior = aa
        .interior_mask()
        .unwrap()
        .iter()
        .filter(|&&i| i != 0)
        .count();
    for _ in 0..3 {
        stepper.step(&mut reference, &params).unwrap();
        stepper.aa_step(&mut aa, &params).unwrap();
    }
    assert_eq!(diff(&reference, &aa).f, 0);
    // one bit of one value of a fluid cell, wherever the odd layout keeps it
    let (p, c) = (0..aa.n_patches())
        .flat_map(|p| (0..PATCH_CELLS).map(move |c| (p, c)))
        .find(|&(p, c)| aa.flags()[p * PATCH_CELLS + c] == FLAG_FLUID)
        .unwrap();
    let at = aa.place(p, c, 5).unwrap();
    let mut changed = aa.clone();
    changed.f_bits_mut()[at] ^= 1;
    let one = diff(&reference, &changed).f;
    // the same buffer read as if it were in the even layout
    let mut wrong = aa.clone();
    wrong.set_parity(Parity::Even);
    let d = diff(&reference, &wrong);
    // the device's interior test agrees with the host's
    let gpu_interior = if gpu_count().unwrap_or(0) >= 1 {
        let gpu = GpuAaLevel::from_host(0, &mut aa)
            .unwrap()
            .interior_mask()
            .unwrap();
        Some(gpu == aa.interior_mask().unwrap())
    } else {
        None
    };
    println!(
        "walls box: {interior} of {} patches interior; one flipped bit -> {one} differing slot (must be 1); \
         odd layout read as even -> {} of {} fluid slots differ (must be > 0); GPU interior mask equal: \
         {gpu_interior:?}",
        aa.n_patches(),
        d.f,
        d.compared
    );
    assert!(interior > 0);
    assert_eq!(one, 1);
    assert!(d.f > d.compared / 2);
    assert_ne!(gpu_interior, Some(false));
}

// ------------------------------------------------------------ one level on CPU and GPU

/// The walls box of `walls_case` and its patch grid.
fn walls_grid() -> UniformBox {
    let bc = [
        AxisBc::Periodic,
        AxisBc::Walls { lo: 0, hi: 1 },
        AxisBc::Walls { lo: 2, hi: 3 },
    ];
    UniformBox::new([6, 4, 3], bc, true).unwrap()
}

/// Steps one level cut in two, part 0 on the CPU and part 1 on the GPU, both with one
/// buffer, with the exchange of DESIGN.md 7.2 (border patches first, values sent while the
/// interior is computed) and the lists of `aa_direction_lists`. After every step the owned
/// patches of both parts must equal the two-buffer level stepped whole on the CPU.
fn split_against_whole(name: &str, storage: Storage, arithmetic: Arithmetic, cut: &str) {
    use lbm_kernels::aa::aa_direction_lists;
    use lbm_kernels::{LinkData, split_level};
    let params = params(arithmetic);
    let grid = walls_grid();
    let mut whole = walls_case(storage);
    let owner: Vec<u8> = (0..grid.n_patches())
        .map(|p| {
            let x = grid.position(p, 0);
            let px = [x[0] / 4, x[1] / 4, x[2] / 4];
            match cut {
                "slab" => (px[0] >= 3) as u8,
                _ => ((px[0] + px[1] + px[2]) % 2) as u8,
            }
        })
        .collect();
    let parts = split_level(&whole, &owner).unwrap();
    let to_gpu = aa_direction_lists(&parts[0].view(), &parts[1].view()).unwrap();
    let to_cpu = aa_direction_lists(&parts[1].view(), &parts[0].view()).unwrap();
    let (border0, interior0) = parts[0].view().border_and_interior().unwrap();
    let (border1, interior1) = parts[1].view().border_and_interior().unwrap();

    let stepper_ref = CpuStepper::new(8).unwrap();
    let cpu = CpuStepper::new(8).unwrap();
    let mut level0 = AaLevel::from_host(&parts[0].level).unwrap();
    let mut host1 = AaLevel::from_host(&parts[1].level).unwrap();
    let mut gpu = GpuAaLevel::from_host(0, &mut host1).unwrap();
    let (gb, gi) = (
        gpu.create_patch_list(&border1).unwrap(),
        gpu.create_patch_list(&interior1).unwrap(),
    );
    let m_send = gpu.create_send_link(LinkData::M, &to_cpu.m_src).unwrap();
    let m_recv = gpu.create_recv_link(LinkData::M, &to_gpu.m_dst).unwrap();
    let f_send = [
        gpu.create_send_link(LinkData::F, &to_cpu.even_f_src)
            .unwrap(),
        gpu.create_send_link(LinkData::F, &to_cpu.odd_f_src)
            .unwrap(),
    ];
    let f_recv = [
        gpu.create_recv_link(LinkData::F, &to_gpu.even_f_dst)
            .unwrap(),
        gpu.create_recv_link(LinkData::F, &to_gpu.odd_f_dst)
            .unwrap(),
    ];

    let mut worst = (0usize, 0usize);
    for t in 0..STEPS {
        let k = t % 2;
        let parity = level0.parity();
        assert_eq!(parity, gpu.parity());
        stepper_ref.step(&mut whole, &params).unwrap();
        // phase (a): border, M out, interior, M in
        gpu.macro_list(&params, &gb).unwrap();
        gpu.link_send(&m_send).unwrap();
        gpu.macro_list(&params, &gi).unwrap();
        cpu.aa_macro_list(&mut level0, &params, &border0).unwrap();
        cpu.pack_m(
            level0.m(),
            &to_gpu.m_src,
            gpu.link_buffer_mut(&m_recv).unwrap(),
        )
        .unwrap();
        gpu.link_upload(&m_recv).unwrap();
        cpu.aa_macro_list(&mut level0, &params, &interior0).unwrap();
        gpu.link_unpack(&m_recv).unwrap();
        let (data, _) = gpu.link_wait(&m_send).unwrap();
        cpu.unpack_m(level0.m_mut(), &to_cpu.m_dst, data).unwrap();
        // phase (b): border, F of this parity out, interior, F in
        let (src0, _) = to_gpu.f_lists(parity);
        let (_, dst0) = to_cpu.f_lists(parity);
        gpu.collide_push_list(&params, &gb).unwrap();
        gpu.link_send(&f_send[k]).unwrap();
        gpu.collide_push_list(&params, &gi).unwrap();
        cpu.aa_collide_push_list(&mut level0, &params, &border0)
            .unwrap();
        cpu.pack(
            level0.f_bits(),
            src0,
            gpu.link_buffer_mut(&f_recv[k]).unwrap(),
        )
        .unwrap();
        gpu.link_upload(&f_recv[k]).unwrap();
        cpu.aa_collide_push_list(&mut level0, &params, &interior0)
            .unwrap();
        gpu.link_unpack(&f_recv[k]).unwrap();
        let (data, _) = gpu.link_wait(&f_send[k]).unwrap();
        cpu.unpack(level0.f_bits_mut(), dst0, data).unwrap();
        level0.advance();
        gpu.advance();

        // compare the owned patches of both parts with the whole level
        gpu.download_level(&mut host1).unwrap();
        let (mut df, mut dm) = (0usize, 0usize);
        for (part, level) in parts.iter().zip([&level0, &host1]) {
            for (lp, &g) in part.global.iter().enumerate().take(part.n_owned) {
                let g = g as usize;
                for c in 0..PATCH_CELLS {
                    if level.flags()[lp * PATCH_CELLS + c] == FLAG_FLUID {
                        let bits = level.cell_bits(lp, c);
                        df += (0..Q)
                            .filter(|&q| bits[q] != whole.f_src_bits()[f_index(g, q, c)])
                            .count();
                    }
                    let (a, b) = (level.macro_at(lp, c), whole.macro_at(g, c));
                    dm += (0..4).filter(|&i| a[i].to_bits() != b[i].to_bits()).count();
                }
            }
        }
        worst = (worst.0.max(df), worst.1.max(dm));
        assert_eq!(
            (df, dm),
            (0, 0),
            "{name} {cut}: step {}: {df} fluid F slots and {dm} M values of the owned patches differ",
            t + 1
        );
    }
    let flags = gpu.range_flags().unwrap() | level0.range_flags();
    println!(
        "{name}, {cut} cut: CPU {} owned + {} copies (border {}), GPU {} owned + {} copies (border {}); per step and \
         direction {} M values and {} F values (even and odd lists equal in length: {}); {STEPS} steps, worst \
         {} F slots / {} M values of the owned patches differ from the whole level (must be 0); range record \
         {flags}",
        parts[0].n_owned,
        parts[0].is_copy.len() - parts[0].n_owned,
        border0.len(),
        parts[1].n_owned,
        parts[1].is_copy.len() - parts[1].n_owned,
        border1.len(),
        to_gpu.m_src.len(),
        to_gpu.even_f_src.len(),
        to_gpu.even_f_src.len() == to_gpu.odd_f_src.len()
            && to_cpu.even_f_src.len() == to_cpu.odd_f_src.len(),
        worst.0,
        worst.1
    );
    assert_eq!(flags, 0);
}

#[test]
fn one_level_on_cpu_and_gpu_equals_the_whole_level() {
    if !gpu_ready() {
        return;
    }
    for (name, storage, arithmetic) in CASES {
        for cut in ["slab", "checkerboard"] {
            split_against_whole(name, storage, arithmetic, cut);
        }
    }
}
