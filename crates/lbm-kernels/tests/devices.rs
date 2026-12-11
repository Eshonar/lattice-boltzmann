//! The same level stepped in different ways must give the same bits: one CPU thread against
//! many, CPU against GPU in every thread-block layout (fp64 and fx64 store-only), patches in
//! a different order, a step run over sub-ranges of patches, and one level split between
//! the GPU and the CPU. The case has moving walls on two axes, a body force, the gradient
//! blend and WALE.

mod common;

use common::{SplitMix64, count_diff};
use lbm_core::PATCH_CELLS;
use lbm_kernels::{
    AxisBc, Buffer, CpuStepper, GpuLayout, GpuLevel, HostLevel, NbrIx, Params, PinnedBuf, Storage,
    UniformBox, gpu_fmad_enabled,
};

const NP: [usize; 3] = [6, 4, 3];
const STEPS: usize = 40;

fn case_params() -> Params {
    let mut p = Params::new(0.003, 0.6);
    p.sigma = 0.9;
    // a uniform force that differs from the one of the step before (`docs/spec/force.md` 2.1)
    p.force = lbm_kernels::force::ForceStep::uniform([1e-5, -2e-6, 3e-6], [2e-6, 1e-6, -4e-6]);
    p
}

/// A 24 x 16 x 12 box: periodic along x, moving walls on y and z, started from a smooth
/// flow with cell-scale noise that depends only on the cell's position.
fn build_case(storage: Storage, morton: bool) -> (UniformBox, HostLevel) {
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
    let grid = UniformBox::new(NP, bc, morton).unwrap();
    let mut level = grid.build(storage, wall_u).unwrap();
    let n = grid.n_cells();
    grid.init_equilibrium(&mut level, |x| {
        let mut rng = SplitMix64((x[0] + n[0] * (x[1] + n[1] * x[2])) as u64 ^ 0x5EED);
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
    (grid, level)
}

fn run_cpu(level: &mut HostLevel, threads: usize, steps: usize) {
    let stepper = CpuStepper::new(threads).unwrap();
    let params = case_params();
    for _ in 0..steps {
        stepper.step(level, &params).unwrap();
    }
}

fn all_finite(level: &HostLevel) -> bool {
    (0..level.n_patches()).all(|p| {
        (0..PATCH_CELLS).all(|c| {
            level
                .cell_df(p, c)
                .iter()
                .all(|v| v.is_finite() && v.abs() < 1.0)
        })
    })
}

fn m_bits(level: &HostLevel) -> Vec<u64> {
    common::bits_of(level.m())
}

#[test]
fn multithreaded_cpu_equals_single_thread() {
    for storage in [Storage::Fp64, Storage::Fx64 { frac: 60 }] {
        let (_, mut reference) = build_case(storage, true);
        run_cpu(&mut reference, 1, STEPS);
        assert!(all_finite(&reference), "the test case blew up");
        for threads in [2usize, 5, 16, 64] {
            let (_, mut level) = build_case(storage, true);
            run_cpu(&mut level, threads, STEPS);
            let (df, _) = count_diff(reference.f_src_bits(), level.f_src_bits());
            let (dm, _) = count_diff(&m_bits(&reference), &m_bits(&level));
            println!(
                "{storage:?}: {threads:>2} threads vs 1 thread after {STEPS} steps: {df} of {} F slots and \
                 {dm} of {} M values differ (must be 0)",
                reference.f_src_bits().len(),
                level.m().len()
            );
            assert_eq!((df, dm), (0, 0));
        }
    }
}

#[test]
fn gpu_equals_cpu_in_every_layout() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let params = case_params();
    let fmad = gpu_fmad_enabled();
    for storage in [Storage::Fp64, Storage::Fx64 { frac: 60 }] {
        let (_, mut reference) = build_case(storage, true);
        run_cpu(&mut reference, 8, STEPS);
        assert!(all_finite(&reference), "the test case blew up");
        for layout in GpuLayout::ALL {
            let (_, mut host) = build_case(storage, true);
            let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
            gpu.set_layout(layout).unwrap();
            for _ in 0..STEPS {
                gpu.step(&params).unwrap();
            }
            let n = host.n_patches();
            gpu.download_f(&mut host, 0..n).unwrap();
            gpu.download_m(&mut host, 0..n).unwrap();
            let (df, first) = count_diff(reference.f_src_bits(), host.f_src_bits());
            let (dm, _) = count_diff(&m_bits(&reference), &m_bits(&host));
            if fmad {
                // LBM_FMAD=1 build: contraction changes the rounding, so compare values.
                let worst = (0..n)
                    .flat_map(|p| (0..PATCH_CELLS).map(move |c| (p, c)))
                    .map(|(p, c)| {
                        let (a, b) = (reference.cell_df(p, c), host.cell_df(p, c));
                        (0..27).map(|q| (a[q] - b[q]).abs()).fold(0.0, f64::max)
                    })
                    .fold(0.0, f64::max);
                println!(
                    "{storage:?} {layout:?}: GPU built with FMA contraction, {df} F slots differ, \
                     max |difference| = {worst:.2e} (tolerance 1e-9)"
                );
                assert!(worst < 1e-9);
            } else {
                println!(
                    "{storage:?} {layout:?}: GPU vs CPU after {STEPS} steps: {df} of {} F slots and {dm} of {} \
                     M values differ (must be 0)",
                    host.f_src_bits().len(),
                    host.m().len()
                );
                assert_eq!((df, dm), (0, 0), "first differing F slot: {first:?}");
            }
        }
    }
}

#[test]
fn fixed_point_storage_stays_close_to_fp64() {
    let (_, mut a) = build_case(Storage::Fp64, true);
    let (_, mut b) = build_case(Storage::Fx64 { frac: 60 }, true);
    run_cpu(&mut a, 8, STEPS);
    run_cpu(&mut b, 8, STEPS);
    let mut worst = 0.0f64;
    for p in 0..a.n_patches() {
        for c in 0..PATCH_CELLS {
            let (x, y) = (a.cell_df(p, c), b.cell_df(p, c));
            for q in 0..27 {
                worst = worst.max((x[q] - y[q]).abs());
            }
        }
    }
    // one slot is 2^-60 = 8.7e-19; the two runs differ by accumulated rounding only
    println!(
        "fx64 (frac 60) vs fp64 after {STEPS} steps: max |difference| = {worst:.2e} (tolerance 1e-13)"
    );
    assert!(worst < 1e-13);
}

#[test]
fn patch_order_does_not_change_the_result() {
    let (grid_a, mut a) = build_case(Storage::Fp64, true);
    let (grid_b, mut b) = build_case(Storage::Fp64, false);
    run_cpu(&mut a, 8, STEPS);
    run_cpu(&mut b, 8, STEPS);
    let n = grid_a.n_cells();
    let mut differing = 0usize;
    let mut moved = 0usize;
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let (pa, ca) = grid_a.locate([x, y, z]);
                let (pb, cb) = grid_b.locate([x, y, z]);
                moved += (pa != pb) as usize;
                let (fa, fb) = (a.cell_df(pa, ca), b.cell_df(pb, cb));
                differing += (0..27)
                    .filter(|&q| fa[q].to_bits() != fb[q].to_bits())
                    .count();
            }
        }
    }
    println!(
        "Morton vs lexicographic patch order after {STEPS} steps: {moved} cells sit in a different patch \
         index, {differing} F values differ (must be 0)"
    );
    assert!(moved > 0);
    assert_eq!(differing, 0);
}

#[test]
fn phases_on_patch_sub_ranges_equal_the_full_step() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let params = case_params();
    let stepper = CpuStepper::new(4).unwrap();
    let (_, mut reference) = build_case(Storage::Fp64, true);
    stepper.step(&mut reference, &params).unwrap();
    stepper.step(&mut reference, &params).unwrap();

    // CPU: three ranges, phase (b) in a different order than phase (a)
    let (_, mut level) = build_case(Storage::Fp64, true);
    let n = level.n_patches();
    let (a, b) = (n / 3, 2 * n / 3 + 1);
    for _ in 0..2 {
        for r in [b..n, 0..a, a..b] {
            stepper.macro_range(&mut level, &params, r).unwrap();
        }
        for r in [a..b, b..n, 0..a] {
            stepper.collide_push_range(&mut level, &params, r).unwrap();
        }
        level.swap();
    }
    let (df, _) = count_diff(reference.f_src_bits(), level.f_src_bits());
    println!(
        "CPU, step split into patch ranges 0..{a}, {a}..{b}, {b}..{n}: {df} F slots differ (must be 0)"
    );
    assert_eq!(df, 0);

    // GPU: the same ranges
    let (_, mut host) = build_case(Storage::Fp64, true);
    let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
    for _ in 0..2 {
        for r in [b..n, 0..a, a..b] {
            gpu.macro_range(&params, r).unwrap();
        }
        for r in [a..b, b..n, 0..a] {
            gpu.collide_push_range(&params, r).unwrap();
        }
        gpu.swap().unwrap();
    }
    gpu.download_f(&mut host, 0..n).unwrap();
    let (df, _) = count_diff(reference.f_src_bits(), host.f_src_bits());
    if gpu_fmad_enabled() {
        println!(
            "GPU built with FMA contraction: sub-range comparison against the CPU skipped ({df} slots differ)"
        );
    } else {
        println!(
            "GPU, step split into the same patch ranges: {df} F slots differ from the CPU step (must be 0)"
        );
        assert_eq!(df, 0);
    }

    // an empty range is accepted, a range past the end is rejected
    stepper.macro_range(&mut level, &params, 3..3).unwrap();
    assert!(
        stepper
            .collide_push_range(&mut level, &params, 0..n + 1)
            .is_err()
    );
    assert!(gpu.macro_range(&params, 0..n + 1).is_err());
}

/// A NaN bit pattern no computation produces, used to mark F_dst slots nobody wrote.
const UNWRITTEN: u64 = 0x7FF8_0BAD_0BAD_0001;

#[test]
fn one_level_split_between_gpu_and_cpu_equals_the_cpu_step() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    // The GPU owns patches 0..split, the CPU the rest; both hold buffers for the whole
    // level. Per step each device runs both phases on its own range. Between the phases the
    // devices exchange M; after phase (b) the slots each device pushed are merged. This test
    // moves whole buffers; a production exchange packs only the slots that cross the device
    // boundary and M of the patches next to it.
    if gpu_fmad_enabled() {
        println!("GPU built with FMA contraction: split-level bit comparison skipped");
        return;
    }
    let params = case_params();
    let stepper = CpuStepper::new(8).unwrap();
    let steps = 10;
    let (_, mut reference) = build_case(Storage::Fp64, true);
    for _ in 0..steps {
        stepper.step(&mut reference, &params).unwrap();
    }

    let (_, mut host) = build_case(Storage::Fp64, true);
    let n = host.n_patches();
    let split = 5 * n / 8;
    let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
    let per_patch = 27 * PATCH_CELLS;
    let mut from_gpu = vec![0u64; n * per_patch];
    let (mut crossing_to_cpu, mut crossing_to_gpu) = (0usize, 0usize);
    for _ in 0..steps {
        host.f_dst_bits_mut().fill(UNWRITTEN);
        gpu.upload(Buffer::FDst, 0, host.f_dst_bits()).unwrap();

        gpu.macro_range(&params, 0..split).unwrap();
        stepper.macro_range(&mut host, &params, split..n).unwrap();
        gpu.download_m(&mut host, 0..split).unwrap();
        let m_per_patch = 4 * PATCH_CELLS;
        gpu.upload(Buffer::M, split, &host.m()[split * m_per_patch..])
            .unwrap();

        gpu.collide_push_range(&params, 0..split).unwrap();
        stepper
            .collide_push_range(&mut host, &params, split..n)
            .unwrap();

        gpu.download(Buffer::FDst, 0, &mut from_gpu).unwrap();
        crossing_to_cpu = from_gpu[split * per_patch..]
            .iter()
            .filter(|&&v| v != UNWRITTEN)
            .count();
        crossing_to_gpu = host.f_dst_bits()[..split * per_patch]
            .iter()
            .filter(|&&v| v != UNWRITTEN)
            .count();
        for (slot, g) in host.f_dst_bits_mut().iter_mut().zip(&from_gpu) {
            if *g != UNWRITTEN {
                assert_eq!(*slot, UNWRITTEN, "a slot was written by both devices");
                *slot = *g;
            } else if *slot == UNWRITTEN {
                *slot = 0; // slot of a solid cell: nobody writes it
            }
        }
        gpu.upload(Buffer::FDst, 0, host.f_dst_bits()).unwrap();
        host.swap();
        gpu.swap().unwrap();
    }
    let (df, _) = count_diff(reference.f_src_bits(), host.f_src_bits());
    println!(
        "level of {n} patches split at {split} (GPU | CPU), {steps} steps: {df} F slots differ from the CPU-only \
         run (must be 0); per step {crossing_to_cpu} slots cross GPU -> CPU and {crossing_to_gpu} CPU -> GPU \
         ({:.1} % of the F slots)",
        100.0 * (crossing_to_cpu + crossing_to_gpu) as f64 / (n * per_patch) as f64
    );
    assert_eq!(df, 0);
    assert!(crossing_to_cpu > 0 && crossing_to_gpu > 0);
}

#[test]
fn partial_transfers_and_pinned_memory() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let (_, mut host) = build_case(Storage::Fp64, true);
    let n = host.n_patches();
    let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
    let per_patch = 27 * PATCH_CELLS;

    // device memory per cell (two F buffers, M, flags, neighbour table, the interior mask
    // of a byte per patch, wall table, and the word of the range record)
    let bytes = gpu.bytes().unwrap();
    let per_cell = bytes as f64 / (n * PATCH_CELLS) as f64;
    println!(
        "device memory of the level: {bytes} bytes for {n} patches = {per_cell:.1} bytes per cell"
    );
    assert_eq!(
        bytes as usize,
        n * (2 * per_patch * 8 + 4 * PATCH_CELLS * 8 + PATCH_CELLS + 27 * size_of::<NbrIx>() + 1)
            + 4 * 24
            + 4
    );

    // partial upload: change patches 7..11 on the host, upload only those, read all back
    let range = 7..11;
    for v in &mut host.f_src_bits_mut()[range.start * per_patch..range.end * per_patch] {
        *v = (f64::from_bits(*v) * 0.5).to_bits();
    }
    gpu.upload_f(&host, range.clone()).unwrap();
    let mut back = vec![0u64; n * per_patch];
    gpu.download(Buffer::FSrc, 0, &mut back).unwrap();
    assert_eq!(count_diff(&back, host.f_src_bits()).0, 0);

    // partial download into pinned memory without blocking, then sync
    let count = 5usize;
    let first = 9usize;
    let mut pinned = PinnedBuf::<u64>::new(0, count * per_patch).unwrap();
    assert!(pinned.iter().all(|&v| v == 0));
    // SAFETY: the pinned buffer holds `count` patches of F and is not touched before sync.
    unsafe {
        gpu.download_raw(
            Buffer::FSrc,
            first,
            count,
            pinned.as_mut_ptr().cast(),
            false,
        )
        .unwrap();
    }
    gpu.sync().unwrap();
    assert_eq!(
        count_diff(
            &pinned,
            &host.f_src_bits()[first * per_patch..(first + count) * per_patch]
        )
        .0,
        0
    );

    // non-blocking upload from pinned memory to another place, read back with a blocking copy
    for v in pinned.iter_mut() {
        *v ^= 1;
    }
    // SAFETY: as above.
    unsafe {
        gpu.upload_raw(Buffer::FSrc, 20, count, pinned.as_ptr().cast(), false)
            .unwrap();
    }
    gpu.sync().unwrap();
    let mut part = vec![0u64; count * per_patch];
    gpu.download(Buffer::FSrc, 20, &mut part).unwrap();
    assert_eq!(count_diff(&part, &pinned).0, 0);
    println!(
        "partial upload and download of patch ranges, blocking and through pinned memory: exact"
    );

    // wrong sizes, ranges and tables are rejected with a message
    let e = gpu
        .download(Buffer::FSrc, n - 1, &mut vec![0u64; 2 * per_patch])
        .unwrap_err();
    assert!(e.message.contains("do not fit"), "{}", e.message);
    assert!(gpu.upload(Buffer::FSrc, 0, &[0u64; 100]).is_err());
    assert!(
        gpu.upload(Buffer::M, 0, &vec![0u64; 4 * PATCH_CELLS])
            .is_err()
    );
    let bad_flags = vec![200u8; PATCH_CELLS]; // solid flag beyond the 4 wall rows
    assert!(gpu.upload(Buffer::Flags, 0, &bad_flags).is_err());
    let mut bad_nbr: Vec<NbrIx> = vec![-1; 27];
    bad_nbr[3] = n as NbrIx;
    assert!(gpu.upload(Buffer::Nbr, 0, &bad_nbr).is_err());
    assert!(GpuLevel::new(99, 4, 0, Storage::Fp64).is_err());
    assert!(GpuLevel::new(0, 0, 0, Storage::Fp64).is_err());
}

#[test]
fn timer_measures_queued_work() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let params = case_params();
    let (_, mut host) = build_case(Storage::Fp64, true);
    let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
    gpu.step(&params).unwrap();
    gpu.sync().unwrap();
    gpu.timer_start().unwrap();
    for _ in 0..20 {
        gpu.step(&params).unwrap();
    }
    let seconds = gpu.timer_stop().unwrap();
    let cells = (host.n_patches() * PATCH_CELLS * 20) as f64;
    println!(
        "GPU timer: 20 steps of {} cells took {:.3} ms on the device ({:.1} million cell updates per second)",
        host.n_patches() * PATCH_CELLS,
        seconds * 1e3,
        cells / seconds / 1e6
    );
    assert!(seconds > 0.0 && seconds < 5.0);
}
