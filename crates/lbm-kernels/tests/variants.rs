//! The compiled copies of phase (b) (`Kernels`): every choice gives the bits of the generic
//! copy on the CPU and the GPU, in fp64 and in integers, on a box with interior patches,
//! walls, a moving obstacle, missing neighbours and inactive cells; and the interior test
//! of the library against a direct count.

mod common;

use common::count_diff;
use lbm_core::{FLAG_FLUID, FLAG_INACTIVE, NBR, PATCH_CELLS, cell_index, nbr_index};
use lbm_kernels::{
    Arithmetic, AxisBc, Buffer, CpuStepper, GpuLayout, GpuLevel, HostLevel, Kernels, Params,
    PatchList, RangeCheck, Storage, UniformBox,
};

/// Patches of the box: 20 x 16 x 20 cells.
const NP: [usize; 3] = [5, 4, 5];
const STEPS: usize = 4;

/// The box: periodic in x, walls in y (the upper one moving) and z, a moving ball and a
/// block of inactive cells, at rest plus a smooth flow.
fn build_case(storage: Storage) -> (UniformBox, HostLevel) {
    let grid = UniformBox::new(
        NP,
        [
            AxisBc::Periodic,
            AxisBc::Walls { lo: 0, hi: 1 },
            AxisBc::Walls { lo: 0, hi: 0 },
        ],
        true,
    )
    .unwrap();
    let wall_u = vec![[0.0; 3], [0.04, 0.0, 0.01], [0.0, 0.02, -0.01]];
    let mut level = grid.build(storage, wall_u).unwrap();
    let n = grid.n_cells();
    for x in 0..n[0] {
        for y in 1..n[1] - 1 {
            for z in 1..n[2] - 1 {
                let (p, c) = grid.locate([x, y, z]);
                let r2 =
                    (x as f64 - 6.5).powi(2) + (y as f64 - 7.5).powi(2) + (z as f64 - 12.5).powi(2);
                if r2 < 2.7 * 2.7 {
                    level.flags_mut()[p * PATCH_CELLS + c] = 3; // the ball, wall row 2
                } else if (14..16).contains(&x) && (9..11).contains(&y) && (5..7).contains(&z) {
                    level.flags_mut()[p * PATCH_CELLS + c] = FLAG_INACTIVE;
                }
            }
        }
    }
    level.validate().unwrap();
    let tau = std::f64::consts::TAU;
    grid.init_equilibrium(&mut level, |x| {
        let (fx, fy, fz) = (x[0] as f64 / 20.0, x[1] as f64 / 16.0, x[2] as f64 / 20.0);
        let rho = 1.0 + 0.01 * (tau * fx + 0.3).sin() * (tau * fz).cos();
        let u = [
            0.03 * (tau * fy).sin() * (tau * fz).cos(),
            0.02 * (tau * fx).cos(),
            0.025 * (tau * (fx + fz)).sin(),
        ];
        (rho, u)
    })
    .unwrap();
    (grid, level)
}

/// Parameter sets reaching every gradient variant: none, gradients without and with the
/// blend, WALE with and without the blend, body force, given bulk rate.
fn param_sets() -> Vec<(&'static str, Params)> {
    let nu = 2e-3;
    let rz = 0.6;
    vec![
        ("cumulant", Params::without_gradient(nu, rz)),
        (
            "gradient, no blend",
            Params {
                use_grad: Some(true),
                ..Params::without_gradient(nu, rz)
            },
        ),
        (
            "blend",
            Params {
                c_wale: 0.0,
                ..Params::new(nu, rz)
            },
        ),
        ("blend + WALE", Params::new(nu, rz)),
        (
            "WALE, force, omega2",
            Params {
                sigma: 1.0,
                force: lbm_kernels::force::ForceStep::uniform(
                    [1e-5, -2e-5, 0.5e-5],
                    [1e-5, -2e-5, 0.5e-5],
                ),
                omega2: Some(1.2),
                ..Params::new(nu, rz)
            },
        ),
    ]
}

#[derive(Clone, Copy, Debug)]
enum Split {
    /// One call per phase.
    Whole,
    /// Two ranges per phase, split at a patch that is not a multiple of four.
    Ranges,
    /// Two patch lists per phase.
    Lists,
}

#[derive(Clone, Copy, Debug)]
enum Run {
    Cpu {
        threads: usize,
        kernels: Kernels,
        split: Split,
    },
    Gpu {
        layout: GpuLayout,
        kernels: Kernels,
        split: Split,
    },
}

/// The reference first.
const RUNS: &[Run] = &[
    Run::Cpu {
        threads: 1,
        kernels: Kernels::Generic,
        split: Split::Whole,
    },
    Run::Cpu {
        threads: 1,
        kernels: Kernels::Specialised,
        split: Split::Whole,
    },
    Run::Cpu {
        threads: 1,
        kernels: Kernels::SubgridPass,
        split: Split::Whole,
    },
    Run::Cpu {
        threads: 3,
        kernels: Kernels::Specialised,
        split: Split::Ranges,
    },
    Run::Cpu {
        threads: 3,
        kernels: Kernels::SubgridPass,
        split: Split::Lists,
    },
    Run::Gpu {
        layout: GpuLayout::PatchPerBlock,
        kernels: Kernels::Generic,
        split: Split::Whole,
    },
    Run::Gpu {
        layout: GpuLayout::PatchPerBlock,
        kernels: Kernels::Specialised,
        split: Split::Whole,
    },
    Run::Gpu {
        layout: GpuLayout::PatchPerBlock,
        kernels: Kernels::SubgridPass,
        split: Split::Whole,
    },
    Run::Gpu {
        layout: GpuLayout::FourPatchesPerBlock,
        kernels: Kernels::Specialised,
        split: Split::Ranges,
    },
    Run::Gpu {
        layout: GpuLayout::FourPatchesPerBlock,
        kernels: Kernels::SubgridPass,
        split: Split::Lists,
    },
    Run::Gpu {
        layout: GpuLayout::PatchPerBlock,
        kernels: Kernels::Shared,
        split: Split::Whole,
    },
    Run::Gpu {
        layout: GpuLayout::PatchPerBlock,
        kernels: Kernels::Shared,
        split: Split::Lists,
    },
    Run::Gpu {
        layout: GpuLayout::FourPatchesPerBlock,
        kernels: Kernels::Shared,
        split: Split::Ranges,
    },
    Run::Gpu {
        layout: GpuLayout::WarpPerPatch,
        kernels: Kernels::Specialised,
        split: Split::Whole,
    },
    Run::Gpu {
        layout: GpuLayout::FourWarpsPerBlock,
        kernels: Kernels::SubgridPass,
        split: Split::Lists,
    },
];

fn split_lists(n: usize) -> (PatchList, PatchList) {
    let a = PatchList::new((0..n as u64).filter(|p| p % 3 == 1).collect()).unwrap();
    let b = a.complement(n).unwrap();
    (a, b)
}

/// F_src after STEPS steps from `start`, and the range record.
fn run(start: &HostLevel, params: &Params, run: Run) -> (Vec<u64>, u32) {
    let mut level = start.clone();
    let n = level.n_patches();
    let k = n / 3 + 1;
    let (la, lb) = split_lists(n);
    match run {
        Run::Cpu {
            threads,
            kernels,
            split,
        } => {
            let mut cpu = CpuStepper::new(threads).unwrap();
            cpu.set_kernels(kernels);
            for _ in 0..STEPS {
                match split {
                    Split::Whole => cpu.step(&mut level, params).unwrap(),
                    Split::Ranges => {
                        cpu.macro_range(&mut level, params, 0..k).unwrap();
                        cpu.macro_range(&mut level, params, k..n).unwrap();
                        cpu.collide_push_range(&mut level, params, k..n).unwrap();
                        cpu.collide_push_range(&mut level, params, 0..k).unwrap();
                        level.swap();
                    }
                    Split::Lists => {
                        cpu.macro_list(&mut level, params, &la).unwrap();
                        cpu.macro_list(&mut level, params, &lb).unwrap();
                        cpu.collide_push_list(&mut level, params, &lb).unwrap();
                        cpu.collide_push_list(&mut level, params, &la).unwrap();
                        level.swap();
                    }
                }
            }
            (level.f_src_bits().to_vec(), level.range_flags())
        }
        Run::Gpu {
            layout,
            kernels,
            split,
        } => {
            let mut gpu = GpuLevel::from_host(0, &mut level).unwrap();
            gpu.set_layout(layout).unwrap();
            gpu.set_kernels(kernels).unwrap();
            let ga = gpu.create_patch_list(&la).unwrap();
            let gb = gpu.create_patch_list(&lb).unwrap();
            for _ in 0..STEPS {
                match split {
                    Split::Whole => gpu.step(params).unwrap(),
                    Split::Ranges => {
                        gpu.macro_range(params, 0..k).unwrap();
                        gpu.macro_range(params, k..n).unwrap();
                        gpu.collide_push_range(params, k..n).unwrap();
                        gpu.collide_push_range(params, 0..k).unwrap();
                        gpu.swap().unwrap();
                    }
                    Split::Lists => {
                        gpu.macro_list(params, &ga).unwrap();
                        gpu.macro_list(params, &gb).unwrap();
                        gpu.collide_push_list(params, &gb).unwrap();
                        gpu.collide_push_list(params, &ga).unwrap();
                        gpu.swap().unwrap();
                    }
                }
            }
            gpu.download_f(&mut level, 0..n).unwrap();
            let flags = gpu.range_flags().unwrap();
            (level.f_src_bits().to_vec(), flags)
        }
    }
}

/// Runs every entry of RUNS for every parameter set and compares with the first.
fn check_all(storage: Storage, arithmetic: Arithmetic) {
    let (_, start) = build_case(storage);
    for (name, base) in param_sets() {
        let params = Params { arithmetic, ..base };
        let (reference, ref_flags) = run(&start, &params, RUNS[0]);
        assert_ne!(reference, start.f_src_bits(), "{name}: nothing happened");
        for r in &RUNS[1..] {
            let (out, flags) = run(&start, &params, *r);
            let (n_diff, first) = count_diff(&out, &reference);
            assert_eq!(
                n_diff, 0,
                "{arithmetic:?}, {name}, {r:?}: {n_diff} slots differ from the generic CPU copy, \
                 first at {first:?}"
            );
            assert_eq!(
                flags, ref_flags,
                "{arithmetic:?}, {name}, {r:?}: range record"
            );
        }
        println!("{arithmetic:?}, {name}: {} runs agree", RUNS.len());
    }
}

#[test]
fn every_copy_gives_the_generic_bits_in_fp64() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    check_all(Storage::Fp64, Arithmetic::Fp64);
    // fixed-point slots with fp64 arithmetic: only the generic copy exists
    check_all(Storage::Fx64 { frac: 40 }, Arithmetic::Fp64);
}

#[test]
fn every_copy_gives_the_generic_bits_in_integers() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    for check in [RangeCheck::Off, RangeCheck::On, RangeCheck::Full] {
        check_all(
            Storage::Fx64 { frac: 60 },
            Arithmetic::Int64 {
                unit_bits: 60,
                check,
            },
        );
    }
}

/// The interior test written out: all 26 neighbours exist and the 6^3 block is fluid.
fn interior_direct(level: &HostLevel) -> Vec<u8> {
    let (flags, nbr) = (level.flags(), level.nbr());
    (0..level.n_patches())
        .map(|p| {
            let nb = &nbr[p * NBR..(p + 1) * NBR];
            if nb.iter().any(|&q| q < 0) {
                return 0;
            }
            for z in -1..=4i32 {
                for y in -1..=4i32 {
                    for x in -1..=4i32 {
                        let q = nb[nbr_index(x.div_euclid(4), y.div_euclid(4), z.div_euclid(4))];
                        let c = cell_index(
                            x.rem_euclid(4) as usize,
                            y.rem_euclid(4) as usize,
                            z.rem_euclid(4) as usize,
                        );
                        if flags[q as usize * PATCH_CELLS + c] != FLAG_FLUID {
                            return 0;
                        }
                    }
                }
            }
            1
        })
        .collect()
}

#[test]
fn interior_mask_matches_a_direct_count() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let (_, mut level) = build_case(Storage::Fp64);
    let direct = interior_direct(&level);
    let host = level.interior_mask().unwrap().to_vec();
    assert_eq!(host, direct);
    let mut gpu = GpuLevel::from_host(0, &mut level).unwrap();
    assert_eq!(gpu.interior_mask().unwrap(), direct);
    let inner = direct.iter().filter(|&&v| v != 0).count();
    println!(
        "{inner} of {} patches interior ({:.0} %)",
        direct.len(),
        100.0 * inner as f64 / direct.len() as f64
    );
    assert!(inner > 0 && inner < direct.len());
}

/// After the flags change, the device must not run a patch that became non-interior in the
/// interior copy: the stale mask would ignore the new solid cell.
#[test]
fn interior_mask_follows_flag_uploads() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let (grid, start) = build_case(Storage::Fp64);
    let params = Params::new(2e-3, 0.6);
    let before = interior_direct(&start);
    // a cell in the layer around an interior patch: that patch, not its own, changes
    let p = (0..start.n_patches()).find(|&p| before[p] != 0).unwrap();
    let corner = grid.position(p, cell_index(0, 0, 0));
    let nx = grid.n_cells()[0];
    let x = [(corner[0] + nx - 1) % nx, corner[1] + 1, corner[2] + 2];
    let (q, c) = grid.locate(x);
    assert_ne!(q, p);

    let mut results = Vec::new();
    for kernels in [
        Kernels::Generic,
        Kernels::Specialised,
        Kernels::SubgridPass,
        Kernels::Shared,
    ] {
        let mut level = start.clone();
        let mut gpu = GpuLevel::from_host(0, &mut level).unwrap();
        gpu.set_kernels(kernels).unwrap();
        gpu.step(&params).unwrap();
        gpu.step(&params).unwrap();
        level.flags_mut()[q * PATCH_CELLS + c] = 1;
        let after = interior_direct(&level);
        assert_eq!(before[p], 1);
        assert_eq!(after[p], 0);
        assert_eq!(level.interior_mask().unwrap(), &after[..]);
        gpu.upload(Buffer::Flags, 0, level.flags()).unwrap();
        assert_eq!(gpu.interior_mask().unwrap(), after);
        gpu.step(&params).unwrap();
        gpu.step(&params).unwrap();
        gpu.download_f(&mut level, 0..start.n_patches()).unwrap();
        results.push(level.f_src_bits().to_vec());
    }
    for (i, r) in results.iter().enumerate().skip(1) {
        let (n_diff, first) = count_diff(r, &results[0]);
        assert_eq!(
            n_diff, 0,
            "copy {i}: {n_diff} slots differ, first at {first:?}"
        );
    }
}
