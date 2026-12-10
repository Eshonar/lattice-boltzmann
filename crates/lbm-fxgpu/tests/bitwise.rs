//! The C++ kernel on the CPU and on the GPU against the Rust reference of `lbm-fxexp`
//! (`docs/spec/fixedpoint.md` section 12, checks 1 and 6): the stored values, the
//! macroscopic buffer and the range record must agree bit for bit after several steps, in a
//! box with walls, moving walls, inactive cells, missing neighbour patches, body force, the
//! subgrid model and blending.

use lbm_core::{FLAG_FLUID, FLAG_INACTIVE, PATCH_CELLS, Q};
use lbm_fxexp::intbox::IntBox;
use lbm_fxexp::intk::{IntKernel, Recip, kick_of, range, to_fix};
use lbm_fxgpu::{Consts, CpuFx, FxBox, GpuFx, Mode};
use lbm_kernels::{AxisBc, Storage, UniformBox, gpu_count};
use lbm_ref::fx::take_overflow;
use lbm_ref::{Dd, Lattice, Params, Real, equilibrium};

const NP: [usize; 3] = [3, 2, 2];
const STEPS: usize = 16;

/// One setup of the comparison.
#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    s: u32,
    w: u32,
    nu: f64,
    sigma: (i64, i64),
    c_wale: f64,
    omega2: Option<f64>,
    accel: [f64; 3],
    /// Walls at both ends of z (the upper one moving), a moving block, inactive cells and
    /// fluid cells next to missing patches; otherwise a periodic box of fluid.
    geometry: bool,
}

const PLAIN: Case = Case {
    name: "periodic",
    s: 60,
    w: 60,
    nu: 1.0 / 1024.0,
    sigma: (63, 64),
    c_wale: 0.0,
    omega2: None,
    accel: [0.0; 3],
    geometry: false,
};

const FULL: Case = Case {
    name: "walls, force, WALE, blending",
    c_wale: 0.325,
    accel: [3e-5, -1e-5, 2e-5],
    geometry: true,
    ..PLAIN
};

fn params(case: &Case) -> Params<Dd> {
    Params {
        nu: Dd::from_f64(case.nu),
        bulk_ratio: Dd::from_ratio(5, 8),
        omega2: case.omega2.map(Dd::from_f64),
        sigma: Dd::from_ratio(case.sigma.0, case.sigma.1),
        c_wale: Dd::from_f64(case.c_wale),
        galilean_correction: true,
        fd_defect: true,
        momentum_closure: false,
        rest_from_sum: false,
        post_correction: true,
    }
}

/// A flow at Mach 0.09 with density and velocity waves, rounded to `s` fractional bits.
fn initial_cell(x: [usize; 3], n: [usize; 3], s: u32) -> [i64; Q] {
    let phase = |a: usize| 2.0 * std::f64::consts::PI * x[a] as f64 / n[a] as f64;
    let (px, py, pz) = (phase(0), phase(1), phase(2));
    let rho = 1.0 + 0.01 * px.sin() * py.cos() + 0.004 * pz.sin();
    let u = [
        0.040 + 0.010 * py.sin() * pz.cos(),
        -0.025 + 0.008 * pz.sin() * px.cos(),
        0.015 + 0.006 * px.sin() * py.sin(),
    ];
    let lat = Lattice::<Dd>::new();
    let df = equilibrium(&lat, Dd::from_f64(rho), &u.map(Dd::from_f64));
    df.map(|v| v.scale2(s as i32).round_to_i64().unwrap())
}

/// The flag of the cell at `x` in the box with geometry, given the flag `wall` that the
/// walls of the z axis give it.
fn geometry_flag(x: [usize; 3], wall: u8) -> u8 {
    let block = (5..7).contains(&x[0]) && (2..5).contains(&x[1]) && (3..5).contains(&x[2]);
    match x {
        // a moving block with a step
        _ if block => 3,
        [7, 3, 4] => 3,
        [10, 6, 3] | [10, 6, 4] | [1, 1, 5] => FLAG_INACTIVE,
        // holes in the walls: fluid and inactive cells next to patches that do not exist
        [2..=3, 5..=6, 0] | [0, 0, 7] => FLAG_FLUID,
        [8, 1, 0] => FLAG_INACTIVE,
        _ => wall,
    }
}

/// The three implementations of one case at the same initial state.
struct Setup {
    grid: UniformBox,
    kernel: IntKernel,
    consts: Consts,
    /// The body force of every step (small format).
    accel: [i64; 3],
    fx: FxBox,
    reference: IntBox,
}

fn build(case: &Case) -> Setup {
    let walls = AxisBc::Walls { lo: 0, hi: 1 };
    let bc = if case.geometry {
        [AxisBc::Periodic, AxisBc::Periodic, walls]
    } else {
        [AxisBc::Periodic; 3]
    };
    let grid = UniformBox::new(NP, bc, true).unwrap();
    let kernel = IntKernel::new(&params(case), case.s, case.w, Recip::Series).unwrap();
    let fix = |v: f64| to_fix(v, case.s).unwrap();
    let accel = case.accel.map(fix);
    let consts = Consts::new(&kernel).unwrap();

    let level = grid.build(Storage::Fp64, vec![[0.0; 3]; 2]).unwrap();
    let mut fx = FxBox::from_level(&level).unwrap();
    let n = grid.n_cells();
    let mut reference = IntBox::new(n, [true, true, !case.geometry]).unwrap();
    reference.set_accel(accel);
    if case.geometry {
        // wall velocities on a coarse binary grid, where the products of the wall term tie,
        // and off it
        let moving = [fix(1.0 / 16.0), fix(-1.0 / 32.0), 0];
        let block = [fix(0.02), fix(-0.01), fix(0.015)];
        assert_eq!(reference.add_wall(moving).unwrap(), 2);
        assert_eq!(reference.add_wall(block).unwrap(), 3);
        fx.set_wall_velocity(2, moving).unwrap();
        fx.set_wall_velocity(3, block).unwrap();
    }
    for p in 0..grid.n_patches() {
        for c in 0..PATCH_CELLS {
            let x = grid.position(p, c);
            let i = reference.index(x);
            if case.geometry {
                let flag = geometry_flag(x, fx.flag(p, c));
                fx.set_flag(p, c, flag);
                reference.set_flag(i, flag).unwrap();
            }
            if fx.flag(p, c) == FLAG_FLUID {
                let df = initial_cell(x, n, case.s);
                fx.set_cell(p, c, &df);
                reference.set_cell(i, &df);
            }
        }
    }
    Setup {
        grid,
        kernel,
        consts,
        accel,
        fx,
        reference,
    }
}

/// Number of stored values and of macroscopic values of `fx` that differ from the reference.
fn differences(grid: &UniformBox, fx: &FxBox, reference: &IntBox) -> (usize, usize) {
    let (mut df, mut dm) = (0, 0);
    for p in 0..grid.n_patches() {
        for c in 0..PATCH_CELLS {
            let i = reference.index(grid.position(p, c));
            let cell = fx.cell(p, c);
            df += (0..Q).filter(|&q| cell[q] != reference.cell(i)[q]).count();
            let mac = fx.macro_at(p, c);
            dm += (0..4)
                .filter(|&k| mac[k] != reference.macro_at(i)[k])
                .count();
        }
    }
    (df, dm)
}

/// Runs `steps` steps and one more macroscopic pass (so that M belongs to the final state)
/// with the Rust reference, the C++ kernel on 1 and 5 threads, and the GPU when there is
/// one. Returns the range records in that order and checks that F and M agree.
fn compare(case: &Case, setup: Setup, consts: &Consts, steps: usize, have_gpu: bool) -> Vec<u32> {
    let Setup {
        grid,
        kernel,
        accel,
        fx: start,
        mut reference,
        ..
    } = setup;
    // the constants of step n (and of the macroscopic pass after `steps` steps): the kick of
    // the force of the step before, none before the first
    let at = |n: usize| {
        let prev = if n == 0 { [0; 3] } else { accel };
        consts.with_kick(kick_of(&prev, &accel))
    };
    for _ in 0..steps {
        reference.step(&kernel);
    }
    reference.macro_pass(&kernel);
    let mut records = vec![u32::from(reference.range())];
    let values = reference.cells() * Q;
    let label = format!("{} (s={} w={})", case.name, case.s, case.w);

    for threads in [1, 5] {
        let mut fx = start.clone();
        let cpu = CpuFx::new(threads).unwrap();
        for n in 0..steps {
            cpu.step(&mut fx, &at(n)).unwrap();
        }
        cpu.macro_pass(&mut fx, &at(steps)).unwrap();
        let (df, dm) = differences(&grid, &fx, &reference);
        println!(
            "{label}: C++ CPU, {threads} thread(s), {steps} steps: {df} of {values} stored \
             values and {dm} macroscopic values differ from Rust (must be 0); range record {} \
             (Rust {})",
            fx.range(),
            records[0]
        );
        assert_eq!((df, dm), (0, 0), "{label}");
        records.push(fx.range());
    }

    if have_gpu {
        let mut gpu = GpuFx::new(0, &start).unwrap();
        for n in 0..steps {
            gpu.step(&at(n)).unwrap();
        }
        gpu.macro_pass(&at(steps)).unwrap();
        let mut fx = start.clone();
        gpu.download(&mut fx).unwrap();
        let record = gpu.range(true).unwrap();
        let (df, dm) = differences(&grid, &fx, &reference);
        println!(
            "{label}: GPU, {steps} steps: {df} of {values} stored values and {dm} macroscopic \
             values differ from Rust (must be 0); range record {record} (Rust {})",
            records[0]
        );
        assert_eq!((df, dm), (0, 0), "{label}");
        assert_eq!(gpu.range(false).unwrap(), 0, "the record was not cleared");
        records.push(record);
    }
    records
}

fn have_gpu() -> bool {
    let found = gpu_count().unwrap() > 0;
    if !found {
        println!("no CUDA device: the GPU build is not compared");
    }
    found
}

#[test]
fn cpu_and_gpu_builds_give_the_bits_of_the_rust_reference() {
    let gpu = have_gpu();
    let cases = [
        PLAIN,
        Case {
            name: "periodic",
            s: 63,
            ..PLAIN
        },
        Case {
            name: "periodic",
            s: 56,
            w: 60,
            ..PLAIN
        },
        Case {
            name: "periodic, no blending",
            sigma: (1, 1),
            ..PLAIN
        },
        Case {
            name: "periodic, force, WALE, blending",
            geometry: false,
            ..FULL
        },
        FULL,
        Case {
            name: "walls, force, WALE, no blending",
            sigma: (1, 1),
            ..FULL
        },
        Case {
            name: "walls, force, blending only (sigma 0)",
            sigma: (0, 1),
            c_wale: 0.0,
            ..FULL
        },
        Case {
            name: "walls, force, WALE, omega2 given",
            omega2: Some(1.0),
            ..FULL
        },
        Case {
            name: "walls, force, WALE, blending, thick fluid",
            nu: 0.11,
            ..FULL
        },
        Case {
            name: "walls, force, WALE, blending",
            s: 56,
            w: 60,
            ..FULL
        },
    ];
    for case in &cases {
        let setup = build(case);
        if case.s == 60 && case.w == 60 {
            setup.reference.check_inputs(&setup.kernel).unwrap();
        }
        let consts = setup.consts;
        let records = compare(case, setup, &consts, STEPS, gpu);
        assert!(!take_overflow(), "{}: the reference overflowed", case.name);
        assert!(
            records.iter().all(|&r| r == 0),
            "{}: range records {records:?}",
            case.name
        );
    }
}

#[test]
fn the_results_do_not_depend_on_the_range_checks() {
    let gpu = have_gpu();
    let setup = build(&FULL);
    let consts = setup.consts.with_range_checks(false);
    let records = compare(&FULL, setup, &consts, STEPS, gpu);
    println!("without range checks: records {records:?} (the first is the Rust reference)");
    assert!(records.iter().all(|&r| r == 0));
    assert!(!take_overflow());
}

/// Makes one fluid cell of the full box leave the range in one way and returns the records
/// of the Rust reference, the CPU (1 and 5 threads) and the GPU after `steps` steps.
fn records_of(case: &Case, steps: usize, gpu: bool, spoil: impl Fn(&mut [i64; Q])) -> Vec<u32> {
    let mut setup = build(case);
    let target = [4, 4, 2];
    for p in 0..setup.grid.n_patches() {
        for c in 0..PATCH_CELLS {
            if setup.grid.position(p, c) == target {
                let mut cell = setup.fx.cell(p, c);
                spoil(&mut cell);
                setup.fx.set_cell(p, c, &cell);
                let i = setup.reference.index(target);
                setup.reference.set_cell(i, &cell);
            }
        }
    }
    let consts = setup.consts;
    let records = compare(case, setup, &consts, steps, gpu);
    // the reference may have wrapped in the cell that left the range
    take_overflow();
    records
}

#[test]
fn every_implementation_records_what_left_the_range() {
    let gpu = have_gpu();
    let fix = |v: f64| to_fix(v, 60).unwrap();
    let all = |records: &[u32], bit: u8| records.iter().all(|&r| r & u32::from(bit) != 0);

    // R1: stored values inside their limits whose sum exceeds 5/8
    let dense = records_of(&FULL, 1, gpu, |cell| {
        *cell = [0; Q];
        cell[13] = fix(0.40);
        for q in [4, 10, 12, 14, 16, 22] {
            cell[q] = fix(0.05);
        }
    });
    // R2: a momentum of 0.8 along x at density 1
    let fast = records_of(&FULL, 1, gpu, |cell| {
        *cell = [0; Q];
        cell[14] = fix(0.2);
        cell[12] = fix(-0.2);
        for q in [5, 11, 17, 23] {
            cell[q] = fix(0.05);
        }
        for q in [3, 9, 15, 21] {
            cell[q] = fix(-0.05);
        }
    });
    // R3: a shear stress of 0.28 from the four edge directions of the xy plane
    let stressed = records_of(&FULL, 1, gpu, |cell| {
        *cell = [0; Q];
        cell[17] = fix(0.07);
        cell[9] = fix(0.07);
        cell[15] = fix(-0.07);
        cell[11] = fix(-0.07);
    });
    // R4: a viscosity just below the limit and a neighbour fast enough for the subgrid
    // viscosity to lift it above the limit
    let thick = Case { nu: 0.1249, ..FULL };
    let viscous = records_of(&thick, 1, gpu, |cell| {
        *cell = [0; Q];
        cell[16] = fix(0.11);
        cell[10] = fix(-0.11);
    });
    // R5: density and velocity inside the range whose equilibrium has corner values above
    // 1/32 (the host check of the initial values is bypassed here)
    let large = records_of(&FULL, 1, gpu, |cell| {
        let lat = Lattice::<Dd>::new();
        let df = equilibrium(&lat, Dd::from_f64(1.45), &[Dd::from_f64(0.3); 3]);
        *cell = df.map(|v| v.scale2(60).round_to_i64().unwrap());
    });
    // a step later the record still holds the bit
    let kept = records_of(&FULL, 3, gpu, |cell| {
        *cell = [0; Q];
        cell[13] = fix(0.40);
        for q in [4, 10, 12, 14, 16, 22] {
            cell[q] = fix(0.05);
        }
    });
    println!(
        "range records [Rust, CPU 1 thread, CPU 5 threads, GPU] of a box with one cell out of \
         range:\n  R1 (drho 0.70): {dense:?}\n  R2 (u 0.8): {fast:?}\n  R3 (N_xy 0.28): \
         {stressed:?}\n  R4 (nu 0.1249 + WALE next to a fast cell): {viscous:?}\n  R5 \
         (equilibrium of drho 0.45 and u 0.3 on the diagonal): {large:?}\n  R1 after 3 steps: \
         {kept:?}"
    );
    assert!(all(&dense, range::DENSITY));
    assert!(all(&fast, range::VELOCITY));
    assert!(all(&stressed, range::STRESS));
    assert!(all(&viscous, range::VISCOSITY));
    assert!(all(&large, range::STORED));
    assert!(all(&kept, range::DENSITY));
    // the implementations compute a cell out of range in the same way, so the whole records
    // agree
    for records in [&dense, &fast, &stressed, &viscous, &large, &kept] {
        assert!(records.iter().all(|&r| r == records[0]), "{records:?}");
    }
}

/// Without the collision the step only moves values: after as many steps as the box is long
/// in every direction (a common multiple of the three lengths) each value is back.
#[test]
fn stream_only_mode_moves_the_values_around_the_box() {
    let setup = build(&PLAIN);
    let consts = setup.consts.with_mode(Mode::StreamOnly);
    let start = setup.fx;
    let period = 24; // box of 12 x 8 x 8 cells
    let cpu = CpuFx::new(3).unwrap();
    let mut fx = start.clone();
    for _ in 0..period {
        cpu.step(&mut fx, &consts).unwrap();
    }
    assert_eq!(fx.f_src(), start.f_src());
    if gpu_count().unwrap() > 0 {
        let mut gpu = GpuFx::new(0, &start).unwrap();
        for _ in 0..period {
            gpu.step(&consts).unwrap();
        }
        let mut back = start.clone();
        back.f_src_mut().fill(0);
        gpu.download(&mut back).unwrap();
        assert_eq!(back.f_src(), start.f_src());
    }
    println!(
        "stream-only: every stored value returned after {period} steps on the CPU and the GPU"
    );
}
