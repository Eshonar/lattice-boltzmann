//! Determinism under the number of threads, and how fast the path from a source to the
//! populations is.

mod common;

use std::f64::consts::PI;
use std::time::Instant;

use common::Rng;
use lbm_init::{
    InitOptions, InterpOptions, Model, Source, SourceIndex, Target, initialize, initialize_with,
};

fn random_source(points: usize, seed: u64) -> Source {
    let mut rng = Rng(seed);
    let k = 2.0 * PI;
    let points: Vec<[f64; 3]> = (0..points)
        .map(|_| [rng.unit(), rng.unit(), rng.unit()])
        .collect();
    let mac: Vec<[f64; 4]> = points
        .iter()
        .map(|x| {
            let (sx, cx) = (k * x[0]).sin_cos();
            let (sy, cy) = (k * x[1]).sin_cos();
            let cz = (k * x[2]).cos();
            [
                1e-3 * cx * cy,
                0.05 + 0.02 * sx * cy * cz,
                -0.02 * cx * sy * cz,
                0.01 * sx,
            ]
        })
        .collect();
    Source::from_lattice(points, &mac)
}

fn options() -> InitOptions {
    InitOptions {
        interp: InterpOptions::default(),
        model: Model::new(1e-4, 0.6),
        equilibrium_only: false,
    }
}

#[test]
fn result_does_not_depend_on_the_number_of_threads() {
    // A target that takes every path: fitted cells, averaged cells (the source is dense in
    // one corner), filled cells beyond the source, and solid cells.
    let mut source = random_source(30_000, 41);
    let dense = random_source(30_000, 42);
    for i in 0..dense.len() {
        let p = dense.points[i].map(|v| 0.2 * v);
        source.points.push(p);
        source.drho.push(dense.drho[i]);
        source.u.push(dense.u[i]);
    }
    let mut target = Target::dense_box([40, 40, 40], [-0.2; 3], 0.035, [false; 3]);
    for i in (0..target.len()).step_by(17) {
        target.flags[i] = 1;
    }
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| initialize(&source, &target, &options()).unwrap())
    };
    let one = run(1);
    let c = one.summary.counts;
    println!(
        "64000 target cells: fitted {}, averaged {}, filled {}, not fluid {}",
        c.fitted, c.averaged, c.filled, c.not_fluid
    );
    assert!(c.fitted > 0 && c.averaged > 0 && c.filled > 0 && c.not_fluid > 0);
    for threads in [2, 3, 8] {
        let other = run(threads);
        let same = one
            .df
            .iter()
            .zip(&other.df)
            .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()))
            && one
                .mac
                .iter()
                .zip(&other.mac)
                .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()))
            && one.how == other.how
            && one.summary == other.summary;
        println!(
            "    1 thread against {threads} threads: populations, macroscopic values and summary identical bit for bit: {same}"
        );
        assert!(same);
    }
}

#[test]
fn throughput_with_a_million_source_points() {
    let threads = rayon::current_num_threads();
    let started = Instant::now();
    let source = random_source(1_000_000, 43);
    let made = started.elapsed().as_secs_f64();

    let started = Instant::now();
    let index = SourceIndex::build(&source, [None; 3]).unwrap();
    let build = started.elapsed().as_secs_f64();

    // 64^3 cells inside the cube of the source; the source has 3.8 points per cell.
    let target = Target::dense_box([64; 3], [0.0; 3], 1.0 / 64.0, [false; 3]);
    let started = Instant::now();
    let interpolated = index.interpolate(&target, &options().interp).unwrap();
    let interp = started.elapsed().as_secs_f64();

    let started = Instant::now();
    let state = initialize_with(&index, &target, &options()).unwrap();
    let all = started.elapsed().as_secs_f64();
    let cells = target.len() as f64;
    println!(
        "source of 1 000 000 random points, target 64^3 = 262 144 cells, {threads} threads (the machine is shared; one run each)"
    );
    println!("    making the source                         {made:>7.2} s");
    println!(
        "    search tree and local spacing             {build:>7.2} s   {:>9.0} source points per second",
        1e6 / build
    );
    println!(
        "    interpolation alone                       {interp:>7.2} s   {:>9.0} target cells per second",
        cells / interp
    );
    println!(
        "    interpolation, reconstruction, summary    {all:>7.2} s   {:>9.0} target cells per second",
        cells / all
    );
    let c = interpolated.counts;
    println!(
        "    cells: fitted {}, averaged {}, filled {}",
        c.fitted, c.averaged, c.filled
    );
    assert_eq!(state.summary.counts, c);
    assert!(state.summary.moment_error < 1e-15);

    // One thread, on a target of an eighth of the cells.
    let small = Target::dense_box([32; 3], [0.25; 3], 1.0 / 64.0, [false; 3]);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let started = Instant::now();
    let single = pool.install(|| index.interpolate(&small, &options().interp).unwrap());
    let t = started.elapsed().as_secs_f64();
    println!(
        "    interpolation alone, 1 thread, 32^3 cells {t:>7.2} s   {:>9.0} target cells per second",
        small.len() as f64 / t
    );
    assert_eq!(single.counts.filled, 0);

    // A coarser target on the same source, where every cell averages the points inside it.
    let coarse = Target::dense_box([24; 3], [0.0; 3], 1.0 / 24.0, [false; 3]);
    let started = Instant::now();
    let averaged = index.interpolate(&coarse, &options().interp).unwrap();
    let t = started.elapsed().as_secs_f64();
    println!(
        "    target 24^3 cells (72 points per cell): averaged {} of {} cells in {t:.2} s, {:.0} target cells per second",
        averaged.counts.averaged,
        coarse.len(),
        coarse.len() as f64 / t
    );
}
