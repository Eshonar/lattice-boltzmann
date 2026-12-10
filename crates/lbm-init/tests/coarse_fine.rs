//! A solution on a coarse grid starts a grid of half the cell size
//! (`docs/DESIGN.md` section 4.10).
//!
//! There is no uninterrupted run to compare with: the coarse solution is not a solution
//! of the fine grid. What can be measured on the fine run is the part of the density that
//! changes fast in the frame moving with the flow (the sound a start leaves behind), the
//! step-to-step jitter of the viscous decay (the stress), and how far the start with the
//! reconstruction and the start from the equilibrium alone drift apart.

mod common;

use std::f64::consts::PI;

use common::*;
use lbm_init::{InitOptions, InterpOptions, Source, SourceIndex, Target, initialize_with};
use lbm_ref::{Params, Sim};

/// Ratio of bulk to shear viscosity used to let sound die out before a measurement.
const SETTLE_BULK_RATIO: f64 = 300.0;

/// Cell centres of an `n x n x 1` coarse grid of unit cells, in the plane of the fine cells.
fn coarse_points(n: usize) -> Vec<[f64; 3]> {
    let mut points = Vec::with_capacity(n * n);
    for j in 0..n {
        for i in 0..n {
            points.push([i as f64 + 0.5, j as f64 + 0.5, 0.25]);
        }
    }
    points
}

/// Continues `sim` with other collision parameters.
fn with_params(sim: &Sim<f64>, par: Params<f64>) -> Sim<f64> {
    let [nx, ny, nz] = sim.dims();
    let mut next = Sim::<f64>::new(nx, ny, nz, par).unwrap();
    next.populations_mut().copy_from_slice(sim.populations());
    next
}

/// Density in the frame that moves one cell along x and y every `stride` steps, at
/// `samples` instants.
fn moving_density(
    sim: &mut Sim<f64>,
    samples: usize,
    stride: usize,
    moving: bool,
) -> Vec<Vec<f64>> {
    let [nx, ny, _] = sim.dims();
    let mut out = Vec::with_capacity(samples);
    for s in 1..=samples {
        sim.run(stride);
        let mac = sim.macroscopic();
        let shift = if moving { s } else { 0 };
        let mut row = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                row.push(mac[(i + shift) % nx + nx * ((j + shift) % ny)][0]);
            }
        }
        out.push(row);
    }
    out
}

/// Root mean square over cells and instants of what is left of each cell's density history
/// after a parabola in time is taken out: the viscous decay is slow and goes with the
/// parabola, sound does not.
fn fast_part(series: &[Vec<f64>]) -> f64 {
    let m = series.len();
    let t: Vec<f64> = (0..m)
        .map(|i| 2.0 * i as f64 / (m - 1) as f64 - 1.0)
        .collect();
    let basis = |ti: f64| [1.0, ti, ti * ti];
    let mut a = [[0.0f64; 3]; 3];
    for &ti in &t {
        let b = basis(ti);
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += b[i] * b[j];
            }
        }
    }
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(&a);
    let cells = series[0].len();
    let mut sum = 0.0;
    for c in 0..cells {
        let mut r = [0.0f64; 3];
        for (i, &ti) in t.iter().enumerate() {
            let b = basis(ti);
            for k in 0..3 {
                r[k] += series[i][c] * b[k];
            }
        }
        let mut coef = [0.0; 3];
        for k in 0..3 {
            let mut mk = a;
            for i in 0..3 {
                mk[i][k] = r[i];
            }
            coef[k] = det(&mk) / d;
        }
        for (i, &ti) in t.iter().enumerate() {
            let b = basis(ti);
            let e = series[i][c] - coef[0] * b[0] - coef[1] * b[1] - coef[2] * b[2];
            sum += e * e;
        }
    }
    (sum / (m * cells) as f64).sqrt()
}

/// Largest error of the decay rate of the vortex energy from one step to the next over
/// `steps` steps, relative to the analytic rate.
fn decay_jitter(sim: &mut Sim<f64>, base: [f64; 3], steps: usize) -> f64 {
    let k = 2.0 * PI / sim.dims()[0] as f64;
    let rate = 4.0 * sim.params().nu * k * k;
    let energy = |sim: &Sim<f64>| -> f64 {
        sim.macroscopic()
            .iter()
            .map(|m| 0.5 * (1.0 + m[0]) * ((m[1] - base[0]).powi(2) + (m[2] - base[1]).powi(2)))
            .sum()
    };
    let mut last = energy(sim);
    let mut worst = 0.0f64;
    for _ in 0..steps {
        sim.step();
        let e = energy(sim);
        worst = worst.max((-(e / last).ln() / rate - 1.0).abs());
        last = e;
    }
    worst
}

struct Row {
    source: f64,
    rebuilt: f64,
    equilibrium: f64,
    /// Reconstructed start after the settling steps; measured on the smaller grid only.
    settled: Option<f64>,
    jitter: [f64; 2],
    apart: f64,
}

fn coarse_to_fine(n: usize, flow_speed: f64, with_settling: bool) -> Row {
    let (nu, u0) = (0.001, 0.02);
    let base = [flow_speed, flow_speed, 0.0];
    let flow = Flow::TaylorGreen { u0, base };
    // The same fluid on both grids: with half the cell size and half the time step the
    // lattice viscosity doubles.
    let coarse_par = params(nu, 0.98);
    let fine_par = params(2.0 * nu, 0.98);
    let settle = |par: Params<f64>| Params {
        bulk_ratio: SETTLE_BULK_RATIO,
        ..par
    };

    // A coarse solution without the sound of its own start: 600 steps with a large bulk
    // viscosity, then 100 steps as the fluid is.
    let mut coarse = sim_from_flow([n, n, 1], flow, settle(coarse_par));
    coarse.run(600);
    let mut coarse = with_params(&coarse, coarse_par);
    coarse.run(100);

    let fine_target = Target::dense_box([2 * n, 2 * n, 1], [0.0; 3], 0.5, [true; 3]);
    let interp = InterpOptions {
        periodic: [Some(n as f64), Some(n as f64), None],
        ..InterpOptions::default()
    };
    let source = Source::from_lattice(coarse_points(n), &coarse.macroscopic());
    let index = SourceIndex::build(&source, interp.periodic).unwrap();
    let start = |equilibrium_only: bool| {
        let options = InitOptions {
            interp,
            model: model_of(&fine_par),
            equilibrium_only,
        };
        let state = initialize_with(&index, &fine_target, &options).unwrap();
        let mut sim = Sim::<f64>::new(2 * n, 2 * n, 1, fine_par).unwrap();
        sim.populations_mut().copy_from_slice(&state.df);
        (sim, state.summary)
    };
    let (rebuilt, summary) = start(false);
    let (equilibrium, _) = start(true);
    let d = summary.relative_differences().unwrap();
    println!(
        "    {n}^2 -> {}^2 cells, flow ({flow_speed}, {flow_speed}): {} cells fitted; result against source: mass \
         {:+.1e}, momentum {:.1e}, kinetic energy {:+.1e} (relative); largest div u {:.2e} per step",
        2 * n,
        summary.counts.fitted,
        d[0],
        d[1],
        d[2],
        summary.max_divergence
    );

    // One cell of travel per sample (the lattice velocity is the same on both grids);
    // without a flow, a sample every 8 steps.
    let moving = flow_speed > 0.0;
    let stride = if moving {
        (1.0 / flow_speed).round() as usize
    } else {
        8
    };
    let samples = 384 / stride;
    let amplitude = 1.5 * u0 * u0;
    let history = |sim: &Sim<f64>, samples: usize| {
        moving_density(
            &mut with_params(sim, *sim.params()),
            samples,
            stride,
            moving,
        )
    };
    let of_rebuilt = history(&rebuilt, samples);
    let of_equilibrium = history(&equilibrium, samples);
    let apart = of_rebuilt
        .iter()
        .zip(&of_equilibrium)
        .map(|(a, b)| {
            let s: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
            (s / a.len() as f64).sqrt() / amplitude
        })
        .fold(0.0, f64::max);
    // The first 200 steps with the large bulk viscosity, then measured as the fluid is.
    let settled = with_settling.then(|| {
        let mut s = with_params(&rebuilt, settle(fine_par));
        s.run(200);
        fast_part(&history(&with_params(&s, fine_par), samples)) / amplitude
    });
    Row {
        // The same time on the coarse grid is half the steps.
        source: fast_part(&history(&coarse, samples / 2)) / amplitude,
        rebuilt: fast_part(&of_rebuilt) / amplitude,
        equilibrium: fast_part(&of_equilibrium) / amplitude,
        settled,
        jitter: [
            decay_jitter(&mut with_params(&rebuilt, fine_par), base, 100),
            decay_jitter(&mut with_params(&equilibrium, fine_par), base, 100),
        ],
        apart,
    }
}

#[test]
fn coarse_solution_starts_a_grid_of_half_the_cell_size() {
    println!(
        "Taylor-Green vortex (amplitude 0.02, nu = 0.001 on the coarse grid, 0.002 on the fine one) developed on \
         the coarse grid, then started on the fine grid"
    );
    let cases = [
        (32usize, 0.0, true),
        (32, 0.0625, true),
        (64, 0.0625, false),
    ];
    let rows: Vec<Row> = cases
        .iter()
        .map(|&(n, speed, s)| coarse_to_fine(n, speed, s))
        .collect();
    println!(
        "fast part of the density over 384 fine steps, relative to the density amplitude of the vortex (6.0e-4)"
    );
    println!(
        "    coarse cells   flow     coarse run itself   reconstructed   equilibrium   reconstructed after 200 \
         settling steps"
    );
    for (&(n, speed, _), r) in cases.iter().zip(&rows) {
        println!(
            "    {n:>12}   {speed:<6}   {:>17.3e}   {:>13.3e}   {:>11.3e}   {:>13}",
            r.source,
            r.rebuilt,
            r.equilibrium,
            r.settled.map_or("-".to_string(), |v| format!("{v:.3e}"))
        );
    }
    println!(
        "step-to-step error of the viscous decay rate over 100 fine steps, and how far the two starts drift apart"
    );
    println!(
        "    coarse cells   flow     decay rate error: reconstructed   equilibrium   rms density difference of the two \
         starts (relative, largest in 384 steps)"
    );
    for (&(n, speed, _), r) in cases.iter().zip(&rows) {
        println!(
            "    {n:>12}   {speed:<6}   {:>31.3e}   {:>11.3e}   {:>12.3e}",
            r.jitter[0], r.jitter[1], r.apart
        );
    }
    println!(
        "    accepted: the reconstruction leaves no more fast density than the equilibrium start (2 % margin) and \
         a hundredth of its decay rate error; settling lowers the fast density"
    );
    for r in &rows {
        assert!(
            r.rebuilt < 1.02 * r.equilibrium,
            "{} vs {}",
            r.rebuilt,
            r.equilibrium
        );
        assert!(r.jitter[0] < 0.01 * r.jitter[1], "{:?}", r.jitter);
        if let Some(settled) = r.settled {
            assert!(settled < 0.7 * r.rebuilt, "{settled} vs {}", r.rebuilt);
        }
    }
}
