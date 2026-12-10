//! `lbm`: runs a case file, the lid-driven cavity validation, and measurements of the
//! two devices.

mod cavity;
mod devices;

use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;

use lbm_ctl::Finalised;
use lbm_io::Config;
use lbm_sim::{RunOptions, RunOutcome, SimError, SteadyCriterion};

use cavity::{CavityGeometry, Centrelines, Comparison, Reference};

const USAGE: &str = "usage:
  lbm run <case.toml> [--steady <tolerance>]
      Runs the case until it is stopped (run limits, STOP file, run.stop, lbmctl stop,
      Ctrl+C). A restart checkpoint is written whenever the run stops.

  lbm cavity <case.toml>... [--steady <tolerance>]
      Runs lid-driven cavity cases one after the other, each until it is steady (or
      stopped), and compares the velocities on the centrelines with the reference
      tables in cases/reference. The profiles and the comparison are also written to
      the output directory of each case; a summary of all cases is printed at the end.

  lbm grid <case.toml> [<directory>]
      Makes the first grid of a compressible case on the AMR pool without running it (no
      wall table, no devices, no step): prints the patches and cells of every level, and
      draws the levels with grey grid lines on the plane and window of every slice of the
      case into <directory> (default: <output directory>/first_grid).

  --steady <tolerance>   stop when the velocity of every cell changes by less than
                         <tolerance> of the reference velocity per convective time, in
                         two consecutive samples (`lbm cavity` uses 1e-6 by default)

  The GPU and the CPU step every case together. LBM_SIM_OWNER=gpu or =cpu gives the
  whole grid to one of them (for tests and comparisons).
";

/// A file of tabulated centreline velocities under `cases/reference`.
struct ReferenceFile {
    /// How the comparison is headed.
    label: &'static str,
    /// Name in the summary.
    short: &'static str,
    text: &'static str,
    /// True for the two-dimensional cavity, false for the cubic one.
    two_dimensional: bool,
}

/// The reference solutions a cavity case is compared with when its Reynolds number is
/// among their columns.
const REFERENCES: [ReferenceFile; 3] = [
    ReferenceFile {
        label: "Ghia, Ghia and Shin (1982), Tables I and II",
        short: "Ghia 1982",
        text: include_str!("../../../cases/reference/ghia1982.dat"),
        two_dimensional: true,
    },
    ReferenceFile {
        label: "Botella and Peyret (1998), Tables 9 and 10 (read from reprints)",
        short: "Botella-Peyret 1998",
        text: include_str!("../../../cases/reference/botella_peyret1998.dat"),
        two_dimensional: true,
    },
    ReferenceFile {
        label: "Albensoeder and Kuhlmann (2005), Tables 5 and 6, as reprinted by Povitsky (one second-hand source, not cross-checked)",
        short: "A&K 2005 (reprint)",
        text: include_str!("../../../cases/reference/albensoeder_kuhlmann2005_reprint.dat"),
        two_dimensional: false,
    },
];

/// Steady criterion of `lbm cavity` when none is given.
const CAVITY_STEADY_TOLERANCE: f64 = 1e-6;

type AnyError = Box<dyn std::error::Error>;

/// Runs a case to its end. The return value is the proof that the final checkpoint is on
/// disk: there is no way out of a run that skips it.
fn run(case: &Path, options: RunOptions) -> Result<Finalised, SimError> {
    // ==================== thread cap: begin (amr_pool.md 14.44)
    // the shared thread pool takes the threads of the CPU device, not every logical core (a
    // case that does not load is reported by the run below)
    if let Ok(config) = Config::load(case) {
        lbm_sim::cap_threads(&config);
    }
    // ==================== thread cap: end
    // ==================== compressible: begin (docs/spec/compressible.md 16)
    if lbm_sim::comp::is_compressible(case) {
        // several levels on the AMR pool when the case refines (spec 18.1)
        if lbm_sim::comp::uses_pool(case) {
            let outcome = lbm_sim::comp::run_pool(case, options, &mut |line| println!("{line}"))?;
            println!(
                "ran steps {}..{} in {:.1} s ({:.1} MLUPS); {}",
                outcome.first_step,
                outcome.last_step,
                outcome.wall_seconds,
                outcome.mlups,
                outcome.finalised.reason
            );
            return Ok(outcome.finalised);
        }
        let outcome = lbm_sim::comp::run(case, options, &mut |line| println!("{line}"))?;
        println!(
            "ran steps {}..{} in {:.1} s ({:.1} MLUPS); {}",
            outcome.first_step,
            outcome.last_step,
            outcome.wall_seconds,
            outcome.mlups,
            outcome.finalised.reason
        );
        return Ok(outcome.finalised);
    }
    // ==================== compressible: end
    let outcome = lbm_sim::run(case, options, &mut |line| println!("{line}"))?;
    println!("{}", summary(&outcome));
    Ok(outcome.finalised)
}

fn summary(outcome: &RunOutcome) -> String {
    format!(
        "ran steps {}..{} in {:.1} s ({:.1} MLUPS); {}",
        outcome.first_step,
        outcome.last_step,
        outcome.wall_seconds,
        outcome.mlups,
        outcome.finalised.reason
    )
}

/// One line of the summary of `lbm cavity`: a case against one reference.
struct CavityRow {
    name: String,
    cells: [usize; 3],
    reynolds: f64,
    convective_times: f64,
    steady: bool,
    /// Name of the reference and the comparisons of u and of v with it.
    compared: Option<(&'static str, Comparison, Comparison)>,
    mass: f64,
    seconds: f64,
    mlups: f64,
}

fn cavity_summary(rows: &[CavityRow]) -> String {
    let mut text = format!(
        "{:<28} {:>11} {:>5} {:>6} {:>6} {:<21} {:>8} {:>8} {:>8} {:>8} {:>10} {:>7} {:>6}\n",
        "case",
        "cells",
        "Re",
        "t U/L",
        "steady",
        "reference",
        "u max",
        "u rms",
        "v max",
        "v rms",
        "max |mass|",
        "s",
        "MLUPS"
    );
    let mut notes = Vec::new();
    for row in rows {
        let cells = format!("{}x{}x{}", row.cells[0], row.cells[1], row.cells[2]);
        let (reference, errors) = match &row.compared {
            Some((reference, u, v)) => {
                // The summary shows the norms without suspected misprints.
                let marked = u.trusted.points != u.all.points || v.trusted.points != v.all.points;
                if marked {
                    notes.push(format!(
                        "* {} against {reference}: without the suspected misprint of the reference; with it u max {:.5} rms {:.5}, v max {:.5} rms {:.5}",
                        row.name, u.all.max, u.all.rms, v.all.max, v.all.rms
                    ));
                }
                (
                    format!("{reference}{}", if marked { " *" } else { "" }),
                    format!(
                        "{:>8.5} {:>8.5} {:>8.5} {:>8.5}",
                        u.trusted.max, u.trusted.rms, v.trusted.max, v.trusted.rms
                    ),
                )
            }
            None => (
                "-".to_string(),
                format!("{:>8} {:>8} {:>8} {:>8}", "-", "-", "-", "-"),
            ),
        };
        let _ = writeln!(
            text,
            "{:<28} {:>11} {:>5} {:>6.1} {:>6} {:<21} {errors} {:>10.2e} {:>7.1} {:>6.1}",
            row.name,
            cells,
            row.reynolds,
            row.convective_times,
            if row.steady { "yes" } else { "NO" },
            reference,
            row.mass,
            row.seconds,
            row.mlups
        );
    }
    for note in notes {
        let _ = writeln!(text, "{note}");
    }
    text
}

/// Runs a cavity case and validates its centreline velocities.
fn cavity(
    case: &Path,
    options: RunOptions,
) -> Result<(Finalised, Vec<CavityRow>, CaseProfile), AnyError> {
    let config = Config::load(case)?;
    let geometry = CavityGeometry::from_config(&config)?;
    let mut outcome = lbm_sim::run(case, options.clone(), &mut |line| println!("{line}"))?;
    println!("{}", summary(&outcome));

    let units = config.units();
    let edge = config.domain.max[geometry.vertical] - config.domain.min[geometry.vertical];
    let reynolds = geometry.lid_speed * edge / config.fluid.viscosity;
    let lid_lattice = geometry.lid_speed * units.dt0 / units.dx0;
    let dense = outcome.sim.dense_macros()?;
    let lines = Centrelines::extract(&dense, &geometry, lid_lattice)?;
    let cells = outcome.sim.fluid_cells(0);
    let layout = lbm_io::OutputLayout::for_config(&config);

    let mut text = String::new();
    let n = dense.cells;
    writeln!(
        text,
        "case {}: {} x {} x {} cells, Re = {reynolds}, lid at {} lattice units (Mach {:.4}), lattice viscosity {:.4e}",
        config.case.name,
        n[0],
        n[1],
        n[2],
        lid_lattice,
        lid_lattice * 3f64.sqrt(),
        units.lattice_viscosity0
    )?;
    let convective = edge / geometry.lid_speed / units.dt0;
    writeln!(
        text,
        "steps {}..{} ({:.1} convective times), {}",
        outcome.first_step,
        outcome.last_step,
        outcome.last_step as f64 / convective,
        if outcome.steady {
            "ended as steady"
        } else {
            "NOT ended by the steady criterion"
        }
    )?;
    if let Some(criterion) = &options.steady {
        writeln!(
            text,
            "steady criterion: max change of the velocity of any cell per convective time < {:e} of the lid speed, {} consecutive samples",
            criterion.tolerance, criterion.samples
        )?;
    }
    if let Some(last) = outcome.history.last() {
        let change = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.3e}"));
        writeln!(
            text,
            "last sample (step {}): change per convective time max {} rms {}",
            last.step,
            change(last.change_max),
            change(last.change_rms)
        )?;
        let worst = outcome
            .history
            .iter()
            .map(|s| s.mass.abs())
            .fold(0.0, f64::max);
        writeln!(
            text,
            "mass above the rest state (sum of the density deviation over {cells} fluid cells): {:+.3e} at the end, largest |value| in {} samples {:.3e} = {:.3e} per cell",
            last.mass,
            outcome.history.len(),
            worst,
            worst / cells as f64
        )?;
    }
    if geometry.two_dimensional {
        writeln!(
            text,
            "two-dimensionality: centreline values differ by at most {:.3e} between the spanwise layers, largest spanwise velocity {:.3e} (both over the lid speed)",
            lines.spanwise_spread, lines.max_spanwise_velocity
        )?;
    }
    let mut compared = Vec::new();
    for file in &REFERENCES {
        if file.two_dimensional != geometry.two_dimensional {
            continue;
        }
        let reference = Reference::parse(file.text)?;
        let (Some(cu), Some(cv)) = (
            reference.u_vertical.column(reynolds),
            reference.v_horizontal.column(reynolds),
        ) else {
            continue;
        };
        let u = Comparison::new(&reference.u_vertical, cu, |y| lines.u_at(y));
        let v = Comparison::new(&reference.v_horizontal, cv, |x| lines.v_at(x));
        writeln!(
            text,
            "\nu on the vertical centreline against {}:",
            file.label
        )?;
        text.push_str(&u.to_text("y", "u"));
        writeln!(
            text,
            "\nv on the horizontal centreline against {}:",
            file.label
        )?;
        text.push_str(&v.to_text("x", "v"));
        compared.push((file.short, u, v));
    }
    if compared.is_empty() {
        writeln!(
            text,
            "\nno reference table for this case (two-dimensional: {}, Re = {reynolds})",
            geometry.two_dimensional
        )?;
    }
    writeln!(text, "\n{}", summary(&outcome))?;
    print!("\n{text}");

    let root = layout.root();
    std::fs::write(root.join("centrelines.csv"), lines.to_csv())?;
    std::fs::write(root.join("cavity_validation.txt"), &text)?;
    // One picture of every configured slice at the last step.
    for slice in &config.output.slice {
        let image = outcome.sim.render_slice(slice, &config)?;
        image.write_png(&layout.slice_path(&slice.name, outcome.last_step))?;
    }
    println!(
        "profiles: {}\ncomparison: {}",
        root.join("centrelines.csv").display(),
        root.join("cavity_validation.txt").display()
    );
    let row = |compared| CavityRow {
        name: config.case.name.clone(),
        cells: dense.cells,
        reynolds,
        convective_times: outcome.last_step as f64 / convective,
        steady: outcome.steady,
        compared,
        mass: outcome
            .history
            .iter()
            .map(|s| s.mass.abs())
            .fold(0.0, f64::max),
        seconds: outcome.wall_seconds,
        mlups: outcome.mlups,
    };
    let rows = if compared.is_empty() {
        vec![row(None)]
    } else {
        compared.into_iter().map(|c| row(Some(c))).collect()
    };
    // The computed values at the points of the first reference file, whatever the case.
    let points = Reference::parse(REFERENCES[0].text)?;
    let inside = |table: &cavity::ReferenceTable| -> Vec<f64> {
        table
            .rows
            .iter()
            .map(|row| row.0)
            .filter(|x| *x > 0.0 && *x < 1.0)
            .collect()
    };
    let profile = CaseProfile {
        name: config.case.name.clone(),
        reynolds,
        two_dimensional: geometry.two_dimensional,
        sigma: config.collision.sigma,
        cells: dense.cells[geometry.vertical],
        steady: outcome.steady,
        u: inside(&points.u_vertical)
            .into_iter()
            .map(|y| lines.u_at(y))
            .collect(),
        v: inside(&points.v_horizontal)
            .into_iter()
            .map(|x| lines.v_at(x))
            .collect(),
    };
    Ok((outcome.finalised, rows, profile))
}

/// The centreline velocities of a finished case at the 15 inner points of the tables of
/// Ghia, Ghia and Shin, for comparing one grid with the next.
struct CaseProfile {
    name: String,
    reynolds: f64,
    two_dimensional: bool,
    sigma: f64,
    /// Cells along an edge of the cavity.
    cells: usize,
    steady: bool,
    u: Vec<f64>,
    v: Vec<f64>,
}

/// Differences between cases that follow each other and differ in the grid only.
fn grid_convergence(profiles: &[CaseProfile]) -> String {
    let norms = |a: &[f64], b: &[f64]| -> (f64, f64) {
        let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        (
            d.iter().fold(0.0f64, |m, v| m.max(v.abs())),
            (d.iter().map(|v| v * v).sum::<f64>() / d.len().max(1) as f64).sqrt(),
        )
    };
    let mut text = String::new();
    for pair in profiles.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let same_flow = a.reynolds == b.reynolds
            && a.two_dimensional == b.two_dimensional
            && a.sigma == b.sigma
            && a.cells != b.cells;
        if !(same_flow && a.steady && b.steady) {
            continue;
        }
        let (u, v) = (norms(&a.u, &b.u), norms(&a.v, &b.v));
        let _ = writeln!(
            text,
            "{:<28} -> {:<28} u max {:.5} rms {:.5}   v max {:.5} rms {:.5}",
            a.name, b.name, u.0, u.1, v.0, v.1
        );
    }
    if !text.is_empty() {
        text.insert_str(
            0,
            "change of the centreline velocities from one grid to the next (15 inner points of the tables of Ghia et al., both cases steady):\n",
        );
    }
    text
}

/// Runs the cavity cases one after the other and prints the summary of all of them.
/// Every run ends in its own final checkpoint; the last one is returned.
fn cavities(cases: &[String], options: &RunOptions) -> Result<Finalised, AnyError> {
    let mut rows = Vec::new();
    let mut profiles = Vec::new();
    let mut last = None;
    for case in cases {
        let (finalised, case_rows, profile) = cavity(Path::new(case), options.clone())?;
        rows.extend(case_rows);
        profiles.push(profile);
        last = Some(finalised);
    }
    if rows.len() > 1 {
        print!("\n{}", cavity_summary(&rows));
        let convergence = grid_convergence(&profiles);
        if !convergence.is_empty() {
            print!("\n{convergence}");
        }
    }
    last.ok_or_else(|| "no case file given".into())
}

// ==================== light grid: begin (amr_pool.md 14.41, C-D66)
/// `lbm grid`: the first grid of `case`, its numbers and its pictures in `out`.
fn first_grid(case: &Path, out: Option<&Path>) -> Result<(), AnyError> {
    use lbm_io::{CellMask, ColorRange, Colormap, PatchSet, SliceSource, render_slice};

    let config = Config::load(case)?;
    let config_dir = case.parent().unwrap_or(Path::new("."));
    let threads = config.devices.resolved_cpu_threads().max(1);
    lbm_sim::cap_threads(&config);
    let started = std::time::Instant::now();
    let grid = lbm_sim::comp::pool::first_grid(&config, config_dir, threads)?;
    let seconds = started.elapsed().as_secs_f64();
    let cells = grid.cells();
    let total: u64 = cells.iter().sum();
    println!("first grid of {} ({:.1} s, {threads} threads)", case.display(), seconds);
    println!("level  patches      cells          share  cell size (m)");
    for (l, (&p, &c)) in grid.patches.iter().zip(&cells).enumerate() {
        let dx = config.domain.dx0 * (-(l as f64)).exp2();
        println!(
            "{l:>5}  {p:>11}  {c:>13}  {:>6.2} %  {dx:.6e}",
            100.0 * c as f64 / total.max(1) as f64
        );
    }
    println!(
        "total  {:>11}  {total:>13}  (level 0 holds {} patches of the boundary layer)",
        grid.patches.iter().sum::<u64>(),
        grid.boundary
    );
    if grid.region_patches > 0 {
        println!(
            "walls: {} band cells, {} patches of the finest level around them",
            grid.band_cells, grid.region_patches
        );
        // ==================== solid patches: begin (amr_pool.md 14.41)
        // patches without a fluid cell (every cell centre inside the bodies), those of them
        // with every cell more than two cells of the level deep (no solid node of the wall
        // table), and cells inside the bodies, level by level
        let pc = grid.flags.len() / grid.geoms.len().max(1);
        let nl = grid.patches.len();
        let (mut solid, mut deep, mut inside) = (vec![0u64; nl], vec![0u64; nl], vec![0u64; nl]);
        for (k, g) in grid.geoms.iter().enumerate() {
            let f = &grid.flags[k * pc..(k + 1) * pc];
            let n = f.iter().filter(|&&f| f != 0).count();
            inside[g.level as usize] += n as u64;
            if n == pc {
                solid[g.level as usize] += 1;
                if f.iter().all(|&f| f == 2) {
                    deep[g.level as usize] += 1;
                }
            }
        }
        println!("level  patches without fluid  of them deeper than 2 cells  cells inside the bodies");
        for l in 0..nl {
            if solid[l] > 0 || inside[l] > 0 {
                println!("{l:>5}  {:>21}  {:>27}  {:>23}", solid[l], deep[l], inside[l]);
            }
        }
        // ==================== solid patches: end
        // where the levels end, from the walls, in cells of each level
        println!("level  ends from the wall (cells of the level)   leaves near the walls: nearest .. farthest (m)");
        for l in 1..grid.reach.len() {
            let dx = config.domain.dx0 * (-(l as f64)).exp2();
            let [near, far] = grid.reach[l];
            let below = grid.reach[l - 1][0];
            println!(
                "{l:>5}  {:>7.1} .. {:<7.1}                         {near:.4e} .. {far:.4e}",
                below / dx,
                far / dx
            );
        }
        // along lines from the walls: where each level ends, in its own cells, and the layer
        // of each level (its cells between the end of the next finer level and its own end)
        let levels = grid.patches.len();
        let mut header = String::from("station  side ");
        for l in (1..levels).rev() {
            let _ = write!(header, "  end{l:<2}");
        }
        header.push_str("   | layer (cells of the level):");
        for l in (1..levels).rev() {
            let _ = write!(header, " L{l:<4}");
        }
        println!("{header}");
        let mut layers: Vec<Vec<f64>> = vec![Vec::new(); levels];
        for s in &grid.stations {
            let mut line = format!("{:>7.2}  {:>4} ", s.at, if s.side > 0 { "up" } else { "down" });
            for l in (1..levels).rev() {
                let dx = config.domain.dx0 * (-(l as f64)).exp2();
                let _ = write!(line, " {:>6.1}", s.ends[l] / dx);
            }
            line.push_str("   |                          ");
            for l in (1..levels).rev() {
                let dx = config.domain.dx0 * (-(l as f64)).exp2();
                let inner = if l + 1 < levels { s.ends[l + 1] } else { 0.0 };
                let layer = (s.ends[l] - inner) / dx;
                layers[l].push(layer);
                let _ = write!(line, " {layer:>5.1}");
            }
            println!("{line}");
        }
        let mut summary = String::from("layer cells, min / median / max:");
        for l in (1..levels).rev() {
            let mut v: Vec<f64> = layers[l].iter().copied().filter(|x| x.is_finite()).collect();
            v.sort_by(f64::total_cmp);
            if let (Some(a), Some(b)) = (v.first(), v.last()) {
                let _ = write!(summary, "  L{l} {a:.1} / {:.1} / {b:.1}", v[v.len() / 2]);
            }
        }
        println!("{summary}");
    }
    let dir = out.map_or_else(|| config.output_dir().join("first_grid"), Path::to_path_buf);
    std::fs::create_dir_all(&dir)?;
    // the cells inside the bodies drawn as masked cells: the walls show
    let set = PatchSet::new(&grid.geoms).with_hidden(&grid.hidden).with_mask(CellMask::new(&grid.flags, |f| f != 0));
    let finest = (grid.patches.len().max(1) - 1) as f64;
    // one picture per plane, window and pixel size: slices of several fields share them
    let mut drawn: Vec<String> = Vec::new();
    for s in &config.output.slice {
        let view = format!("{:?} {:e} {:?} {:?} {} {}", s.plane, s.position, s.window, s.pixel_size, s.scale, s.max_side);
        if drawn.contains(&view) {
            continue;
        }
        drawn.push(view);
        let mut options = s.options(Some(format!("{}: refinement level of the first grid", s.name)));
        options.colormap = Colormap::Rainbow;
        options.range = ColorRange::Fixed {
            min: -0.5,
            max: finest + 0.5,
        };
        options.outlines = false;
        options.wireframe = false;
        options.grid = true;
        let image = render_slice(&set, s.plane(), &SliceSource::Level, &options)?;
        let path = dir.join(format!("{}_levels.png", s.name));
        image.write_png(&path)?;
        println!("{} ({} x {} px, pixel {:.4e} m)", path.display(), image.width, image.height, image.pixel_size);
    }
    Ok(())
}
// ==================== light grid: end

fn usage(problem: &str) -> ExitCode {
    eprintln!("lbm: {problem}\n{USAGE}\n{}", devices::USAGE);
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = args.first() else {
        return usage("no command given");
    };
    // ==================== light grid: begin (amr_pool.md 14.41, C-D66)
    if command == "grid" {
        let (case, out) = match &args[1..] {
            [case] => (case, None),
            [case, out] => (case, Some(Path::new(out))),
            _ => return usage("`lbm grid` takes one case file and an optional directory"),
        };
        return match first_grid(Path::new(case), out) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("lbm: {error}");
                ExitCode::FAILURE
            }
        };
    }
    // ==================== light grid: end
    if command == "devices" {
        let request = match devices::request(&args[1..]) {
            Ok(request) => request,
            Err(problem) => return usage(&problem),
        };
        return match devices::run(&request) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("lbm: {error}");
                ExitCode::FAILURE
            }
        };
    }
    let mut cases = Vec::new();
    let mut steady = None;
    let mut rest = args[1..].iter();
    while let Some(arg) = rest.next() {
        if arg == "--steady" {
            match rest.next().and_then(|v| v.parse::<f64>().ok()) {
                Some(tolerance) if tolerance > 0.0 => steady = Some(tolerance),
                _ => return usage("--steady needs a positive number"),
            }
        } else if !arg.starts_with("--") {
            cases.push(arg.clone());
        } else {
            return usage(&format!("unexpected argument `{arg}`"));
        }
    }
    if cases.is_empty() {
        return usage("no case file given");
    }
    let criterion = |tolerance| SteadyCriterion {
        tolerance,
        samples: 2,
    };
    let options = match RunOptions::from_env() {
        Ok(options) => options,
        Err(error) => {
            eprintln!("lbm: {error}");
            return ExitCode::from(2);
        }
    };
    let result: Result<Finalised, AnyError> = match command.as_str() {
        "run" if cases.len() > 1 => return usage("`lbm run` takes one case file"),
        "run" => run(
            Path::new(&cases[0]),
            RunOptions {
                steady: steady.map(criterion),
                ..options
            },
        )
        .map_err(AnyError::from),
        "cavity" => cavities(
            &cases,
            &RunOptions {
                steady: Some(criterion(steady.unwrap_or(CAVITY_STEADY_TOLERANCE))),
                ..options
            },
        ),
        other => return usage(&format!("unknown command `{other}`")),
    };
    match result {
        Ok(_finalised) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("lbm: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_reference_files_parse() {
        for file in &REFERENCES {
            let reference =
                Reference::parse(file.text).unwrap_or_else(|e| panic!("{}: {e}", file.short));
            for table in [&reference.u_vertical, &reference.v_horizontal] {
                assert_eq!(table.rows.len(), 17, "{}", file.short);
                assert!(table.column(1000.0).is_some(), "{}", file.short);
                // walls first and last
                assert_eq!(table.rows[0].0, 1.0);
                assert_eq!(table.rows[16].0, 0.0);
            }
            let suspects = reference
                .v_horizontal
                .rows
                .iter()
                .flat_map(|(_, values)| values)
                .filter(|v| v.suspect)
                .count();
            println!(
                "{}: 2 x 17 points, {suspects} marked as suspected misprint",
                file.short
            );
            assert_eq!(suspects, usize::from(file.short == "Ghia 1982"));
        }
    }
}
