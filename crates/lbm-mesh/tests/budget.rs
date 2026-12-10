//! Regrid planning against a cell budget: the cap is never exceeded, the target fraction is
//! approached when there is demand, and the thresholds come from the indicator distribution.

mod common;

use common::{Rng, checked, cube, describe};
use lbm_mesh::{
    AdaptOptions, ForcedLevel, Limits, MeshError, PatchKey, Regrid, RegridConfig, RegridInput,
    Role, Thresholds, Topology, Tuning, adapt, check_transfer, regrid,
};

/// Indicator of a smooth field sampled at patch centres. Like a first-order sensor made
/// dimensionless with the cell size, it halves with every level.
fn sample(t: &Topology, f: &dyn Fn([f64; 3]) -> f64) -> Vec<f64> {
    let mut ind = vec![0.0; t.num_patches()];
    for l in 0..t.num_levels() {
        for p in t.real_range(l) {
            ind[p as usize] = f(t.key(p).unit_centre()) / (1u64 << l) as f64;
        }
    }
    ind
}

fn bumps(centres: &[([f64; 3], f64, f64)]) -> impl Fn([f64; 3]) -> f64 + '_ {
    move |x| {
        centres
            .iter()
            .map(|(c, sigma, amp)| {
                let r2: f64 = (0..3).map(|a| (x[a] - c[a]).powi(2)).sum();
                amp * (-r2 / (2.0 * sigma * sigma)).exp()
            })
            .sum()
    }
}

fn step(t: &Topology, cfg: &RegridConfig, ind: &[f64], previous: Option<Thresholds>) -> Regrid {
    let out = regrid(
        t,
        cfg,
        &RegridInput {
            indicator: ind,
            forced: &[],
            previous,
        },
    )
    .unwrap_or_else(|e| panic!("regrid failed: {e}"));
    checked(&out.topology);
    if let Err(e) = check_transfer(t, &out.topology, &out.transfer) {
        panic!("transfer check failed: {e}");
    }
    assert_eq!(out.stats.cells_after, out.topology.total_cells());
    assert_eq!(out.stats.counts_after, out.topology.counts());
    out
}

#[test]
fn budget_is_never_exceeded_and_the_target_is_approached() {
    let base = Topology::uniform(cube(8, true)).unwrap();
    let centres = [
        ([2.0, 2.5, 3.0], 0.9, 1.0),
        ([5.5, 5.0, 4.5], 1.3, 0.7),
        ([6.0, 1.5, 6.5], 0.6, 1.4),
    ];
    let field = bumps(&centres);
    println!("three smooth bumps in a periodic 8^3 box, max level 3");
    println!(" quality   budget    target  step   refine_thr   cells  cells/target  evals");
    for quality in [0.0, 0.5, 1.0] {
        for budget in [400_000u64, 2_000_000] {
            let tuning = Tuning::from_quality(quality);
            let cfg = RegridConfig::new(3, Limits::cells(budget), tuning);
            let target = (tuning.target_fraction * budget as f64) as u64;
            let mut t = base.clone();
            let mut previous = None;
            let mut last = 0u64;
            let mut evals = 0;
            for i in 0..12 {
                let ind = sample(&t, &field);
                let out = step(&t, &cfg, &ind, previous);
                let s = &out.stats;
                assert_eq!(s.budget_cells, budget);
                assert_eq!(s.target_cells, target);
                assert!(
                    s.cells_after <= budget,
                    "cells {} exceed the budget {}",
                    s.cells_after,
                    budget
                );
                assert!(!s.over_budget);
                assert!(
                    s.evaluations <= cfg.max_evaluations + 1,
                    "{} evaluations",
                    s.evaluations
                );
                if i < 5 || i == 11 {
                    println!(
                        "{:>8.1} {:>8} {:>9} {:>5} {:>12.5e} {:>7} {:>13.4} {:>6}",
                        quality,
                        budget,
                        target,
                        i,
                        out.thresholds.refine,
                        s.cells_after,
                        s.cells_after as f64 / target as f64,
                        s.evaluations
                    );
                }
                evals += s.evaluations;
                previous = Some(out.thresholds);
                t = out.topology;
                last = s.cells_after;
            }
            // The field asks for far more than the budget, so the mesh fills the target: never
            // above it, and within the search tolerance plus the hold band below it.
            let fill = last as f64 / target as f64;
            println!(
                "{:>8.1} {:>8} {:>9}   end: fill {:.4} of the target, {:.4} of the budget, {} evaluations in 12 regrids",
                quality,
                budget,
                target,
                fill,
                last as f64 / budget as f64,
                evals
            );
            assert!(fill <= 1.0, "fill {fill} above the target");
            // With the small budget one more refined patch plus its buffer and layers can cost
            // more than what is left (quality 1: one seed with buffer 2 adds 109 000 cells to
            // the uniform level-1 box of 262 144), so only the large budget must be filled.
            if budget >= 2_000_000 {
                assert!(
                    fill >= 1.0 - cfg.hold_band - cfg.tolerance,
                    "fill {fill} too far below the target"
                );
            }
        }
    }
}

#[test]
fn memory_budget_counts_bytes_per_cell() {
    let base = Topology::uniform(cube(6, false)).unwrap();
    let field = bumps(&[([3.0, 3.0, 3.0], 1.5, 1.0)]);
    // 300 MB at 465 bytes per cell: 645 161 cells; the cell cap is far higher.
    let limits = Limits {
        max_cells: 10_000_000,
        memory_bytes: 300_000_000,
        bytes_per_cell: 465,
    };
    assert_eq!(limits.budget_cells(), 645_161);
    let cfg = RegridConfig::new(4, limits, Tuning::balanced());
    let mut t = base;
    for i in 0..8 {
        let ind = sample(&t, &field);
        let out = step(&t, &cfg, &ind, None);
        let bytes = out.stats.cells_after * limits.bytes_per_cell;
        println!(
            "regrid {i}: {} cells = {:.1} MB of {:.1} MB ({:.3} of the budget, target {:.2})",
            out.stats.cells_after,
            bytes as f64 / 1e6,
            limits.memory_bytes as f64 / 1e6,
            bytes as f64 / limits.memory_bytes as f64,
            cfg.tuning.target_fraction
        );
        assert!(
            bytes <= limits.memory_bytes,
            "{bytes} bytes exceed the memory budget"
        );
        t = out.topology;
    }
    let fill = t.total_cells() as f64 / limits.budget_cells() as f64;
    assert!(
        fill <= cfg.tuning.target_fraction && fill > cfg.tuning.target_fraction - 0.15,
        "fill {fill} against the target fraction {}",
        cfg.tuning.target_fraction
    );
}

#[test]
fn plenty_of_budget_refines_everything_above_the_floor() {
    let base = Topology::uniform(cube(6, false)).unwrap();
    let field = bumps(&[([3.0, 3.0, 3.0], 0.8, 1.0)]);
    let mut cfg = RegridConfig::new(2, Limits::UNLIMITED, Tuning::balanced());
    cfg.refine_floor = 0.05;
    let mut t = base.clone();
    for _ in 0..4 {
        let ind = sample(&t, &field);
        let out = step(&t, &cfg, &ind, None);
        // The budget does not bind: the threshold is the floor and one evaluation is enough.
        assert_eq!(out.thresholds.refine, 0.05);
        assert!((out.thresholds.coarsen - 0.05 * cfg.tuning.coarsen_ratio).abs() < 1e-15);
        assert_eq!(out.stats.evaluations, 1);
        t = out.topology;
    }
    println!("floor 0.05, no budget limit:\n{}", describe(&t));
    // Steady state: every leaf below max level has an indicator below the floor.
    let ind = sample(&t, &field);
    for l in 0..t.num_levels() {
        for p in t.real_range(l) {
            assert!(
                l == 2 || ind[p as usize] < 0.05,
                "leaf {:?} still above the floor",
                t.key(p)
            );
        }
    }
    let again = step(&t, &cfg, &ind, None);
    assert!(again.stats.unchanged, "steady state must not change");
    assert!(again.transfer.is_identity());

    // A floor above every value refines nothing and merges nothing that is not quiet.
    cfg.refine_floor = 10.0;
    let out = step(&base, &cfg, &sample(&base, &field), None);
    assert!(out.stats.unchanged);
    assert_eq!(out.stats.refined, 0);
}

/// Cells of the mesh that refining exactly the real patches with `ind >= theta` gives (buffer and
/// balance included), computed with the explicit-mark interface.
fn cells_at(t: &Topology, opts: &AdaptOptions, ind: &[f64], theta: f64) -> u64 {
    let mut refine = vec![false; t.num_patches()];
    for l in 0..t.num_levels() {
        for p in t.real_range(l) {
            refine[p as usize] = ind[p as usize] >= theta;
        }
    }
    let none = vec![false; t.num_patches()];
    adapt(t, opts, &refine, &none)
        .unwrap()
        .topology
        .total_cells()
}

#[test]
fn threshold_is_the_lowest_that_fits_the_target() {
    // Uniform box, every patch has its own indicator value: the mesh that a threshold gives can
    // be rebuilt with explicit marks, so the choice of the planner can be compared with the
    // exact answer found by scanning all thresholds.
    let base = Topology::uniform(cube(8, true)).unwrap();
    let mut rng = Rng(77);
    println!(
        " field        buffer   budget   target  chosen_thr   cells  lowest_thr   cells next_lower  monotone  evals"
    );
    for (name, kind) in [
        ("smooth bump", 0),
        ("white noise", 1),
        ("two values", 2),
        ("ramp", 3),
    ] {
        let ind: Vec<f64> = (0..base.num_patches() as u32)
            .map(|p| {
                let c = base.key(p).unit_centre();
                match kind {
                    0 => {
                        let r2: f64 = (0..3).map(|a| (c[a] - 4.0).powi(2)).sum();
                        (-r2 / 8.0).exp() * (1.0 + 1e-6 * rng.unit())
                    }
                    1 => rng.unit(),
                    2 => {
                        if c[0] < 2.0 && c[1] < 4.0 {
                            3.0
                        } else {
                            0.5
                        }
                    }
                    _ => 1e-3 * (1.0 + c[0] + 8.0 * c[1] + 64.0 * c[2]),
                }
            })
            .collect();
        for buffer in [0u8, 1] {
            for budget in [120_000u64, 400_000] {
                let mut tuning = Tuning::balanced();
                tuning.buffer = buffer;
                tuning.coarsen_ratio = 0.0;
                let mut cfg = RegridConfig::new(1, Limits::cells(budget), tuning);
                cfg.tolerance = 0.0;
                cfg.max_evaluations = 40;
                let out = step(&base, &cfg, &ind, None);
                let target = out.stats.target_cells;
                let opts = AdaptOptions {
                    max_level: 1,
                    min_level: 1,
                    buffer,
                };
                // Exact answer: scan every distinct indicator value as threshold, lowest
                // first. The first one whose mesh fits the target is what the planner must find.
                // (More cells is not the criterion: a mesh with fewer refined patches can have
                // more cells because of its ghost and covered layers.)
                let mut values: Vec<f64> = ind.clone();
                values.sort_by(|a, b| a.total_cmp(b));
                values.dedup();
                let mut lowest = None;
                let mut next_lower = None;
                let mut monotone = true;
                let mut last_cells = u64::MAX;
                for &v in values.iter() {
                    let cells = cells_at(&base, &opts, &ind, v);
                    monotone &= cells <= last_cells;
                    last_cells = cells;
                    if cells <= target && lowest.is_none() {
                        lowest = Some((v, cells));
                    }
                    if v < out.thresholds.refine {
                        next_lower = Some(cells);
                    }
                }
                // No value fits: refining nothing is the answer.
                let (low_thr, low_cells) = lowest.unwrap_or((f64::INFINITY, base.total_cells()));
                let got = out.stats.cells_after;
                println!(
                    "{:<13} {:>5} {:>8} {:>8} {:>11.4e} {:>7} {:>11.4e} {:>7} {:>10} {:>9} {:>6}",
                    name,
                    buffer,
                    budget,
                    target,
                    out.thresholds.refine,
                    got,
                    low_thr,
                    low_cells,
                    next_lower.map_or("-".to_string(), |c| c.to_string()),
                    monotone,
                    out.stats.evaluations
                );
                assert!(got <= target);
                // The planner's mesh is what its threshold gives ...
                assert_eq!(got, cells_at(&base, &opts, &ind, out.thresholds.refine));
                // ... and it is the mesh of the lowest threshold that fits.
                assert_eq!(got, low_cells, "{name}: not the lowest threshold that fits");
                if let Some(c) = next_lower {
                    assert!(
                        c > target || c == got,
                        "{name}: the next lower threshold fits too"
                    );
                }
            }
        }
    }
}

#[test]
fn hysteresis_and_held_thresholds_stop_flipping() {
    let base = Topology::uniform(cube(8, true)).unwrap();
    let field = bumps(&[([4.0, 4.0, 4.0], 1.2, 1.0), ([1.0, 6.0, 2.0], 0.8, 0.8)]);
    for quality in [0.0, 0.5, 1.0] {
        let cfg = RegridConfig::new(3, Limits::cells(1_500_000), Tuning::from_quality(quality));
        let mut t = base.clone();
        let mut previous = None;
        let mut changes = Vec::new();
        let mut held = 0;
        for _ in 0..16 {
            let ind = sample(&t, &field);
            let out = step(&t, &cfg, &ind, previous);
            changes.push(out.stats.refined + out.stats.coarsened_groups);
            held += out.stats.held_previous as usize;
            previous = Some(out.thresholds);
            t = out.topology;
        }
        println!(
            "quality {quality}: patches changed per regrid {:?}, thresholds held {held} times, final cells {} ({:.3} of the target)",
            changes,
            t.total_cells(),
            t.total_cells() as f64 / (cfg.tuning.target_fraction * 1_500_000.0)
        );
        // A steady field must give a steady mesh: after the build-up nothing is refined or merged.
        assert!(
            changes[10..].iter().all(|&c| c == 0),
            "mesh keeps changing: {changes:?}"
        );
        assert!(held >= 4, "previous thresholds were not reused");
    }
}

#[test]
fn quality_setting_moves_fraction_buffer_and_hysteresis() {
    let (p, b, q) = (Tuning::performance(), Tuning::balanced(), Tuning::quality());
    println!("performance {p:?}\nbalanced    {b:?}\nquality     {q:?}");
    assert!(p.target_fraction < b.target_fraction && b.target_fraction < q.target_fraction);
    assert!(p.buffer <= b.buffer && b.buffer <= q.buffer && p.buffer < q.buffer);
    assert!(p.coarsen_ratio > b.coarsen_ratio && b.coarsen_ratio > q.coarsen_ratio);
    assert!(
        p.coarsen_ratio < 0.5,
        "a first-order indicator halves per level"
    );
    // Regrid interval for a signal at the speed of sound plus Mach 0.1 flow.
    let speed = (1.0f64 / 3.0).sqrt() * 1.1;
    println!(
        "regrid interval at {speed:.3} cells/step: performance {}, balanced {}, quality {} steps",
        p.regrid_interval(speed),
        b.regrid_interval(speed),
        q.regrid_interval(speed)
    );
    assert_eq!(p.regrid_interval(speed), (4.0 / speed) as u32);
    assert_eq!(q.regrid_interval(speed), (0.5 * 8.0 / speed) as u32);

    // Same field, same budget: quality uses more of it.
    let base = Topology::uniform(cube(8, true)).unwrap();
    let field = bumps(&[([4.0, 4.0, 4.0], 1.5, 1.0)]);
    let mut cells = Vec::new();
    for tuning in [p, b, q] {
        let cfg = RegridConfig::new(3, Limits::cells(1_000_000), tuning);
        let mut t = base.clone();
        let mut previous = None;
        for _ in 0..10 {
            let out = step(&t, &cfg, &sample(&t, &field), previous);
            previous = Some(out.thresholds);
            t = out.topology;
        }
        println!(
            "target fraction {:.2}, buffer {}: {} cells ({:.3} of the budget)",
            tuning.target_fraction,
            tuning.buffer,
            t.total_cells(),
            t.total_cells() as f64 / 1e6
        );
        assert!(t.total_cells() as f64 <= tuning.target_fraction * 1e6);
        cells.push(t.total_cells());
    }
    assert!(cells[0] < cells[1] && cells[1] < cells[2], "{cells:?}");
}

#[test]
fn only_levels_from_min_level_are_regridded() {
    let base = Topology::uniform(cube(6, true)).unwrap();
    let field = bumps(&[([3.0, 3.0, 3.0], 1.0, 1.0)]);
    let mut cfg = RegridConfig::new(3, Limits::UNLIMITED, Tuning::balanced());
    cfg.refine_floor = 0.02;
    let mut t = base;
    for _ in 0..2 {
        t = step(&t, &cfg, &sample(&t, &field), None).topology;
    }
    assert_eq!(t.num_levels(), 3);
    // Regrid only levels >= 3: level 2 leaves may be refined, nothing coarser may change.
    cfg.min_level = 3;
    let out = step(&t, &cfg, &sample(&t, &field), None);
    println!(
        "min_level 3: before\n{}after\n{}",
        describe(&t),
        describe(&out.topology)
    );
    assert!(out.stats.refined > 0);
    assert_eq!(out.topology.num_levels(), 4);
    assert!(out.transfer.level_unchanged[0] && out.transfer.level_unchanged[1]);
    for l in 0..2 {
        assert_eq!(out.topology.level_counts(l), t.level_counts(l));
    }
    // Level 2 keeps its real-or-covered patch set; only roles change.
    let nodes = |t: &Topology| -> Vec<PatchKey> {
        let mut v: Vec<PatchKey> = t
            .level_range(2)
            .filter(|&p| t.role_of(p) != Role::Ghost)
            .map(|p| t.key(p))
            .collect();
        v.sort();
        v
    };
    // A refined level-2 leaf stays only while a real level-2 patch touches it (covered layer).
    assert!(nodes(&out.topology).len() <= nodes(&t).len());
    let old_real: Vec<PatchKey> = t.real_range(2).map(|p| t.key(p)).collect();
    for k in old_real {
        let p = out.topology.find(k);
        let refined = out
            .topology
            .find(k.child(0))
            .is_some_and(|c| out.topology.role_of(c) == Role::Real);
        assert!(
            p.is_some_and(|p| out.topology.role_of(p) == Role::Real) || refined,
            "old level-2 leaf {k:?} vanished"
        );
    }
    // Quiet field with min_level 3: only level 3 may be merged.
    cfg.min_level = 3;
    let zero = vec![0.0; out.topology.num_patches()];
    let merged = step(&out.topology, &cfg, &zero, None);
    assert!(merged.stats.coarsened_groups > 0);
    assert_eq!(merged.topology.num_levels(), 3);
    assert_eq!(merged.topology.level_counts(0), t.level_counts(0));
    assert_eq!(merged.topology.level_counts(1), t.level_counts(1));
}

#[test]
fn forced_refinement_respects_the_hard_budget() {
    let base = Topology::uniform(cube(8, false)).unwrap();
    // A wall at z = 0 forced to level 3.
    let wall = |k: PatchKey| -> u8 { if k.unit_box().0[2] == 0.0 { 3 } else { 0 } };
    let rules: [&ForcedLevel; 1] = [&wall];
    println!("   budget  forced_cap  levels   cells  over_budget");
    let mut seen_caps = Vec::new();
    for budget in [20_000_000u64, 2_000_000, 400_000, 100_000, 40_000, 32_768] {
        let mut tuning = Tuning::balanced();
        tuning.buffer = 0;
        let cfg = RegridConfig::new(3, Limits::cells(budget), tuning);
        let mut t = base.clone();
        let mut cap = 3;
        for _ in 0..5 {
            let zero = vec![0.0; t.num_patches()];
            let out = regrid(
                &t,
                &cfg,
                &RegridInput {
                    indicator: &zero,
                    forced: &rules,
                    previous: None,
                },
            )
            .unwrap();
            checked(&out.topology);
            check_transfer(&t, &out.topology, &out.transfer).unwrap();
            assert!(
                out.stats.cells_after <= budget,
                "{} > {budget}",
                out.stats.cells_after
            );
            assert!(!out.stats.over_budget);
            cap = cap.min(out.stats.forced_level_cap);
            t = out.topology;
        }
        println!(
            "{:>9} {:>11} {:>7} {:>7} {:>12}",
            budget,
            cap,
            t.num_levels(),
            t.total_cells(),
            false
        );
        // Forced levels are dropped finest first: the wall is uniformly on the finest level
        // that fits.
        let wall_levels: Vec<u8> = t
            .leaves()
            .into_iter()
            .filter(|k| k.unit_box().0[2] == 0.0)
            .map(|k| k.level)
            .collect();
        assert!(
            wall_levels.iter().all(|&l| l == wall_levels[0]),
            "wall on mixed levels"
        );
        assert_eq!(wall_levels[0] as usize, t.num_levels() - 1);
        seen_caps.push(wall_levels[0]);
    }
    assert_eq!(
        seen_caps[0], 3,
        "a large budget must allow the full forced level"
    );
    assert_eq!(
        *seen_caps.last().unwrap(),
        0,
        "a budget of exactly the box allows no refinement"
    );
    assert!(seen_caps.windows(2).all(|w| w[0] >= w[1]), "{seen_caps:?}");
}

#[test]
fn a_lowered_budget_shrinks_the_mesh_over_several_regrids() {
    let base = Topology::uniform(cube(8, true)).unwrap();
    let field = bumps(&[([4.0, 4.0, 4.0], 1.5, 1.0)]);
    let mut cfg = RegridConfig::new(3, Limits::cells(3_000_000), Tuning::balanced());
    let mut t = base;
    for _ in 0..8 {
        t = step(&t, &cfg, &sample(&t, &field), None).topology;
    }
    let before = t.total_cells();
    // The budget drops to a quarter of what the mesh uses now.
    let budget = before / 4;
    cfg.limits = Limits::cells(budget);
    println!("mesh of {before} cells, budget lowered to {budget}");
    let mut over = 0;
    for i in 0..8 {
        let out = regrid(
            &t,
            &cfg,
            &RegridInput {
                indicator: &sample(&t, &field),
                forced: &[],
                previous: None,
            },
        )
        .unwrap();
        checked(&out.topology);
        check_transfer(&t, &out.topology, &out.transfer).unwrap();
        println!(
            "regrid {i}: {} -> {} cells, over_budget {}",
            out.stats.cells_before, out.stats.cells_after, out.stats.over_budget
        );
        // While above the budget the mesh must shrink; once inside it must stay inside.
        if out.stats.cells_before > budget {
            assert!(out.stats.cells_after < out.stats.cells_before);
            assert_eq!(out.stats.over_budget, out.stats.cells_after > budget);
        } else {
            assert!(out.stats.cells_after <= budget && !out.stats.over_budget);
        }
        over += out.stats.over_budget as usize;
        t = out.topology;
    }
    assert!(
        t.total_cells() <= budget,
        "still above the budget after 8 regrids"
    );
    println!("{over} regrids ended above the lowered budget before the mesh fitted");
}

#[test]
fn bad_input_is_rejected() {
    let t = Topology::uniform(cube(2, false)).unwrap();
    let cfg = RegridConfig::new(2, Limits::UNLIMITED, Tuning::balanced());
    let short = vec![0.0; 3];
    let e = regrid(
        &t,
        &cfg,
        &RegridInput {
            indicator: &short,
            forced: &[],
            previous: None,
        },
    )
    .unwrap_err();
    assert!(matches!(e, MeshError::InvalidInput(_)), "{e}");
    let mut nan = vec![0.0; t.num_patches()];
    nan[3] = f64::NAN;
    let e = regrid(
        &t,
        &cfg,
        &RegridInput {
            indicator: &nan,
            forced: &[],
            previous: None,
        },
    )
    .unwrap_err();
    assert!(matches!(e, MeshError::InvalidInput(_)), "{e}");
    let mut bad = cfg;
    bad.tuning.target_fraction = 1.5;
    let zero = vec![0.0; t.num_patches()];
    assert!(
        regrid(
            &t,
            &bad,
            &RegridInput {
                indicator: &zero,
                forced: &[],
                previous: None
            }
        )
        .is_err()
    );
    let mut bad = cfg;
    bad.max_level = 30;
    assert!(
        regrid(
            &t,
            &bad,
            &RegridInput {
                indicator: &zero,
                forced: &[],
                previous: None
            }
        )
        .is_err()
    );
}
