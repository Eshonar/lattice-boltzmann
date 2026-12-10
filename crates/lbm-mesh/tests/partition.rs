//! Device ownership: curve order and split points per level, border (halo) lists, moving a
//! split point, rebalancing from measured times, and carrying a partition over a regrid.

mod common;

use std::collections::{BTreeSet, HashMap};

use common::{Rng, checked, cube, describe};
use lbm_mesh::{
    AdaptOptions, ForcedLevel, Limits, Partition, PatchKey, RebalanceOptions, RegridConfig, Role,
    Topology, Tuning, adapt, refine_to_rules,
};

/// A sphere shell refined to `level` in a periodic box: several levels with interfaces.
fn shell(n: u32, level: u8, buffer: u8) -> Topology {
    let base = Topology::uniform(cube(n, true)).unwrap();
    let c = n as f64 / 2.0;
    let radius = n as f64 * 0.3;
    let rule = move |k: PatchKey| -> u8 {
        let (lo, hi) = k.unit_box();
        let (mut near, mut far) = (0.0f64, 0.0f64);
        for a in 0..3 {
            near += (lo[a] - c).max(c - hi[a]).max(0.0).powi(2);
            far += (c - lo[a]).abs().max((c - hi[a]).abs()).powi(2);
        }
        if near.sqrt() <= radius && far.sqrt() >= radius {
            level
        } else {
            0
        }
    };
    let rules: [&ForcedLevel; 1] = [&rule];
    let mut tuning = Tuning::balanced();
    tuning.buffer = buffer;
    let t = refine_to_rules(
        &base,
        &RegridConfig::new(level, Limits::UNLIMITED, tuning),
        &rules,
    )
    .unwrap();
    checked(&t);
    t
}

fn checked_part(part: &Partition, t: &Topology) {
    if let Err(e) = part.check(t) {
        panic!("partition check failed: {e}");
    }
}

#[test]
fn curve_order_and_one_split_point_give_every_patch_an_owner() {
    let t = shell(8, 2, 1);
    println!("mesh:\n{}", describe(&t));
    let part = Partition::by_shares(&t, &[0.75, 0.25], None).unwrap();
    checked_part(&part, &t);
    assert_eq!(part.num_devices(), 2);
    assert_eq!(part.num_levels(), t.num_levels());
    println!(" level  patches  split  device0 real/ghost/covered  device1 real/ghost/covered");
    for l in 0..t.num_levels() {
        let curve = part.curve(l);
        let n = t.level_range(l).len();
        // The curve lists every patch of the level once, in strictly increasing Morton order.
        assert_eq!(curve.len(), n);
        assert!(
            curve
                .windows(2)
                .all(|w| t.morton()[w[0] as usize] < t.morton()[w[1] as usize])
        );
        let mut seen: Vec<u32> = curve.to_vec();
        seen.sort_unstable();
        assert!(seen.iter().copied().eq(t.level_range(l)));
        // One split point: positions below it belong to device 0, the rest to device 1.
        let split = part.split_point(l) as usize;
        assert_eq!(split, (0.75 * n as f64).round() as usize);
        assert_eq!(part.splits(l), &[0, split as u32, n as u32]);
        for (pos, &p) in curve.iter().enumerate() {
            assert_eq!(part.owner(p), (pos >= split) as u8);
        }
        assert_eq!(part.device_patches(l, 0), &curve[..split]);
        assert_eq!(part.device_patches(l, 1), &curve[split..]);
        // Per role the run of a device is a contiguous index range.
        let mut line = format!("{:>6} {:>8} {:>6} ", l, n, split);
        for d in 0..2 {
            let mut total = 0;
            for role in Role::ALL {
                let r = part.device_role_range(&t, l, d, role);
                assert!(
                    r.clone()
                        .all(|p| part.owner(p) == d as u8 && t.role_of(p) == role)
                );
                total += r.len();
                line += &format!(" {:>7}", r.len());
            }
            assert_eq!(total, part.device_patches(l, d).len());
            line += "   ";
        }
        println!("{line}");
    }
    let counts = part.device_counts(&t);
    assert_eq!(counts[0] + counts[1], t.counts());
    let work = part.work();
    println!(
        "work per level-0 step: device 0 {:.0}, device 1 {:.0} (share {:.4})",
        work[0],
        work[1],
        work[0] / (work[0] + work[1])
    );
    assert!((work[0] / (work[0] + work[1]) - 0.75).abs() < 1e-3);

    // A single device owns everything and has no border.
    let single = Partition::single(&t);
    checked_part(&single, &t);
    assert!(single.owners().iter().all(|&o| o == 0));
    assert!((0..t.num_levels()).all(|l| single.halo(&t, l).is_empty()));

    // Weights: only real patches count, so the real patches are split 3:1.
    let weights: Vec<f32> = (0..t.num_patches() as u32)
        .map(|p| (t.role_of(p) == Role::Real) as u8 as f32)
        .collect();
    let weighted = Partition::by_shares(&t, &[3.0, 1.0], Some(&weights)).unwrap();
    checked_part(&weighted, &t);
    for l in 0..t.num_levels() {
        let real0 = weighted.device_role_range(&t, l, 0, Role::Real).len();
        let all = t.real_range(l).len();
        println!("weighted split, level {l}: device 0 holds {real0} of {all} real patches");
        assert!((real0 as f64 - 0.75 * all as f64).abs() <= 1.0);
    }
    assert!(Partition::by_shares(&t, &[], None).is_err());
    assert!(Partition::by_shares(&t, &[1.0, -1.0], None).is_err());
    assert!(Partition::by_shares(&t, &[0.0, 0.0], None).is_err());
}

#[test]
fn halo_lists_match_a_brute_force_scan() {
    let t = shell(8, 2, 1);
    println!(" devices level  patches  border_patches  links  copies(dev0)  copies(dev1)");
    for shares in [
        vec![0.5, 0.5],
        vec![0.9, 0.1],
        vec![0.2, 0.5, 0.3],
        vec![1.0, 0.0],
    ] {
        let part = Partition::by_shares(&t, &shares, None).unwrap();
        checked_part(&part, &t);
        let n = part.num_devices();
        for l in 0..t.num_levels() {
            let halo = part.halo(&t, l);
            // Brute force: every (patch, slot) whose neighbour belongs to another device.
            let mut expected: BTreeSet<(u32, u8)> = BTreeSet::new();
            let mut copies: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
            for p in t.level_range(l) {
                for (s, &q) in t.nbr_of(p).iter().enumerate() {
                    if s != 13 && q >= 0 && part.owner(q as u32) != part.owner(p) {
                        expected.insert((p, s as u8));
                        copies[part.owner(p) as usize].insert(q as u32);
                    }
                }
            }
            let mut got: BTreeSet<(u32, u8)> = BTreeSet::new();
            for link in halo.links(&t, &part) {
                assert_eq!(link.owner, part.owner(link.patch));
                assert_eq!(link.neighbour_owner, part.owner(link.neighbour));
                assert_ne!(link.owner, link.neighbour_owner);
                assert_eq!(
                    t.nbr_of(link.patch)[link.slot as usize],
                    link.neighbour as i32
                );
                assert!(got.insert((link.patch, link.slot)));
            }
            assert_eq!(got, expected, "level {l}");
            // Symmetric: the neighbour lists the patch in the opposite slot.
            for &(p, s) in &got {
                let q = t.nbr_of(p)[s as usize] as u32;
                assert!(got.contains(&(q, 26 - s)), "link {p}/{s} has no mirror");
            }
            // The entries of a device are its own patches in curve order, each listed once.
            let mut listed = 0;
            for (d, expected_copies) in copies.iter().enumerate() {
                let (patches, slots) = halo.of_device(d);
                assert_eq!(patches.len(), slots.len());
                assert!(patches.iter().all(|&p| part.owner(p) == d as u8));
                assert!(
                    slots
                        .iter()
                        .all(|&m| m != 0 && m >> 27 == 0 && (m >> 13) & 1 == 0)
                );
                assert!(
                    patches
                        .windows(2)
                        .all(|w| t.morton()[w[0] as usize] < t.morton()[w[1] as usize])
                );
                listed += patches.len();
                let c = halo.copies_for(&t, d);
                assert!(c.iter().copied().eq(expected_copies.iter().copied()));
            }
            assert_eq!(listed, halo.len());
            if n == 2 {
                println!(
                    "{:>8} {:>5} {:>8} {:>15} {:>6} {:>13} {:>13}   shares {:?}",
                    n,
                    l,
                    t.level_range(l).len(),
                    halo.len(),
                    got.len(),
                    copies[0].len(),
                    copies[1].len(),
                    shares
                );
            }
        }
    }
}

#[test]
fn moving_a_split_point_returns_the_patches_that_change_owner() {
    let t = shell(8, 2, 0);
    let mut part = Partition::by_shares(&t, &[0.5, 0.5], None).unwrap();
    let start = part.clone();
    for l in 0..t.num_levels() {
        let curve = part.curve(l).to_vec();
        let split = part.split_point(l) as usize;
        let n = curve.len();

        // +k: the next k patches of the curve go from device 1 to device 0.
        let k = 5.min(n - split);
        let m = part.move_split(l, k as i64);
        assert_eq!((m.level, m.from, m.to), (l, 1, 0));
        assert_eq!(m.patches, &curve[split..split + k]);
        assert_eq!(part.split_point(l) as usize, split + k);
        assert!(
            m.patches
                .iter()
                .all(|&p| start.owner(p) == 1 && part.owner(p) == 0)
        );
        checked_part(&part, &t);

        // -k: the last k patches of device 0 go to device 1.
        let m = part.move_split(l, -12);
        let back = 12.min(split + k);
        assert_eq!((m.from, m.to), (0, 1));
        assert_eq!(m.patches, &curve[split + k - back..split + k]);
        assert_eq!(part.split_point(l) as usize, split + k - back);
        checked_part(&part, &t);

        // Zero moves nothing.
        let m = part.move_split(l, 0);
        assert!(m.patches.is_empty());

        // The move stops at the ends of the curve.
        let here = part.split_point(l) as usize;
        let m = part.move_split(l, i64::MAX / 4);
        assert_eq!(m.patches, &curve[here..]);
        assert_eq!(part.split_point(l) as usize, n);
        assert!(part.device_patches(l, 1).is_empty());
        let m = part.move_split(l, i64::MIN / 4);
        assert_eq!(m.patches.len(), n);
        assert_eq!(part.split_point(l), 0);
        checked_part(&part, &t);
        println!(
            "level {l}: split {split} of {n}; +{k} moved {k} patches 1->0, -12 moved {back} patches 0->1, clamped moves {} and {n}",
            n - here
        );
        // Other levels are untouched.
        for other in 0..t.num_levels() {
            if other > l {
                assert_eq!(part.splits(other), start.splits(other));
            }
        }
    }
    // The difference to the start is one run per level.
    let diff = start.diff(&part);
    for m in &diff {
        assert_eq!((m.from, m.to), (0, 1));
        assert_eq!(m.patches, start.device_patches(m.level, 0));
    }
    assert_eq!(diff.len(), t.num_levels());

    // Three devices: the second split point moves between device 1 and device 2.
    let mut three = Partition::by_shares(&t, &[1.0, 1.0, 1.0], None).unwrap();
    let before = three.clone();
    let l = t.num_levels() - 1;
    let m = three.shift_split(l, 2, -3);
    assert_eq!((m.from, m.to, m.patches.len()), (1, 2, 3));
    assert_eq!(three.splits(l)[2], before.splits(l)[2] - 3);
    assert_eq!(three.splits(l)[1], before.splits(l)[1]);
    checked_part(&three, &t);
    // It cannot pass the neighbouring split point.
    let m = three.shift_split(l, 2, i64::MIN / 4);
    assert_eq!(three.splits(l)[2], three.splits(l)[1]);
    assert_eq!(m.patches.len() + 3, before.device_patches(l, 1).len());
    checked_part(&three, &t);
}

/// Times a device with the given speed needs for its share of the work.
fn times(part: &Partition, speeds: &[f64]) -> Vec<f64> {
    part.work().iter().zip(speeds).map(|(w, s)| w / s).collect()
}

#[test]
fn rebalance_follows_measured_step_times() {
    let t = shell(8, 2, 1);
    let total: f64 = Partition::single(&t).work()[0];

    // A GPU three times as fast as the CPU, starting from an even split.
    let speeds = [3.0e6, 1.0e6];
    let mut part = Partition::by_shares(&t, &[0.5, 0.5], None).unwrap();
    let opts = RebalanceOptions::default();
    println!("speeds 3:1, relaxation 1, tolerance {}:", opts.tolerance);
    for round in 0..4 {
        let before = part.clone();
        let r = part.rebalance(&times(&part, &speeds), &opts).unwrap();
        checked_part(&part, &t);
        println!(
            "  round {round}: imbalance {:.4} -> predicted {:.4}, moved {} patches, shares {:.4}/{:.4}",
            r.imbalance, r.predicted_imbalance, r.moved, r.shares[0], r.shares[1]
        );
        assert_eq!(
            r.moved,
            r.migrations.iter().map(|m| m.patches.len()).sum::<usize>()
        );
        assert_eq!(r.migrations, before.diff(&part));
        for m in &r.migrations {
            assert!(
                m.patches
                    .iter()
                    .all(|&p| before.owner(p) == m.from && part.owner(p) == m.to)
            );
        }
        if round == 0 {
            // (1/1 - 1/3) / mean(1/1, 1/3) = 1 for an even split.
            assert!((r.imbalance - 1.0).abs() < 0.01);
            assert!((r.speeds[0] / r.speeds[1] - 3.0).abs() < 1e-9);
            assert!(r.moved > 0);
            assert!((r.shares[0] - 0.75).abs() < 2e-3, "share {}", r.shares[0]);
            assert!(r.predicted_imbalance < 0.01);
        } else {
            // Balanced after one round: nothing moves any more.
            assert!(r.imbalance <= opts.tolerance);
            assert_eq!(r.moved, 0);
        }
    }
    // Every level is cut at the same share, so the devices also meet at the fine sub-steps.
    for l in 0..t.num_levels() {
        let n = t.level_range(l).len() as f64;
        let share = part.split_point(l) as f64 / n;
        println!("  level {l}: split at {:.4} of {} patches", share, n);
        assert!((share - 0.75).abs() <= 0.5 / n + 1e-12);
    }

    // Under-relaxation approaches the same split in several rounds.
    let mut part = Partition::by_shares(&t, &[0.5, 0.5], None).unwrap();
    let opts = RebalanceOptions {
        relaxation: 0.5,
        ..RebalanceOptions::default()
    };
    let mut shares = Vec::new();
    for _ in 0..8 {
        let r = part.rebalance(&times(&part, &speeds), &opts).unwrap();
        shares.push(r.shares[0]);
    }
    println!("relaxation 0.5: device-0 share per round {shares:.4?}");
    assert!(shares.windows(2).all(|w| w[1] >= w[0] - 1e-12));
    let last = *shares.last().unwrap();
    assert!(last > 0.72 && last <= 0.75 + 2e-3, "share {last}");

    // Noisy times (10 %) keep the split near the optimum without drifting.
    let mut rng = Rng(5);
    let mut part = Partition::by_shares(&t, &[0.5, 0.5], None).unwrap();
    let opts = RebalanceOptions {
        relaxation: 0.5,
        tolerance: 0.1,
        ..RebalanceOptions::default()
    };
    let mut moved = Vec::new();
    for _ in 0..20 {
        let mut tm = times(&part, &speeds);
        for v in &mut tm {
            *v *= 1.0 + 0.1 * (rng.unit() - 0.5);
        }
        moved.push(part.rebalance(&tm, &opts).unwrap().moved);
    }
    let share = part.work()[0] / total;
    println!("noisy times: patches moved per round {moved:?}, final device-0 share {share:.4}");
    assert!((share - 0.75).abs() < 0.03);
    assert!(
        moved[10..].iter().filter(|&&m| m > 0).count() <= 3,
        "the split keeps moving"
    );

    // Memory: device 0 can hold 60 % of the patches, so it stops there.
    let patches = t.num_patches() as u64;
    let cap = vec![patches * 6 / 10, patches];
    let mut part = Partition::by_shares(&t, &[0.5, 0.5], None).unwrap();
    let opts = RebalanceOptions {
        capacity_patches: Some(cap.clone()),
        ..RebalanceOptions::default()
    };
    let r = part.rebalance(&times(&part, &speeds), &opts).unwrap();
    checked_part(&part, &t);
    let held: Vec<u64> = part.device_counts(&t).iter().map(|c| c.patches()).collect();
    println!(
        "capacity {:?} of {patches} patches: devices hold {:?}, predicted imbalance {:.3}",
        cap, held, r.predicted_imbalance
    );
    // The device is filled to its capacity, and the coarsest levels gave way first: device 0
    // has nothing left on level 0 while the finest level keeps the 3:1 split.
    assert_eq!(held[0], cap[0]);
    assert!(held[1] <= cap[1]);
    assert!(part.device_patches(0, 0).is_empty());
    let finest = t.num_levels() - 1;
    let n_finest = t.level_range(finest).len() as f64;
    assert!((part.split_point(finest) as f64 / n_finest - 0.75).abs() <= 0.5 / n_finest + 1e-12);
    for l in 0..t.num_levels() {
        println!(
            "  level {l}: device 0 holds {} of {} patches",
            part.device_patches(l, 0).len(),
            t.level_range(l).len()
        );
    }
    assert_eq!(
        r.migrations,
        Partition::by_shares(&t, &[0.5, 0.5], None)
            .unwrap()
            .diff(&part)
    );
    let opts = RebalanceOptions {
        capacity_patches: Some(vec![10, 10]),
        ..RebalanceOptions::default()
    };
    assert!(part.rebalance(&times(&part, &speeds), &opts).is_err());

    // Three devices with speeds 4:2:1.
    let speeds = [4.0, 2.0, 1.0];
    let mut part = Partition::by_shares(&t, &[1.0, 1.0, 1.0], None).unwrap();
    let r = part
        .rebalance(&times(&part, &speeds), &RebalanceOptions::default())
        .unwrap();
    checked_part(&part, &t);
    println!(
        "three devices, speeds 4:2:1: shares {:.4?}, predicted imbalance {:.4}, moved {}",
        r.shares, r.predicted_imbalance, r.moved
    );
    for (d, want) in [4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0].iter().enumerate() {
        assert!((r.shares[d] - want).abs() < 2e-3);
    }

    // A device that has no patches yet takes the mean speed and receives work.
    let mut part = Partition::by_shares(&t, &[1.0, 0.0], None).unwrap();
    let r = part
        .rebalance(&[1.0, 0.0], &RebalanceOptions::default())
        .unwrap();
    assert!((r.shares[1] - 0.5).abs() < 2e-3 && r.moved > 0);
    assert!(
        part.rebalance(&[1.0], &RebalanceOptions::default())
            .is_err()
    );
    assert!(
        part.rebalance(&[1.0, f64::NAN], &RebalanceOptions::default())
            .is_err()
    );
}

/// Cost of one level-0 step: sum over levels of 2^l * max over devices of (patches / speed).
fn step_cost(part: &Partition, speed: &dyn Fn(usize, usize) -> f64) -> f64 {
    (0..part.num_levels())
        .map(|l| {
            let slowest = (0..part.num_devices())
                .map(|d| part.device_patches(l, d).len() as f64 / speed(l, d))
                .fold(0.0, f64::max);
            (1u64 << l) as f64 * slowest
        })
        .sum()
}

#[test]
fn levels_are_rebalanced_one_by_one_from_their_own_times() {
    let t = shell(8, 2, 1);
    // The GPU gains more on large levels: 1.5x, 3x and 6x the CPU on levels 0, 1 and 2.
    let ratio = [1.5, 3.0, 6.0];
    let speed = |l: usize, d: usize| if d == 0 { ratio[l] } else { 1.0 };
    let level_times = |part: &Partition, l: usize| -> Vec<f64> {
        (0..2)
            .map(|d| part.device_patches(l, d).len() as f64 / speed(l, d))
            .collect()
    };
    let mut part = Partition::by_shares(&t, &[0.5, 0.5], None).unwrap();
    let even_cost = step_cost(&part, &speed);
    let opts = RebalanceOptions::default();
    println!(" level  gpu/cpu speed  imbalance  predicted  moved  gpu share  optimum");
    for (l, &gpu_gain) in ratio.iter().enumerate() {
        let before = part.clone();
        let r = part
            .rebalance_level(l, &level_times(&part, l), &opts)
            .unwrap();
        checked_part(&part, &t);
        let want = gpu_gain / (gpu_gain + 1.0);
        println!(
            "{:>6} {:>14.1} {:>10.4} {:>10.4} {:>6} {:>10.4} {:>8.4}",
            l, gpu_gain, r.imbalance, r.predicted_imbalance, r.moved, r.shares[0], want
        );
        assert_eq!(r.migrations, before.diff(&part));
        assert!(r.migrations.iter().all(|m| m.level == l));
        assert!((r.speeds[0] / r.speeds[1] - gpu_gain).abs() < 1e-9);
        assert!((r.shares[0] - want).abs() <= 0.5 / t.level_range(l).len() as f64 + 1e-12);
        // Only this level moved.
        for other in 0..t.num_levels() {
            if other != l {
                assert_eq!(part.splits(other), before.splits(other));
            }
        }
        // Balanced now: a second call moves nothing.
        let again = part
            .rebalance_level(l, &level_times(&part, l), &opts)
            .unwrap();
        assert_eq!(again.moved, 0);
    }
    let level_cost = step_cost(&part, &speed);
    // One share for all levels, from the summed times, for comparison.
    let mut global = Partition::by_shares(&t, &[0.5, 0.5], None).unwrap();
    for _ in 0..6 {
        let times: Vec<f64> = (0..2)
            .map(|d| {
                (0..t.num_levels())
                    .map(|l| (1u64 << l) as f64 * level_times(&global, l)[d])
                    .sum()
            })
            .collect();
        global.rebalance(&times, &opts).unwrap();
    }
    let global_cost = step_cost(&global, &speed);
    println!(
        "cost of one coarse step (sum of 2^l * slowest device): even split {even_cost:.0}, one share for all levels {global_cost:.0}, per-level split {level_cost:.0}"
    );
    assert!(level_cost < global_cost && global_cost < even_cost);

    // A limit on the shift per call: the split creeps to the same place.
    let mut part = Partition::by_shares(&t, &[0.5, 0.5], None).unwrap();
    let opts = RebalanceOptions {
        max_shift: Some(300),
        ..RebalanceOptions::default()
    };
    let l = 2;
    let goal = (6.0 / 7.0 * t.level_range(l).len() as f64).round() as u32;
    let mut calls = 0;
    loop {
        let before = part.split_point(l);
        let r = part
            .rebalance_level(l, &level_times(&part, l), &opts)
            .unwrap();
        assert!(
            r.moved <= 300,
            "{} patches moved with a limit of 300",
            r.moved
        );
        assert_eq!(r.moved as u32, part.split_point(l) - before);
        calls += 1;
        if r.moved == 0 {
            break;
        }
        assert!(calls < 100);
    }
    println!(
        "max_shift 300: split of level {l} went from {} to {} (optimum {goal}) in {calls} calls",
        t.level_range(l).len() / 2,
        part.split_point(l)
    );
    // It stops inside the tolerance band around the optimum.
    let tm = level_times(&part, l);
    assert!((tm[0] - tm[1]).abs() / (0.5 * (tm[0] + tm[1])) <= opts.tolerance);
    assert!(part.rebalance_level(9, &[1.0, 1.0], &opts).is_err());
}

#[test]
fn capacity_is_fitted_from_the_coarsest_level() {
    let t = shell(8, 2, 1);
    let patches = t.num_patches() as u64;
    let per_level: Vec<usize> = (0..t.num_levels())
        .map(|l| t.level_range(l).len())
        .collect();
    // Device 0 holds everything but may keep only 80 % / 30 % / nothing.
    for fraction in [0.8, 0.3, 0.0] {
        let mut part = Partition::by_shares(&t, &[1.0, 0.0], None).unwrap();
        let before = part.clone();
        let cap = [(fraction * patches as f64) as u64, patches];
        let moved = part.fit_capacity(&cap).unwrap();
        checked_part(&part, &t);
        assert_eq!(moved, before.diff(&part));
        let held: Vec<usize> = (0..t.num_levels())
            .map(|l| part.device_patches(l, 0).len())
            .collect();
        println!(
            "capacity {:>5} of {patches}: device 0 keeps {held:?} of {per_level:?} patches per level",
            cap[0]
        );
        assert_eq!(held.iter().sum::<usize>() as u64, cap[0]);
        // A level gives patches away only when every coarser level has given all of its own.
        for l in 1..t.num_levels() {
            if held[l] < per_level[l] {
                assert!(
                    held[..l].iter().all(|&h| h == 0),
                    "level {l} gave way before a coarser one"
                );
            }
        }
        // Enough room: nothing moves.
        assert!(part.fit_capacity(&cap).unwrap().is_empty());
    }
    // Three devices: the surplus of the last one travels down the list to the device with room.
    let mut part = Partition::by_shares(&t, &[0.1, 0.1, 0.8], None).unwrap();
    let cap = [patches, patches / 5, patches / 5];
    part.fit_capacity(&cap).unwrap();
    checked_part(&part, &t);
    let held: Vec<u64> = part.device_counts(&t).iter().map(|c| c.patches()).collect();
    println!("three devices, capacity {cap:?}: devices hold {held:?}");
    assert!((0..3).all(|d| held[d] <= cap[d]));
    assert_eq!(held.iter().sum::<u64>(), patches);
    assert!(part.fit_capacity(&[1, 1, 1]).is_err());
    assert!(part.fit_capacity(&[patches, patches]).is_err());
}

#[test]
fn a_partition_is_carried_over_a_regrid() {
    let mut t = shell(8, 2, 0);
    let mut part = Partition::by_shares(&t, &[0.7, 0.3], None).unwrap();
    let mut rng = Rng(11);
    println!(" step  patches  survivors  kept_owner  children_with_parent_owner  device-0 share");
    for step in 0..10 {
        // Random marks: refine near a moving point, merge elsewhere.
        let c = [rng.unit() * 8.0, rng.unit() * 8.0, rng.unit() * 8.0];
        let mut refine = vec![false; t.num_patches()];
        let mut coarsen = vec![false; t.num_patches()];
        for l in 0..t.num_levels() {
            for p in t.real_range(l) {
                let x = t.key(p).unit_centre();
                let d = (0..3).map(|a| (x[a] - c[a]).powi(2)).sum::<f64>().sqrt();
                refine[p as usize] = d < 1.5;
                coarsen[p as usize] = d > 3.0 && step % 2 == 1;
            }
        }
        let opts = AdaptOptions {
            max_level: 3,
            min_level: 1,
            buffer: 1,
        };
        let out = adapt(&t, &opts, &refine, &coarsen).unwrap();
        let new = out.topology;
        checked(&new);
        let carried = part.carry_over(&t, &new);
        checked_part(&carried, &new);

        // A patch that exists before and after (same level and position, any role) keeps its
        // owner, so its field data does not move.
        let mut old_owner: HashMap<PatchKey, u8> = HashMap::new();
        for p in 0..t.num_patches() as u32 {
            old_owner.insert(t.key(p), part.owner(p));
        }
        let (mut survivors, mut kept) = (0usize, 0usize);
        let (mut children, mut with_parent) = (0usize, 0usize);
        for p in 0..new.num_patches() as u32 {
            let key = new.key(p);
            if let Some(&o) = old_owner.get(&key) {
                survivors += 1;
                kept += (carried.owner(p) == o) as usize;
            } else if key.level as usize >= t.num_levels() {
                // A level that did not exist: its patches follow the finest old level.
                children += 1;
                let mut up = key;
                while up.level as usize >= t.num_levels() {
                    up = up.parent().unwrap();
                }
                if let Some(&o) = old_owner.get(&up) {
                    with_parent += (carried.owner(p) == o) as usize;
                } else {
                    children -= 1;
                }
            }
        }
        let work = carried.work();
        println!(
            "{:>5} {:>8} {:>10} {:>11} {:>16} of {:<8} {:>10.4}",
            step,
            new.num_patches(),
            survivors,
            kept,
            with_parent,
            children,
            work[0] / (work[0] + work[1])
        );
        assert_eq!(kept, survivors, "a surviving patch changed its owner");
        assert_eq!(
            with_parent, children,
            "a patch of a new level left the device of its ancestor"
        );
        t = new;
        part = carried;
    }
}

#[test]
fn cross_level_lists_name_inputs_on_other_devices() {
    let t = shell(8, 2, 1);
    let part = Partition::by_shares(&t, &[0.5, 0.5], None).unwrap();
    println!(" level  ghosts  ghost_inputs_on_other_device  covered  children_on_other_device");
    for l in 0..t.num_levels() {
        let x = part.cross_level(&t, l);
        // Restriction inputs: children of covered patches owned by another device.
        let mut expected = BTreeSet::new();
        for c in t.covered_range(l) {
            for &q in t.children_of(c) {
                if part.owner(q as u32) != part.owner(c) {
                    expected.insert([c, q as u32]);
                }
            }
        }
        let got: BTreeSet<[u32; 2]> = x.covered_needs.iter().copied().collect();
        assert_eq!(got, expected);
        assert_eq!(got.len(), x.covered_needs.len());
        // Reconstruction inputs: the coarse source and its neighbours.
        let mut expected = BTreeSet::new();
        for g in t.ghost_range(l) {
            let src = t.ghost_source_of(g);
            assert_eq!(t.key(src), t.key(g).parent().unwrap());
            for &q in t.nbr_of(src) {
                if q >= 0 && part.owner(q as u32) != part.owner(g) {
                    expected.insert([g, q as u32]);
                }
            }
        }
        let got: BTreeSet<[u32; 2]> = x.ghost_needs.iter().copied().collect();
        assert_eq!(got, expected);
        println!(
            "{:>6} {:>7} {:>29} {:>8} {:>25}",
            l,
            t.ghost_range(l).len(),
            x.ghost_needs.len(),
            t.covered_range(l).len(),
            x.covered_needs.len()
        );
    }
    let single = Partition::single(&t);
    for l in 0..t.num_levels() {
        let x = single.cross_level(&t, l);
        assert!(x.ghost_needs.is_empty() && x.covered_needs.is_empty());
    }
}
