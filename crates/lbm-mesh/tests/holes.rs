//! Meshes of which a part holds no grid: construction, adaptation next to the absent
//! positions, device ownership and serialisation.

mod common;

use common::{Rng, checked, cube, describe, options};
use lbm_mesh::{
    Bands, Domain, FORMAT_VERSION, Limits, MeshError, Partition, PatchKey, Pinned,
    RebalanceOptions, RegridConfig, RegridInput, Role, Topology, Tuning, adapt, adapt_pinned,
    check_pinned, check_transfer, regrid,
};

/// A box with a ball cut out of it: the wall band on level `level`, no grid inside.
fn ball_mesh(n: u32, periodic: bool, c: [f64; 3], r: f64, level: u8) -> (Topology, Bands) {
    let range = move |k: PatchKey| -> (f64, f64) {
        let (lo, hi) = k.unit_box();
        let (mut near, mut far) = (0.0f64, 0.0f64);
        for a in 0..3 {
            near += (lo[a] - c[a]).max(c[a] - hi[a]).max(0.0).powi(2);
            far += (c[a] - lo[a]).abs().max((c[a] - hi[a]).abs()).powi(2);
        }
        (near.sqrt(), far.sqrt())
    };
    let touches = move |k: PatchKey| {
        let (near, far) = range(k);
        near <= r && r <= far
    };
    let absent = move |k: PatchKey| range(k).1 < r;
    let walls = [Pinned {
        level,
        margin: 2,
        solid_margin: 2,
        touches: &touches,
        absent: Some(&absent),
    }];
    let bands = Bands::build(cube(n, periodic), &walls).expect("bands");
    let t = bands.base().clone();
    checked(&t);
    assert!(t.has_holes());
    (t, bands)
}

/// The wall band of a ball cut back on the solid side (`Pinned::solid_margin` 2, 1, 0): the
/// mesh keeps the refinement of the whole band, the band patches that lie entirely in the
/// ball beyond the solid margin become absent, and nothing else changes. With 0 the wall
/// patches border absent positions, which the solver treats as solid at rest.
///
/// A cautious `absent` rule (the circumscribed sphere of the box inside the ball, as
/// `lbm_geom::Surface::patch_side` decides) says no for boxes whose eight children it calls
/// solid; such eight siblings become one absent parent.
#[test]
fn a_band_cut_back_on_the_solid_side() {
    println!(
        " box  periodic level cautious solid  real  covered  ghost  holes  merged  wall slots at absent  absent volume"
    );
    let mut merged_any = 0usize;
    for (n, periodic, c, r, level, cautious) in [
        (6u32, false, [2.7, 3.1, 3.2], 1.6, 2u8, false),
        (4, true, [0.3, 3.8, 2.0], 1.3, 2, false),
        (6, false, [3.0, 3.0, 3.0], 2.2, 3, false),
        (6, false, [2.7, 3.1, 3.2], 1.6, 2, true),
        (6, false, [3.0, 3.0, 3.0], 2.2, 3, true),
    ] {
        let range = move |k: PatchKey| -> (f64, f64) {
            let (lo, hi) = k.unit_box();
            let (mut near, mut far) = (0.0f64, 0.0f64);
            for a in 0..3 {
                near += (lo[a] - c[a]).max(c[a] - hi[a]).max(0.0).powi(2);
                far += (c[a] - lo[a]).abs().max((c[a] - hi[a]).abs()).powi(2);
            }
            (near.sqrt(), far.sqrt())
        };
        let touches = move |k: PatchKey| {
            let (near, far) = range(k);
            near <= r && r <= far
        };
        let absent = move |k: PatchKey| {
            if cautious {
                let (lo, hi) = k.unit_box();
                let mut d = 0.0f64;
                for a in 0..3 {
                    d += (0.5 * (lo[a] + hi[a]) - c[a]).powi(2);
                }
                d.sqrt() + 0.5 * 3f64.sqrt() * (hi[0] - lo[0]) < r
            } else {
                range(k).1 < r
            }
        };
        let wall = |solid_margin: u8| Pinned {
            level,
            margin: 2,
            solid_margin,
            touches: &touches,
            absent: Some(&absent),
        };
        let whole = Bands::build(cube(n, periodic), &[wall(2)])
            .expect("bands")
            .base()
            .clone();
        let mut last_real = u64::MAX;
        for solid in [2u8, 1, 0] {
            let bands = Bands::build(cube(n, periodic), &[wall(solid)]).expect("bands");
            let t = bands.base().clone();
            let rep = checked(&t);
            let pin = check_pinned(&t, &[wall(solid)])
                .unwrap_or_else(|e| panic!("solid margin {solid}: {e}"));
            let merged = t.holes().iter().filter(|k| !absent(**k)).count();
            merged_any += merged;
            println!(
                "{n:>2}^3 {periodic:>9} {level:>5} {cautious:>8} {solid:>5} {:>5} {:>8} {:>6} {:>6} {merged:>7} {:>21} {:>14.4}",
                rep.counts.real,
                rep.counts.covered,
                rep.counts.ghost,
                pin.holes,
                pin.wall_absent_slots,
                pin.absent_volume
            );
            // Nothing new: every real patch is one of the whole band's mesh. What is gone lies
            // entirely in the ball and is absent.
            for k in t.leaves() {
                let p = whole.find(k).expect("a patch of the whole band's mesh");
                assert_eq!(whole.role_of(p), Role::Real, "{k:?}");
            }
            for k in whole.leaves() {
                if t.find(k).is_none_or(|p| t.role_of(p) != Role::Real) {
                    assert!(t.is_absent(k) && absent(k), "solid {solid}: {k:?} is gone");
                }
            }
            if solid == 2 {
                assert_eq!(merged, 0, "no merging without left-out positions");
            }
            // The band keeps no patch entirely in the ball farther than the solid margin.
            if solid == 0 {
                assert!(
                    bands
                        .band(level as usize)
                        .iter()
                        .all(|&m| !absent(PatchKey::from_morton(level, m)))
                );
                assert!(pin.wall_absent_slots > 0);
            } else {
                assert_eq!(pin.wall_absent_slots, 0);
            }
            assert!(rep.counts.real <= last_real);
            last_real = rep.counts.real;

            // Adaptation keeps the band, the absent positions and the check.
            let mut rng = Rng(77 + solid as u64 + n as u64);
            let mut a = t.clone();
            // Fewer steps on level 3: the check evaluates the rules for every real patch.
            for step in 0..if level >= 3 { 3 } else { 12 } {
                let np = a.num_patches();
                let p_refine = [0.05, 0.2, 0.0][step % 3];
                let p_coarsen = [0.5, 0.1, 1.0][step % 3];
                let refine: Vec<bool> = (0..np as u32)
                    .map(|p| a.role_of(p) == Role::Real && rng.chance(p_refine))
                    .collect();
                let coarsen: Vec<bool> = (0..np).map(|_| rng.chance(p_coarsen)).collect();
                let out = adapt_pinned(
                    &a,
                    &options(level + 1, (step % 2) as u8),
                    &refine,
                    &coarsen,
                    &bands,
                )
                .unwrap_or_else(|e| panic!("solid {solid}, step {step}: {e}"));
                checked(&out.topology);
                check_pinned(&out.topology, &[wall(solid)])
                    .unwrap_or_else(|e| panic!("solid {solid}, step {step}: {e}"));
                assert_eq!(out.topology.holes(), t.holes());
                a = out.topology;
            }
        }
        assert!(last_real < whole.counts().real);
    }
    assert!(merged_any > 0, "the cautious rule should need merged holes");
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn reseal(bytes: &mut [u8]) {
    let n = bytes.len() - 8;
    let sum = fnv1a(&bytes[..n]);
    bytes[n..].copy_from_slice(&sum.to_le_bytes());
}

/// A covered patch whose children are absent except one refined child: the leaf next to the
/// covered patch faces only absent children, so the refined child has no leaf next to it. It
/// is still kept as covered, because the covered parent holds the mean of its children. (Found
/// with the inside of a thin wing removed: `Bands::build` failed with "child 0 of the covered
/// patch ... is not kept".)
#[test]
fn a_refined_child_of_a_covered_patch_without_a_leaf_next_to_it() {
    // 2x1x1 box. Level-0 patch 0 is a leaf; patch 1 is refined, its octant 1 (away from patch
    // 0) refined again into eight leaves, its seven other octants absent.
    let domain = Domain::new([2, 1, 1], [false; 3]).unwrap();
    let b = PatchKey::new(0, 1, 0, 0);
    let c = b.child(1);
    let mut leaves = vec![PatchKey::new(0, 0, 0, 0)];
    leaves.extend((0..8).map(|o| c.child(o)));
    let holes: Vec<PatchKey> = (0..8).filter(|&o| o != 1).map(|o| b.child(o)).collect();
    let t = Topology::from_leaves_with_holes(domain, &leaves, &holes).expect("valid mesh");
    let rep = checked(&t);
    assert_eq!(
        (rep.counts.real, rep.counts.ghost, rep.counts.covered),
        (9, 0, 2)
    );
    // b is covered because patch 0 is a leaf next to it; c only because b is covered.
    let pb = t.find(b).unwrap();
    let pc = t.find(c).unwrap();
    assert_eq!(
        (t.role_of(pb), t.role_of(pc)),
        (Role::Covered, Role::Covered)
    );
    let kids = t.children_of(pb);
    for (o, &k) in kids.iter().enumerate() {
        assert_eq!(k >= 0, o == 1, "child {o} of b: {k}");
    }
    assert_eq!(kids[1], pc as i32);
    assert!(t.children_of(pc).iter().all(|&k| k >= 0));
}

#[test]
fn a_hole_made_by_hand() {
    // 2x1x1 box, patch 0 refined, its octant 3 absent; and patch 1 absent altogether.
    let domain = Domain::new([2, 1, 1], [false; 3]).unwrap();
    let hole = PatchKey::new(1, 1, 1, 0);
    let leaves: Vec<PatchKey> = (0..8)
        .map(|o| PatchKey::new(0, 0, 0, 0).child(o))
        .filter(|k| *k != hole)
        .collect();
    let t = Topology::from_leaves_with_holes(domain, &leaves, &[hole, PatchKey::new(0, 1, 0, 0)])
        .unwrap();
    let rep = checked(&t);
    print!("{}", describe(&t));
    assert_eq!(t.num_levels(), 2);
    assert_eq!(
        (rep.counts.real, rep.counts.ghost, rep.counts.covered),
        (7, 0, 0)
    );
    assert_eq!(rep.holes, 2);
    assert_eq!(t.holes(), vec![PatchKey::new(0, 1, 0, 0), hole]);
    assert_eq!(t.absent_volume(), 1.125);
    // Level 0 holds no patch at all, level 1 seven real ones.
    assert_eq!(t.level_range(0).len(), 0);
    assert_eq!(t.real_range(1).len(), 7);
    // Absent: the hole, everything inside it, nothing else.
    assert!(t.is_absent(hole) && t.is_absent(hole.child(5)));
    assert!(t.is_absent(PatchKey::new(1, 2, 0, 0)) && t.is_absent(PatchKey::new(0, 1, 0, 0)));
    assert!(!t.is_absent(PatchKey::new(0, 0, 0, 0)) && !t.is_absent(PatchKey::new(1, 0, 1, 0)));
    assert_eq!(t.find(hole), None);
    assert_eq!(t.locate([0.75, 0.75, 0.25]), None);
    assert_eq!(t.locate([1.5, 0.5, 0.5]), None);
    assert!(t.locate([0.25, 0.75, 0.25]).is_some());
    // Neighbours that point into a hole are -1, like those outside the box.
    let p = t.find(PatchKey::new(1, 0, 1, 0)).unwrap();
    assert_eq!(t.nbr_of(p)[14], -1, "+x is the hole");
    assert_eq!(t.nbr_of(p)[12], -1, "-x is outside the box");
    let q = t.find(PatchKey::new(1, 1, 0, 0)).unwrap();
    assert_eq!(t.nbr_of(q)[14], -1, "+x is the absent level-0 patch");
    assert_eq!(t.nbr_of(q)[16], -1, "+y is the hole");
    assert_eq!(
        t.nbr_of(q)[12],
        t.find(PatchKey::new(1, 0, 0, 0)).unwrap() as i32
    );
    println!(
        "2x1x1 box with 9/8 of a patch absent: {} real patches, {} empty slots at absent positions, {} at the box faces",
        rep.counts.real, rep.absent_slots, rep.boundary_slots
    );

    // Refining next to the hole creates all eight children; nothing appears in the hole.
    let mut refine = vec![false; t.num_patches()];
    refine[q as usize] = true;
    let none = vec![false; t.num_patches()];
    let out = adapt(&t, &options(3, 0), &refine, &none).unwrap();
    checked(&out.topology);
    check_transfer(&t, &out.topology, &out.transfer).unwrap();
    assert_eq!(out.topology.real_range(2).len(), 8);
    assert_eq!(out.topology.holes(), t.holes());
    // The siblings of a hole are never merged: the group is not complete.
    let all = vec![true; out.topology.num_patches()];
    let none = vec![false; out.topology.num_patches()];
    let back = adapt(&out.topology, &options(3, 0), &none, &all).unwrap();
    checked(&back.topology);
    assert_eq!(back.coarsened_groups, 1);
    assert_eq!(back.topology, t);
    let again = adapt(&t, &options(3, 0), &[false; 7], &[true; 7]).unwrap();
    assert_eq!(again.coarsened_groups, 0);
    assert!(again.transfer.is_identity());
}

#[test]
fn invalid_holes_are_refused() {
    let domain = Domain::new([2, 1, 1], [false; 3]).unwrap();
    let root = PatchKey::new(0, 0, 0, 0);
    let other = PatchKey::new(0, 1, 0, 0);
    let children: Vec<PatchKey> = (0..8).map(|o| root.child(o)).collect();
    let refused = |leaves: &[PatchKey], holes: &[PatchKey], needle: &str| {
        let e = Topology::from_leaves_with_holes(domain, leaves, holes).expect_err(needle);
        let text = e.to_string();
        println!("refused: {text}");
        assert!(matches!(e, MeshError::InvalidLeaves(_)), "{text}");
        assert!(text.contains(needle), "expected `{needle}` in `{text}`");
    };
    // Eight sibling holes are one hole of the level above.
    let finer: Vec<PatchKey> = (0..8).map(|o| other.child(o)).collect();
    refused(
        &finer,
        &children,
        "must be one absent position of the level above",
    );
    refused(&[other], &children, "below the finest leaves");
    // A position that is both.
    refused(&[root, other], &[other], "both a leaf and absent");
    // A hole inside a leaf, and a leaf inside a hole.
    refused(&[root, other], &[children[2]], "below the finest leaves");
    let mut both: Vec<PatchKey> = children.clone();
    both.remove(2);
    both.extend([root, other]);
    refused(&both, &[children[2]], "holds finer nodes");
    let mut leaves = children.clone();
    leaves.push(other);
    refused(&leaves, &[root], "holds finer nodes");
    // Something missing: neither leaf nor hole.
    refused(&children[1..], &[other], "incomplete sibling group");
    refused(&[root], &[], "do not tile");
    // Outside the box, twice the same, nothing left.
    refused(
        &[root, other],
        &[PatchKey::new(0, 2, 0, 0)],
        "outside the box",
    );
    refused(&[root], &[other, other], "not unique and sorted");
    refused(&[], &[root, other], "no leaves");
    // The plain constructor still demands a full cover.
    let e = Topology::from_leaves(domain, &[root]).expect_err("half a box");
    assert!(matches!(e, MeshError::InvalidLeaves(_)));
}

/// Random marks on a mesh with a hole, without any band: whatever is refined or merged next
/// to the absent region, the invariants hold and the hole stays as it is.
#[test]
fn random_adaptation_next_to_holes() {
    println!(" box      periodic  steps  refined  merged  patches min..max  absent slots min..max");
    for (n, periodic, c, r, level) in [
        (6u32, false, [2.7, 3.1, 3.2], 1.6, 2u8),
        (4, true, [0.3, 3.8, 2.0], 1.3, 2),
        (4, false, [0.0, 0.0, 0.0], 2.2, 2),
    ] {
        let (base, _) = ball_mesh(n, periodic, c, r, level);
        let holes = base.holes();
        let volume = base.absent_volume();
        let mut rng = Rng(1000 + n as u64 + level as u64);
        let mut t = base.clone();
        let (mut refined, mut merged) = (0usize, 0usize);
        let (mut pmin, mut pmax) = (usize::MAX, 0usize);
        let (mut smin, mut smax) = (u64::MAX, 0u64);
        let steps = 30;
        for step in 0..steps {
            let np = t.num_patches();
            let p_refine = [0.02, 0.1, 0.0, 0.3][step % 4];
            let p_coarsen = [0.5, 0.2, 1.0, 0.0][step % 4];
            let refine: Vec<bool> = (0..np as u32)
                .map(|p| t.role_of(p) == Role::Real && rng.chance(p_refine))
                .collect();
            let coarsen: Vec<bool> = (0..np).map(|_| rng.chance(p_coarsen)).collect();
            let out = adapt(&t, &options(level + 1, (step % 3) as u8), &refine, &coarsen)
                .unwrap_or_else(|e| panic!("step {step}: {e}"));
            let rep = checked(&out.topology);
            if let Err(e) = check_transfer(&t, &out.topology, &out.transfer) {
                panic!("step {step}: transfer check failed: {e}");
            }
            assert_eq!(out.topology.holes(), holes, "step {step}");
            assert_eq!(out.topology.absent_volume(), volume);
            refined += out.refined;
            merged += out.coarsened_groups;
            pmin = pmin.min(out.topology.num_patches());
            pmax = pmax.max(out.topology.num_patches());
            smin = smin.min(rep.absent_slots);
            smax = smax.max(rep.absent_slots);
            t = out.topology;
        }
        println!(
            "{n:>2}^3 {periodic:>10} {steps:>6} {refined:>8} {merged:>7} {pmin:>8}..{pmax:<8} {smin:>8}..{smax}"
        );
        assert!(refined > 0 && merged > 0);
        assert!(smin > 0);
    }
}

/// The budget counts the patches that exist: absent positions cost nothing.
#[test]
fn the_budget_counts_only_what_exists() {
    let (t, bands) = ball_mesh(8, false, [4.0, 4.0, 4.0], 2.6, 3);
    let full = {
        let range = |k: PatchKey| -> (f64, f64) {
            let (lo, hi) = k.unit_box();
            let (mut near, mut far) = (0.0f64, 0.0f64);
            for a in 0..3 {
                near += (lo[a] - 4.0).max(4.0 - hi[a]).max(0.0).powi(2);
                far += (4.0 - lo[a]).abs().max((4.0 - hi[a]).abs()).powi(2);
            }
            (near.sqrt(), far.sqrt())
        };
        let touches = move |k: PatchKey| {
            let (near, far) = range(k);
            near <= 2.6 && 2.6 <= far
        };
        Bands::build(
            cube(8, false),
            &[Pinned {
                level: 3,
                margin: 2,
                solid_margin: 2,
                touches: &touches,
                absent: None,
            }],
        )
        .unwrap()
    };
    println!(
        "ball of radius 2.6 in 8^3: {} cells with the interior, {} without ({} absent positions, {:.2} level-0 patches)",
        full.min_cells(),
        t.total_cells(),
        t.holes().len(),
        t.absent_volume()
    );
    assert!(t.total_cells() < full.min_cells());
    assert_eq!(bands.min_cells(), t.total_cells());

    // A plain regrid on the mesh with holes: the count of the planner is the count of the mesh.
    let mut rng = Rng(9);
    let cfg = RegridConfig::new(
        4,
        Limits::cells(t.total_cells() * 3 / 2),
        Tuning::balanced(),
    );
    let mut topo = t.clone();
    for _ in 0..4 {
        let ind: Vec<f64> = (0..topo.num_patches()).map(|_| rng.unit()).collect();
        let out = regrid(
            &topo,
            &cfg,
            &RegridInput {
                indicator: &ind,
                forced: &[],
                previous: None,
            },
        )
        .unwrap();
        checked(&out.topology);
        check_transfer(&topo, &out.topology, &out.transfer).unwrap();
        assert_eq!(out.stats.cells_after, out.topology.total_cells());
        assert_eq!(out.stats.counts_after, out.topology.counts());
        assert!(out.stats.cells_after <= out.stats.budget_cells);
        for &(_, cells) in &out.stats.trace {
            assert!(cells >= 64);
        }
        assert_eq!(out.topology.holes(), t.holes());
        topo = out.topology;
    }
    println!(
        "4 regrids with budget {}: {} cells at the end",
        cfg.limits.budget_cells(),
        topo.total_cells()
    );
}

#[test]
fn device_ownership_with_holes() {
    let (t, _) = ball_mesh(8, false, [3.6, 4.2, 4.0], 2.2, 3);
    println!("mesh:\n{}", describe(&t));
    for devices in [1usize, 2, 3] {
        let shares = vec![1.0 / devices as f64; devices];
        let part = Partition::by_shares(&t, &shares, None).unwrap();
        part.check(&t)
            .unwrap_or_else(|e| panic!("{devices} devices: {e}"));
        let counts = part.device_counts(&t);
        let total = counts
            .iter()
            .fold(lbm_mesh::Counts::default(), |a, b| a + *b);
        assert_eq!(total, t.counts());
        let mut links = 0usize;
        for l in 0..t.num_levels() {
            // Restriction inputs on other devices: an absent child (-1) of a covered patch is
            // none (cross_level once read the owner at index -1 and panicked).
            let x = part.cross_level(&t, l);
            let mut covered = Vec::new();
            let first = t.covered_range(l).start;
            for (i, ch) in t.covered_children(l).chunks(8).enumerate() {
                let c = first + i as u32;
                for &q in ch {
                    if q >= 0 && part.owner(q as u32) != part.owner(c) {
                        covered.push([c, q as u32]);
                    }
                }
            }
            assert_eq!(x.covered_needs, covered, "{devices} devices, level {l}");
            // The curve lists the patches that exist, in Morton order; holes are simply not
            // on it.
            let curve = part.curve(l);
            assert_eq!(curve.len(), t.level_range(l).len());
            assert!(
                curve
                    .windows(2)
                    .all(|w| t.morton()[w[0] as usize] < t.morton()[w[1] as usize])
            );
            let halo = part.halo(&t, l);
            for link in halo.links(&t, &part) {
                // A border link joins two existing patches of different owners.
                assert!((link.patch as usize) < t.num_patches());
                assert!((link.neighbour as usize) < t.num_patches());
                assert_eq!(part.owner(link.patch), link.owner);
                assert_eq!(part.owner(link.neighbour), link.neighbour_owner);
                assert_ne!(link.owner, link.neighbour_owner);
                links += 1;
            }
        }
        if devices == 1 {
            assert_eq!(links, 0);
        } else {
            assert!(links > 0);
        }

        // Capacity and rebalancing work on the patches that exist.
        let per_device: Vec<u64> = counts.iter().map(|c| c.patches()).collect();
        let mut part2 = part.clone();
        let moved = part2.fit_capacity(&per_device).unwrap();
        assert!(moved.is_empty(), "the present split already fits");
        if devices > 1 {
            let mut tight = per_device.clone();
            tight[0] -= tight[0] / 10;
            tight[devices - 1] += per_device[0];
            let moved = part2.fit_capacity(&tight).unwrap();
            part2.check(&t).unwrap();
            assert!(!moved.is_empty());
            let after: Vec<u64> = part2
                .device_counts(&t)
                .iter()
                .map(|c| c.patches())
                .collect();
            assert!(
                after.iter().zip(&tight).all(|(a, cap)| a <= cap),
                "{after:?} {tight:?}"
            );
            let times: Vec<f64> = (0..devices).map(|d| 1.0 + d as f64).collect();
            let rb = part2
                .rebalance(&times, &RebalanceOptions::default())
                .unwrap();
            part2.check(&t).unwrap();
            println!(
                "{devices} devices: {links} border links, capacity fit moved {} runs, rebalance moved {} patches (imbalance {:.3} -> {:.3})",
                moved.len(),
                rb.moved,
                rb.imbalance,
                rb.predicted_imbalance
            );
        }
    }
}

/// Covered patches next to the absent positions can have absent children (-1 in
/// `Topology::covered_children`): `Partition::cross_level` names no restriction input for
/// them (it once read the owner at index -1 and panicked).
#[test]
fn cross_level_skips_absent_children() {
    let mut absent_children = 0usize;
    for (n, periodic, c, r, level, solid_margin) in [
        (4u32, true, [0.3, 3.8, 2.0], 1.3, 3u8, 1u8),
        (4, false, [2.1, 1.9, 2.2], 1.2, 2, 1),
        (6, false, [3.0, 3.0, 3.0], 2.2, 3, 0),
    ] {
        let range = move |k: PatchKey| -> (f64, f64) {
            let (lo, hi) = k.unit_box();
            let (mut near, mut far) = (0.0f64, 0.0f64);
            for a in 0..3 {
                near += (lo[a] - c[a]).max(c[a] - hi[a]).max(0.0).powi(2);
                far += (c[a] - lo[a]).abs().max((c[a] - hi[a]).abs()).powi(2);
            }
            (near.sqrt(), far.sqrt())
        };
        let touches = move |k: PatchKey| {
            let (near, far) = range(k);
            near <= r && r <= far
        };
        let absent = move |k: PatchKey| range(k).1 < r;
        let walls = [Pinned {
            level,
            margin: 2,
            solid_margin,
            touches: &touches,
            absent: Some(&absent),
        }];
        let t = Bands::build(cube(n, periodic), &walls).expect("bands").base().clone();
        checked(&t);
        for devices in [2usize, 3] {
            let shares = vec![1.0 / devices as f64; devices];
            let part = Partition::by_shares(&t, &shares, None).unwrap();
            for l in 0..t.num_levels() {
                let x = part.cross_level(&t, l);
                let mut covered = Vec::new();
                let first = t.covered_range(l).start;
                for (i, ch) in t.covered_children(l).chunks(8).enumerate() {
                    let cv = first + i as u32;
                    for &q in ch {
                        if q < 0 {
                            absent_children += 1;
                        } else if part.owner(q as u32) != part.owner(cv) {
                            covered.push([cv, q as u32]);
                        }
                    }
                }
                assert_eq!(x.covered_needs, covered, "box {n}, {devices} devices, level {l}");
            }
        }
    }
    println!("{absent_children} absent children of covered patches");
    assert!(absent_children > 0, "no covered patch has an absent child");
}

#[test]
fn serialisation_with_holes() {
    for (n, periodic, c, r, level) in [
        (6u32, false, [2.7, 3.1, 3.2], 1.6, 2u8),
        (4, true, [0.3, 3.8, 2.0], 1.3, 2),
    ] {
        let (t, bands) = ball_mesh(n, periodic, c, r, level);
        let bytes = t.to_bytes();
        let n_holes = t.holes().len();
        assert_eq!(
            bytes.len(),
            32 + 16 * t.num_levels() + 8 * (t.num_patches() + n_holes) + 8
        );
        let back = Topology::from_bytes(&bytes).unwrap_or_else(|e| panic!("from_bytes: {e}"));
        assert_eq!(back, t);
        assert_eq!(back.holes(), t.holes());
        assert_eq!(back.to_bytes(), bytes);
        checked(&back);
        // The restored mesh is accepted by the bands it was built from.
        bands.matches(&back).expect("bands and restored mesh");
        println!(
            "{n}^3 periodic {periodic}: {} patches and {n_holes} absent positions in {} bytes, restored identically",
            t.num_patches(),
            bytes.len()
        );

        // Damage in the list of absent positions is refused even with a valid checksum.
        let first_hole = 32 + 16 * t.num_levels() + 8 * t.num_patches();
        let mut b = bytes.clone();
        b[first_hole] ^= 0x01;
        reseal(&mut b);
        let e = Topology::from_bytes(&b).expect_err("a moved hole");
        assert!(matches!(e, MeshError::Format(_)), "{e}");
        // One hole fewer in the header: the length no longer fits.
        let level_with_holes = (0..t.num_levels())
            .find(|&l| !t.hole_codes(l).is_empty())
            .unwrap();
        let at = 32 + 16 * level_with_holes + 12;
        let mut b = bytes.clone();
        let count = u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        b[at..at + 4].copy_from_slice(&(count - 1).to_le_bytes());
        reseal(&mut b);
        let e = Topology::from_bytes(&b).expect_err("a wrong count");
        assert!(matches!(e, MeshError::Format(_)), "{e}");
        // The holes dropped altogether: the leaves alone do not tile the box.
        let mut b = bytes[..first_hole].to_vec();
        for l in 0..t.num_levels() {
            let at = 32 + 16 * l + 12;
            b[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
        }
        b.extend_from_slice(&[0; 8]);
        reseal(&mut b);
        let e = Topology::from_bytes(&b).expect_err("no holes");
        assert!(matches!(e, MeshError::Format(_)), "{e}");
    }
}

/// Files of format version 1 (written before absent positions existed) are still read.
#[test]
fn version_1_bytes_are_still_read() {
    assert_eq!(FORMAT_VERSION, 2);
    let mut rng = Rng(4);
    let mut t = Topology::uniform(Domain::new([4, 3, 2], [true, false, false]).unwrap()).unwrap();
    for _ in 0..3 {
        let refine: Vec<bool> = (0..t.num_patches() as u32)
            .map(|p| t.role_of(p) == Role::Real && rng.chance(0.15))
            .collect();
        let none = vec![false; t.num_patches()];
        t = adapt(&t, &options(3, 1), &refine, &none).unwrap().topology;
    }
    checked(&t);
    let v2 = t.to_bytes();
    // Version 1: 12 bytes per level instead of 16, no list of absent positions.
    let nl = t.num_levels();
    let mut v1 = v2[..28].to_vec();
    v1[8..12].copy_from_slice(&1u32.to_le_bytes());
    v1.extend_from_slice(&v2[28..32]);
    for l in 0..nl {
        v1.extend_from_slice(&v2[32 + 16 * l..32 + 16 * l + 12]);
    }
    v1.extend_from_slice(&v2[32 + 16 * nl..v2.len() - 8]);
    v1.extend_from_slice(&[0; 8]);
    reseal(&mut v1);
    assert_eq!(v1.len(), 32 + 12 * nl + 8 * t.num_patches() + 8);
    let back = Topology::from_bytes(&v1).unwrap_or_else(|e| panic!("version 1: {e}"));
    assert_eq!(back, t);
    println!(
        "version 1 bytes ({}) and version 2 bytes ({}) restore the same {} patches",
        v1.len(),
        v2.len(),
        t.num_patches()
    );
    // Version 0 and versions from the future are refused as such.
    for v in [0u32, 3, 7] {
        let mut b = v2.clone();
        b[8..12].copy_from_slice(&v.to_le_bytes());
        reseal(&mut b);
        assert!(matches!(
            Topology::from_bytes(&b),
            Err(MeshError::Version { found, supported: 2 }) if found == v
        ));
    }
}
