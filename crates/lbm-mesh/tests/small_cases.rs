//! Hand-built cases whose answers follow from counting on paper.

mod common;

use common::{adapt_keys, checked, cube, describe, options, real};
use lbm_core::{NBR, NBR_SELF, nbr_index};
use lbm_mesh::{
    AdaptOptions, Counts, Domain, MeshError, PatchKey, Role, Topology, TransferKind, check_topology,
};

fn counts(real: u64, ghost: u64, covered: u64) -> Counts {
    Counts {
        real,
        ghost,
        covered,
    }
}

#[test]
fn uniform_box_is_all_real_with_wrapped_neighbours() {
    let t = Topology::uniform(Domain::new([4, 3, 2], [true, false, true]).unwrap()).unwrap();
    let rep = checked(&t);
    assert_eq!(rep.counts, counts(24, 0, 0));
    assert_eq!(t.num_levels(), 1);
    assert_eq!(t.total_cells(), 24 * 64);
    // 24 patches, 27 slots each; y is not periodic: the 8 patches on each y face miss 9 slots.
    assert_eq!(rep.boundary_slots, 2 * 8 * 9);
    assert_eq!(rep.neighbour_links, 24 * 27 - 2 * 8 * 9);
    let p = real(&t, 0, 0, 0, 0);
    let row = t.nbr_of(p);
    assert_eq!(row[NBR_SELF], p as i32);
    assert_eq!(row[nbr_index(-1, 0, 0)], real(&t, 0, 3, 0, 0) as i32);
    assert_eq!(row[nbr_index(0, -1, 0)], -1);
    // z has two patches: both z neighbours are the same patch.
    assert_eq!(row[nbr_index(0, 0, 1)], real(&t, 0, 0, 0, 1) as i32);
    assert_eq!(row[nbr_index(0, 0, -1)], real(&t, 0, 0, 0, 1) as i32);
    println!(
        "uniform 4x3x2: {} patches, {} links",
        t.num_patches(),
        rep.neighbour_links
    );
}

#[test]
fn one_refined_patch_inside_a_4x4x4_box() {
    let base = Topology::uniform(cube(4, false)).unwrap();
    let out = adapt_keys(&base, &options(3, 0), &[PatchKey::new(0, 1, 1, 1)], &[]);
    let t = &out.topology;
    println!("one refined patch (1,1,1), not periodic:\n{}", describe(t));
    assert_eq!(t.num_levels(), 2);
    // level 0: the refined patch stays as a covered patch because real patches surround it.
    assert_eq!(t.level_counts(0), counts(63, 0, 1));
    // level 1: 8 children, and one fine layer around them: 4^3 - 2^3 = 56 ghost patches.
    assert_eq!(t.level_counts(1), counts(8, 56, 0));
    assert_eq!(t.num_patches(), 128);
    assert_eq!(t.total_cells(), 8192);
    // index ranges: level 0 first, real then ghost then covered inside each level.
    assert_eq!(t.role_range(0, Role::Real), 0..63);
    assert_eq!(t.role_range(0, Role::Ghost), 63..63);
    assert_eq!(t.role_range(0, Role::Covered), 63..64);
    assert_eq!(t.role_range(1, Role::Real), 64..72);
    assert_eq!(t.role_range(1, Role::Ghost), 72..128);
    assert_eq!(t.role_range(1, Role::Covered), 128..128);

    // The covered patch lists its children in octant order.
    let cov = t.find(PatchKey::new(0, 1, 1, 1)).unwrap();
    assert_eq!(t.role_of(cov), Role::Covered);
    assert_eq!(t.children_of(cov), &[64, 65, 66, 67, 68, 69, 70, 71]);
    assert_eq!(t.key(64), PatchKey::new(1, 2, 2, 2));
    assert_eq!(t.key(65), PatchKey::new(1, 3, 2, 2));
    assert_eq!(t.key(71), PatchKey::new(1, 3, 3, 3));

    // Child (2,2,2): towards -x lies the ghost (1,2,2) whose source is the coarse leaf (0,1,1).
    let c = real(t, 1, 2, 2, 2);
    let g = t.nbr_of(c)[nbr_index(-1, 0, 0)];
    assert!(g >= 0);
    assert_eq!(t.role_of(g as u32), Role::Ghost);
    assert_eq!(t.key(g as u32), PatchKey::new(1, 1, 2, 2));
    assert_eq!(t.ghost_source_of(g as u32), real(t, 0, 0, 1, 1));
    assert_eq!(t.nbr_of(c)[nbr_index(1, 1, 1)], real(t, 1, 3, 3, 3) as i32);
    // Every real fine patch has all 27 neighbours.
    for p in t.real_range(1) {
        assert!(t.nbr_of(p).iter().all(|&n| n >= 0));
    }
    // The coarse neighbour (0,1,1) sees the covered patch in +x.
    let coarse = real(t, 0, 0, 1, 1);
    assert_eq!(t.nbr_of(coarse)[nbr_index(1, 0, 0)], cov as i32);

    // Transfer: 8 prolonged from the old patch 7 (Morton code of (1,1,1)), 63 copies.
    let old_p = base.find(PatchKey::new(0, 1, 1, 1)).unwrap();
    assert_eq!(old_p, 7);
    assert_eq!(out.transfer.counts, [63, 8, 0, 57]);
    for p in 64..72u32 {
        assert_eq!(out.transfer.kind_of(p), TransferKind::Prolong);
        assert_eq!(out.transfer.src[p as usize], 7);
    }
    assert_eq!(out.transfer.kind_of(6), TransferKind::Copy);
    assert_eq!(out.transfer.src[6], 6);
    assert_eq!(out.transfer.src[7], 8);
    assert_eq!(out.transfer.kind_of(cov), TransferKind::Fresh);
    assert_eq!(out.refined, 1);

    // Local tables for per-level buffers.
    let local: Vec<i64> = t.nbr_local(1);
    assert_eq!(local.len(), 64 * NBR);
    assert_eq!(local[NBR_SELF], 0);
    assert_eq!(t.ghost_src_local::<i64>(1)[0], t.ghost_src(1)[0] as i64);
    assert_eq!(
        t.covered_children_local::<i64>(0),
        vec![0, 1, 2, 3, 4, 5, 6, 7]
    );
}

#[test]
fn one_refined_patch_at_a_corner_edge_and_face() {
    // Not periodic: the ghost layer is cut by the box.
    let base = Topology::uniform(cube(4, false)).unwrap();
    let cases = [
        ("corner (0,0,0)", PatchKey::new(0, 0, 0, 0), 3 * 3 * 3 - 8),
        ("edge   (0,0,1)", PatchKey::new(0, 0, 0, 1), 3 * 3 * 4 - 8),
        ("face   (0,1,1)", PatchKey::new(0, 0, 1, 1), 3 * 4 * 4 - 8),
        ("inside (2,1,2)", PatchKey::new(0, 2, 1, 2), 4 * 4 * 4 - 8),
    ];
    for (name, key, ghosts) in cases {
        let t = adapt_keys(&base, &options(3, 0), &[key], &[]).topology;
        println!("{name}: level 1 = {:?}", t.level_counts(1));
        assert_eq!(t.level_counts(0), counts(63, 0, 1));
        assert_eq!(t.level_counts(1), counts(8, ghosts, 0));
    }
    let t = adapt_keys(&base, &options(3, 0), &[PatchKey::new(0, 0, 0, 0)], &[]).topology;
    let c = real(&t, 1, 0, 0, 0);
    assert_eq!(t.nbr_of(c)[nbr_index(-1, 0, 0)], -1);
    assert_eq!(t.nbr_of(c).iter().filter(|&&n| n < 0).count(), 19);

    // Periodic: the corner patch is like any other; its ghost layer wraps around the box.
    let base = Topology::uniform(cube(4, true)).unwrap();
    let t = adapt_keys(&base, &options(3, 0), &[PatchKey::new(0, 0, 0, 0)], &[]).topology;
    println!("periodic corner:\n{}", describe(&t));
    assert_eq!(t.level_counts(0), counts(63, 0, 1));
    assert_eq!(t.level_counts(1), counts(8, 56, 0));
    let c = real(&t, 1, 0, 0, 0);
    let g = t.nbr_of(c)[nbr_index(-1, -1, -1)];
    assert_eq!(t.key(g as u32), PatchKey::new(1, 7, 7, 7));
    assert_eq!(t.role_of(g as u32), Role::Ghost);
    assert_eq!(t.ghost_source_of(g as u32), real(&t, 0, 3, 3, 3));
    for p in t.real_range(1) {
        assert!(t.nbr_of(p).iter().all(|&n| n >= 0));
    }
}

#[test]
fn refining_a_child_drags_the_coarse_neighbours_along() {
    let base = Topology::uniform(cube(4, false)).unwrap();
    let one = adapt_keys(&base, &options(3, 0), &[PatchKey::new(0, 1, 1, 1)], &[]).topology;
    // Child (2,2,2) sits at the low corner of its parent and touches 7 coarse leaves. Refining
    // it to level 2 forces those 7 to level 1.
    let out = adapt_keys(&one, &options(3, 0), &[PatchKey::new(1, 2, 2, 2)], &[]);
    let t = &out.topology;
    println!("two levels after one mark:\n{}", describe(t));
    assert_eq!(out.refined, 8);
    assert_eq!(t.num_levels(), 3);
    // level 0: the 2x2x2 block at the origin is refined. (0,0,0) has no real level-0 neighbour
    // and is dropped; the other 7 stay as covered patches.
    assert_eq!(t.level_counts(0), counts(56, 0, 7));
    // level 1: 4^3 patches minus the refined one; one layer around [0,4)^3 inside the box:
    // 5^3 - 4^3 = 61 ghost patches; the refined patch stays as a covered patch.
    assert_eq!(t.level_counts(1), counts(63, 61, 1));
    // level 2: 8 children and 4^3 - 2^3 ghost patches around them.
    assert_eq!(t.level_counts(2), counts(8, 56, 0));
    assert_eq!(t.find(PatchKey::new(0, 0, 0, 0)), None);
    assert_eq!(out.transfer.counts[TransferKind::Prolong as usize], 64);

    // With min_level = 2 the same mark would need new level-1 patches, so nothing may change.
    let frozen = AdaptOptions {
        max_level: 3,
        min_level: 2,
        buffer: 0,
    };
    let out = adapt_keys(&one, &frozen, &[PatchKey::new(1, 2, 2, 2)], &[]);
    assert_eq!(out.refined, 0);
    assert!(out.transfer.is_identity());
    assert_eq!(out.topology, one);
    // A child that touches no coarse leaf can still be refined under min_level = 2 ... there is
    // none in a single refined patch: every child touches the outside.
    // max_level stops refinement.
    let capped = adapt_keys(&one, &options(1, 0), &[PatchKey::new(1, 2, 2, 2)], &[]);
    assert_eq!(capped.refined, 0);
    assert_eq!(capped.topology, one);
}

#[test]
fn merging_eight_children_restores_the_box() {
    let base = Topology::uniform(cube(4, false)).unwrap();
    let one = adapt_keys(&base, &options(3, 0), &[PatchKey::new(0, 1, 1, 1)], &[]).topology;
    let children: Vec<PatchKey> = (0..8).map(|o| PatchKey::new(0, 1, 1, 1).child(o)).collect();
    // Seven of eight marks are not enough.
    let out = adapt_keys(&one, &options(3, 0), &[], &children[..7]);
    assert_eq!(out.coarsened_groups, 0);
    assert_eq!(out.topology, one);
    let out = adapt_keys(&one, &options(3, 0), &[], &children);
    assert_eq!(out.coarsened_groups, 1);
    assert_eq!(out.topology, base);
    assert_eq!(out.transfer.counts, [63, 0, 1, 0]);
    assert_eq!(out.transfer.kind_of(7), TransferKind::Restrict);
    assert_eq!(out.transfer.src[7], 64);
    // A refine mark on a sibling wins over the merge.
    let out = adapt_keys(&one, &options(3, 0), &children[..1], &children);
    assert_eq!(out.coarsened_groups, 0);
    assert_eq!(out.refined, 8);
}

#[test]
fn buffer_refines_the_neighbourhood_and_holds_back_merging() {
    let base = Topology::uniform(cube(4, true)).unwrap();
    let out = adapt_keys(&base, &options(3, 1), &[PatchKey::new(0, 1, 1, 1)], &[]);
    let t = &out.topology;
    println!("buffer 1 around one mark:\n{}", describe(t));
    assert_eq!(out.refined, 27);
    // 27 refined patches: 216 children; one fine layer around the 6^3 block: 8^3 - 6^3.
    assert_eq!(t.level_counts(1), counts(216, 512 - 216, 0));
    // The centre patch has no real level-0 neighbour left: 26 covered patches.
    assert_eq!(t.level_counts(0), counts(37, 0, 26));

    // All children allow merging. Without buffer everything merges at once.
    let all: Vec<PatchKey> = t.leaves().into_iter().filter(|k| k.level == 1).collect();
    let merged = adapt_keys(t, &options(3, 0), &[], &all);
    assert_eq!(merged.coarsened_groups, 27);
    assert_eq!(merged.topology, base);
    // With buffer 1 every group has only merge candidates or coarse leaves around it, so the
    // erosion removes nothing here either.
    let merged = adapt_keys(t, &options(3, 1), &[], &all);
    assert_eq!(merged.coarsened_groups, 27);
    // Keep the centre group fine: with buffer 1 none of its 26 neighbour groups may merge.
    let centre = PatchKey::new(0, 1, 1, 1);
    let outer: Vec<PatchKey> = all
        .iter()
        .copied()
        .filter(|k| k.parent() != Some(centre))
        .collect();
    let held = adapt_keys(t, &options(3, 1), &[], &outer);
    assert_eq!(held.coarsened_groups, 0);
    // Without buffer the 26 outer groups merge and leave the centre refined.
    let peeled = adapt_keys(t, &options(3, 0), &[], &outer);
    assert_eq!(peeled.coarsened_groups, 26);
    assert_eq!(peeled.topology.level_counts(1), counts(8, 56, 0));
}

#[test]
fn merging_never_breaks_the_balance() {
    let base = Topology::uniform(cube(4, false)).unwrap();
    let one = adapt_keys(&base, &options(3, 0), &[PatchKey::new(0, 1, 1, 1)], &[]).topology;
    let two = adapt_keys(&one, &options(3, 0), &[PatchKey::new(1, 2, 2, 2)], &[]).topology;
    // Every level-1 leaf allows merging, but the groups that touch the level-2 patches must
    // stay: only groups whose whole surroundings end up at level 1 or coarser may go.
    let lvl1: Vec<PatchKey> = two.leaves().into_iter().filter(|k| k.level == 1).collect();
    let out = adapt_keys(&two, &options(3, 0), &[], &lvl1);
    println!(
        "after merging what the balance allows:\n{}",
        describe(&out.topology)
    );
    // The 7 complete groups all touch the refined patch (2,2,2) at the block centre: none goes.
    assert_eq!(out.coarsened_groups, 0);
    // Merge level 2 and level 1 marks together: level 2 goes first, level 1 follows next call.
    let all: Vec<PatchKey> = two.leaves().into_iter().filter(|k| k.level >= 1).collect();
    let a = adapt_keys(&two, &options(3, 0), &[], &all);
    assert_eq!(a.coarsened_groups, 1 + 7);
    assert_eq!(a.topology, one);
}

#[test]
fn tiny_periodic_boxes_wrap_onto_themselves() {
    // One patch, periodic: refining it leaves no real patch on level 0.
    let base = Topology::uniform(cube(1, true)).unwrap();
    assert_eq!(base.nbr_of(0), &[0i32; NBR]);
    let t = adapt_keys(&base, &options(4, 0), &[PatchKey::new(0, 0, 0, 0)], &[]).topology;
    println!("1x1x1 periodic refined:\n{}", describe(&t));
    assert_eq!(t.level_counts(0), counts(0, 0, 0));
    assert_eq!(t.level_counts(1), counts(8, 0, 0));
    let p = real(&t, 1, 0, 0, 0);
    assert_eq!(t.nbr_of(p)[nbr_index(1, 0, 0)], real(&t, 1, 1, 0, 0) as i32);
    assert_eq!(
        t.nbr_of(p)[nbr_index(-1, 0, 0)],
        real(&t, 1, 1, 0, 0) as i32
    );

    // Two patches in x, one refined: its ghost layer covers the whole other patch.
    let base = Topology::uniform(Domain::new([2, 1, 1], [true; 3]).unwrap()).unwrap();
    let t = adapt_keys(&base, &options(4, 0), &[PatchKey::new(0, 0, 0, 0)], &[]).topology;
    println!("2x1x1 periodic, one refined:\n{}", describe(&t));
    assert_eq!(t.level_counts(0), counts(1, 0, 1));
    assert_eq!(t.level_counts(1), counts(8, 8, 0));
}

#[test]
fn bad_leaf_sets_are_rejected() {
    let d = cube(2, false);
    let mut leaves: Vec<PatchKey> = Topology::uniform(d).unwrap().leaves();
    // Missing level-0 patch.
    let e = Topology::from_leaves(d, &leaves[1..]).unwrap_err();
    assert!(matches!(e, MeshError::InvalidLeaves(_)), "{e}");
    // Incomplete sibling group.
    let p = leaves.remove(0);
    let mut some = leaves.clone();
    some.extend((0..7).map(|o| p.child(o)));
    let e = Topology::from_leaves(d, &some).unwrap_err();
    assert!(matches!(e, MeshError::InvalidLeaves(_)), "{e}");
    // Overlap: the parent and its children.
    let mut both = leaves.clone();
    both.push(p);
    both.extend((0..8).map(|o| p.child(o)));
    let e = Topology::from_leaves(d, &both).unwrap_err();
    assert!(matches!(e, MeshError::InvalidLeaves(_)), "{e}");
    // Complete and balanced.
    let mut good = leaves.clone();
    good.extend((0..8).map(|o| p.child(o)));
    let t = Topology::from_leaves(d, &good).unwrap();
    checked(&t);
    // Level jump of two: refine the child in the far corner (touches no level-0 leaf) is fine,
    // refine the child at the box centre (touches the 7 level-0 leaves) is not.
    let far = p.child(0);
    let centre = p.child(7);
    for (child, ok) in [(far, true), (centre, false)] {
        let mut l: Vec<PatchKey> = good.iter().copied().filter(|k| *k != child).collect();
        l.extend((0..8).map(|o| child.child(o)));
        match Topology::from_leaves(d, &l) {
            Ok(t) => {
                assert!(ok);
                checked(&t);
            }
            Err(e) => {
                assert!(!ok && matches!(e, MeshError::Unbalanced { .. }), "{e}");
                println!("rejected as expected: {e}");
            }
        }
    }
    // Outside the box.
    let e = Topology::from_leaves(d, &[PatchKey::new(0, 2, 0, 0)]).unwrap_err();
    assert!(matches!(e, MeshError::InvalidLeaves(_)), "{e}");
}

#[test]
fn the_checker_notices_damage() {
    let base = Topology::uniform(cube(4, false)).unwrap();
    let t = adapt_keys(&base, &options(3, 0), &[PatchKey::new(0, 1, 1, 1)], &[]).topology;
    // The checker works on what the accessors and the serialised bytes expose; damage the
    // bytes of a clone through the public round trip instead of private fields.
    let good = t.to_bytes();
    assert!(Topology::from_bytes(&good).is_ok());
    // Swap two ghost patches in the stored list: the checksum is recomputed, so only the
    // consistency test of the reader can notice.
    let mut bad = good.clone();
    let header = 8 + 4 + 12 + 4 + 4 + 12 * t.num_levels();
    let a = header + 8 * 80;
    let b = header + 8 * 81;
    for i in 0..8 {
        bad.swap(a + i, b + i);
    }
    let n = bad.len() - 8;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in &bad[..n] {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    bad[n..].copy_from_slice(&h.to_le_bytes());
    let e = Topology::from_bytes(&bad).unwrap_err();
    assert!(matches!(e, MeshError::Format(_)), "{e}");
    assert!(check_topology(&t).is_ok());
}
