//! Refined shapes built from forced rules: a plane, a cube and a sphere shell. The plane and the
//! cube have closed-form patch counts; the shell gives the overhead numbers of a typical case.

mod common;

use common::{checked, cube, describe};
use lbm_mesh::{
    AdaptOptions, Counts, Domain, ForcedLevel, Limits, PatchKey, RegridConfig, Topology, Tuning,
    adapt, refine_to_rules,
};

fn config(max_level: u8, buffer: u8) -> RegridConfig {
    let mut tuning = Tuning::balanced();
    tuning.buffer = buffer;
    RegridConfig::new(max_level, Limits::UNLIMITED, tuning)
}

fn counts(real: u64, ghost: u64, covered: u64) -> Counts {
    Counts {
        real,
        ghost,
        covered,
    }
}

/// Smallest and largest distance between a point and a patch box, in level-0 patch edges.
fn distance_range(key: PatchKey, centre: [f64; 3]) -> (f64, f64) {
    let (lo, hi) = key.unit_box();
    let (mut near, mut far) = (0.0f64, 0.0f64);
    for a in 0..3 {
        let d_near = (lo[a] - centre[a]).max(centre[a] - hi[a]).max(0.0);
        let d_far = (centre[a] - lo[a]).abs().max((centre[a] - hi[a]).abs());
        near += d_near * d_near;
        far += d_far * d_far;
    }
    (near.sqrt(), far.sqrt())
}

#[test]
fn refined_plane_in_a_periodic_box() {
    // The plane x = 4 lies on the face between the patches i = 3 and i = 4: both touch it.
    let domain = Domain::new([8, 4, 4], [true; 3]).unwrap();
    let base = Topology::uniform(domain).unwrap();
    let rule = |k: PatchKey| -> u8 {
        let (lo, hi) = k.unit_box();
        if lo[0] <= 4.0 && hi[0] >= 4.0 { 1 } else { 0 }
    };
    let rules: [&ForcedLevel; 1] = [&rule];
    let t = refine_to_rules(&base, &config(1, 0), &rules).unwrap();
    checked(&t);
    println!("plane in 8x4x4, level 1, buffer 0:\n{}", describe(&t));
    // Two layers of 16 coarse patches are refined: 256 children. One fine layer on each side:
    // 2 * 8 * 8 ghost patches. Both refined layers touch real coarse patches: 32 covered.
    assert_eq!(t.level_counts(0), counts(96, 0, 32));
    assert_eq!(t.level_counts(1), counts(256, 128, 0));
    let c = t.counts();
    println!(
        "plane overhead: (ghost + covered) / real = {:.4}, expected {:.4}",
        c.overhead(),
        160.0 / 352.0
    );
    assert!((c.overhead() - 160.0 / 352.0).abs() < 1e-12);

    // Buffer 1 adds one coarse layer on each side.
    let t = refine_to_rules(&base, &config(1, 1), &rules).unwrap();
    checked(&t);
    println!("plane in 8x4x4, level 1, buffer 1:\n{}", describe(&t));
    // Four refined layers; only the two outer ones touch real coarse patches.
    assert_eq!(t.level_counts(0), counts(64, 0, 32));
    assert_eq!(t.level_counts(1), counts(512, 128, 0));
}

#[test]
fn refined_cube_matches_the_closed_form() {
    // m^3 coarse patches refined in the middle of a large box:
    //   ghost   = (2m + 2)^3 - (2m)^3   one fine layer around the fine block
    //   covered = m^3 - (m - 2)^3       the outer coarse layer of the block
    println!("refined cube of m^3 coarse patches (8 m^3 fine patches):");
    println!("   m  fine real     ghost   covered  overhead of the fine block");
    for m in [2u32, 4, 8, 16] {
        let n = m + 4;
        let base = Topology::uniform(cube(n, false)).unwrap();
        let (a, b) = (2.0, (2 + m) as f64);
        let rule = move |k: PatchKey| -> u8 {
            let c = k.unit_centre();
            if (0..3).all(|i| c[i] > a && c[i] < b) {
                1
            } else {
                0
            }
        };
        let rules: [&ForcedLevel; 1] = [&rule];
        let t = refine_to_rules(&base, &config(1, 0), &rules).unwrap();
        checked(&t);
        let m = m as u64;
        let ghost = (2 * m + 2).pow(3) - (2 * m).pow(3);
        let covered = m.pow(3) - (m.max(2) - 2).pow(3);
        let fine = t.level_counts(1);
        println!(
            "{:>4} {:>10} {:>9} {:>9}  {:.3}",
            m,
            fine.real,
            fine.ghost,
            t.level_counts(0).covered,
            (fine.ghost + t.level_counts(0).covered) as f64 / fine.real as f64
        );
        assert_eq!(fine, counts(8 * m.pow(3), ghost, 0));
        assert_eq!(t.level_counts(0).covered, covered);
        assert_eq!(t.level_counts(0).real, (m + 4).pow(3) - m.pow(3));
    }
}

#[test]
fn coarse_hole_in_a_fine_region_matches_the_closed_form() {
    // A box refined everywhere to level 1; the children of m^3 parents in the middle are merged.
    //   real    -8 m^3 + m^3
    //   ghost   +(2m)^3 - (2m - 2)^3     the fine layer just inside the hole
    //   covered +(m + 2)^3 - m^3         the parents around the hole
    // The sum is -7 m^3 + 30 m^2 - 12 m + 16: a small hole costs patches instead of saving them.
    let base = Topology::uniform(cube(12, true)).unwrap();
    let all = vec![true; base.num_patches()];
    let none = vec![false; base.num_patches()];
    let opts = AdaptOptions {
        max_level: 1,
        min_level: 1,
        buffer: 0,
    };
    let fine = adapt(&base, &opts, &all, &none).unwrap().topology;
    assert_eq!(fine.counts(), counts(8 * 1728, 0, 0));
    println!("hole of m^3 merged parents in a uniformly fine 24^3 region:");
    println!("   m  patches_before  patches_after  change  closed_form");
    for m in 1u32..=6 {
        let (a, b) = (4.0, (4 + m) as f64);
        let coarsen: Vec<bool> = (0..fine.num_patches() as u32)
            .map(|p| {
                let c = fine.key(p).unit_centre();
                (0..3).all(|i| c[i] > a && c[i] < b)
            })
            .collect();
        let none = vec![false; fine.num_patches()];
        let out = adapt(&fine, &opts, &none, &coarsen).unwrap();
        checked(&out.topology);
        let m = m as i64;
        let expected = -7 * m.pow(3) + 30 * m.pow(2) - 12 * m + 16;
        let change = out.topology.num_patches() as i64 - fine.num_patches() as i64;
        println!(
            "{:>4} {:>15} {:>14} {:>7} {:>12}",
            m,
            fine.num_patches(),
            out.topology.num_patches(),
            change,
            expected
        );
        assert_eq!(out.coarsened_groups as i64, m.pow(3));
        assert_eq!(change, expected);
        let c = out.topology.counts();
        assert_eq!(c.ghost as i64, (2 * m).pow(3) - (2 * m - 2).pow(3));
        assert_eq!(c.covered as i64, (m + 2).pow(3) - m.pow(3));
    }
}

#[test]
fn refined_sphere_shell() {
    // A sphere surface of radius 5 patch edges in a 16^3 box, refined to level 1, 2 and 3 where
    // the surface passes through a patch.
    let base = Topology::uniform(cube(16, false)).unwrap();
    let centre = [8.0, 8.0, 8.0];
    let radius = 5.0;
    println!("sphere shell, radius 5 patch edges (20 level-0 cells), 16^3 box:");
    println!(" level buffer  real_patches     ghost   covered  overhead   finest_real  cells");
    let mut previous_real = 0;
    for (level, buffer) in [(1u8, 0u8), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)] {
        let rule = move |k: PatchKey| -> u8 {
            let (near, far) = distance_range(k, centre);
            if near <= radius && far >= radius {
                level
            } else {
                0
            }
        };
        let rules: [&ForcedLevel; 1] = [&rule];
        let t = refine_to_rules(&base, &config(level, buffer), &rules).unwrap();
        let rep = checked(&t);
        let c = t.counts();
        let finest = t.level_counts(level as usize);
        println!(
            "{:>6} {:>6} {:>13} {:>9} {:>9} {:>9.4} {:>13} {:>10}",
            level,
            buffer,
            c.real,
            c.ghost,
            c.covered,
            c.overhead(),
            finest.real,
            c.cells()
        );
        assert_eq!(t.num_levels(), level as usize + 1);
        assert_eq!(rep.counts, c);
        // Every leaf the surface passes through sits on the requested level.
        for key in t.leaves() {
            let (near, far) = distance_range(key, centre);
            if near <= radius && far >= radius {
                assert_eq!(
                    key.level, level,
                    "{key:?} cuts the surface but is not on level {level}"
                );
            }
        }
        // The shell is hollow: the box corners stay on level 0, and so does the centre unless
        // the buffer of the outer levels reaches it.
        let centre_patch = t.locate([8.5, 8.5, 8.5]).unwrap();
        if buffer <= 1 {
            assert_eq!(t.level_of(centre_patch), 0);
        }
        assert!(t.level_of(centre_patch) < level as usize);
        assert_eq!(t.level_of(t.locate([0.5, 0.5, 0.5]).unwrap()), 0);
        // The fine layer scales with the surface: about 4x real patches per level.
        if buffer == 0 {
            if previous_real > 0 {
                let growth = finest.real as f64 / previous_real as f64;
                println!("        finest real patches grow by {growth:.2} per level (surface: 4)");
                assert!(growth > 3.0 && growth < 5.5, "growth {growth}");
            }
            previous_real = finest.real;
        }
    }
    println!(
        "{}",
        describe(
            &refine_to_rules(
                &base,
                &config(3, 1),
                &[&move |k: PatchKey| -> u8 {
                    let (near, far) = distance_range(k, centre);
                    if near <= radius && far >= radius {
                        3
                    } else {
                        0
                    }
                }]
            )
            .unwrap()
        )
    );
}
