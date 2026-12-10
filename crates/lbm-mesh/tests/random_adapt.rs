//! Randomised refine and coarsen sequences. Every step goes through the invariant checker and
//! the transfer checker; the semantics of the marks are verified separately.

mod common;

use std::collections::HashSet;

use common::{Rng, checked, describe};
use lbm_mesh::{
    AdaptOptions, Domain, PatchKey, Role, Topology, TransferKind, adapt, check_transfer,
};

struct Case {
    n0: [u32; 3],
    periodic: [bool; 3],
    max_level: u8,
    buffer: u8,
    steps: usize,
    seed: u64,
}

/// Marks around a few random centres so that refined regions have some extent, plus parents
/// chosen by a hash so that whole sibling groups ask for merging.
fn random_marks(
    t: &Topology,
    rng: &mut Rng,
    grow: bool,
    merge_all: bool,
) -> (Vec<bool>, Vec<bool>) {
    let np = t.num_patches();
    let mut refine = vec![false; np];
    let mut coarsen = vec![false; np];
    if merge_all {
        // Everything asks for merging and nothing for refinement: one level goes everywhere,
        // whatever the buffer.
        return (refine, vec![true; np]);
    }
    let n0 = t.domain().n0;
    let centres: Vec<([f64; 3], f64)> = (0..1 + rng.below(3))
        .map(|_| {
            (
                [
                    rng.unit() * n0[0] as f64,
                    rng.unit() * n0[1] as f64,
                    rng.unit() * n0[2] as f64,
                ],
                0.2 + rng.unit() * if grow { 0.9 } else { 0.4 },
            )
        })
        .collect();
    let p_refine = if grow { 0.5 } else { 0.15 };
    let p_merge = if grow { 0.3 } else { 0.8 };
    let salt = rng.next_u64();
    for l in 0..t.num_levels() {
        for p in t.real_range(l) {
            let key = t.key(p);
            let c = key.unit_centre();
            let near = centres
                .iter()
                .any(|(x, r)| (0..3).map(|a| (c[a] - x[a]).powi(2)).sum::<f64>().sqrt() < *r);
            if near && rng.chance(p_refine) {
                refine[p as usize] = true;
            }
            if rng.chance(0.01) {
                refine[p as usize] = true;
            }
            // One decision per parent, so complete groups agree. While shrinking, everything
            // away from the centres asks for merging, so whole regions go even with a buffer.
            if let Some(parent) = key.parent() {
                let h = (parent.morton() ^ salt ^ ((l as u64) << 57))
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    >> 40;
                let far = centres.iter().all(|(x, r)| {
                    (0..3).map(|a| (c[a] - x[a]).powi(2)).sum::<f64>().sqrt() > *r + 0.75
                });
                let wants = if grow {
                    (h as f64 / (1u64 << 24) as f64) < p_merge
                } else {
                    far
                };
                if wants && !rng.chance(0.002) {
                    coarsen[p as usize] = true;
                }
            }
        }
    }
    (refine, coarsen)
}

/// Checks what the marks must have caused, independently of the transfer checker.
fn check_semantics(
    old: &Topology,
    new: &Topology,
    opts: &AdaptOptions,
    refine: &[bool],
    coarsen: &[bool],
    map: &lbm_mesh::TransferMap,
) {
    let new_real: HashSet<PatchKey> = new.leaves().into_iter().collect();
    let frozen = opts.min_level > 1;
    for l in 0..old.num_levels() {
        let can_refine = (l as u8) < opts.max_level && l as u8 + 1 >= opts.min_level;
        for p in old.real_range(l) {
            let key = old.key(p);
            let refined = new_real.contains(&key.child(0));
            let kept = new_real.contains(&key);
            let merged = key.parent().is_some_and(|k| new_real.contains(&k));
            assert_eq!(
                refined as u8 + kept as u8 + merged as u8,
                1,
                "{key:?} must be refined, kept or merged"
            );
            if refined {
                assert!(can_refine, "{key:?} refined although its level may not be");
                for o in 0..8 {
                    assert!(new_real.contains(&key.child(o)));
                }
            }
            if refine[p as usize] && can_refine && !frozen {
                assert!(refined, "marked {key:?} was not refined");
                if opts.buffer >= 1 {
                    // The buffer: every same-level real neighbour is refined too.
                    for &q in old.nbr_of(p) {
                        if q >= 0 && old.role_of(q as u32) == Role::Real && can_refine {
                            let nk = old.key(q as u32);
                            assert!(
                                new_real.contains(&nk.child(0)),
                                "neighbour {nk:?} of marked {key:?} is outside the buffer"
                            );
                        }
                    }
                }
            }
            if merged {
                assert!(coarsen[p as usize], "{key:?} merged without a mark");
                assert!(!refine[p as usize]);
                assert!(l as u8 >= opts.min_level);
            }
        }
    }
    // Levels below min_level keep their patches.
    let common = new.num_levels().min(old.num_levels());
    for (l, unchanged) in map.level_unchanged.iter().enumerate().take(common) {
        if (l as u8) + 1 < opts.min_level {
            assert!(unchanged, "level {l} changed below min_level");
        }
    }
    // A restricted patch takes exactly eight marked children; a prolonged one a refined parent.
    for l in 0..new.num_levels() {
        for p in new.real_range(l) {
            if map.kind_of(p) == TransferKind::Restrict {
                let s = map.src[p as usize] as usize;
                assert!((0..8).all(|o| coarsen[s + o]));
            }
        }
    }
}

fn run(case: &Case) -> (usize, usize, usize, usize) {
    let domain = Domain::new(case.n0, case.periodic).unwrap();
    let mut rng = Rng(case.seed);
    let mut topo = Topology::uniform(domain).unwrap();
    let (mut max_patches, mut max_levels, mut refined, mut merged) =
        (0usize, 0usize, 0usize, 0usize);
    for step in 0..case.steps {
        let min_level = if step % 5 == 4 {
            1 + rng.below(3) as u8
        } else {
            1
        };
        let opts = AdaptOptions {
            max_level: case.max_level,
            min_level,
            buffer: case.buffer,
        };
        let grow = (step / 4) % 2 == 0;
        let (refine, coarsen) = random_marks(&topo, &mut rng, grow, step % 8 == 7);
        let out = adapt(&topo, &opts, &refine, &coarsen)
            .unwrap_or_else(|e| panic!("step {step}: adapt failed: {e}\n{}", describe(&topo)));
        checked(&out.topology);
        if let Err(e) = check_transfer(&topo, &out.topology, &out.transfer) {
            panic!("step {step}: transfer check failed: {e}");
        }
        check_semantics(
            &topo,
            &out.topology,
            &opts,
            &refine,
            &coarsen,
            &out.transfer,
        );
        assert!(out.topology.num_levels() <= case.max_level as usize + 1);
        refined += out.refined;
        merged += out.coarsened_groups;
        topo = out.topology;
        max_patches = max_patches.max(topo.num_patches());
        max_levels = max_levels.max(topo.num_levels());
    }
    // No marks: nothing changes.
    let none = vec![false; topo.num_patches()];
    let opts = AdaptOptions {
        max_level: case.max_level,
        min_level: 1,
        buffer: case.buffer,
    };
    let out = adapt(&topo, &opts, &none, &none).unwrap();
    assert!(out.transfer.is_identity());
    assert_eq!(out.topology, topo);
    // Everything asks for merging: after max_level calls the box is uniform again.
    let mut t = topo;
    for _ in 0..case.max_level as usize + 1 {
        let all = vec![true; t.num_patches()];
        let none = vec![false; t.num_patches()];
        let out = adapt(&t, &AdaptOptions { buffer: 0, ..opts }, &none, &all).unwrap();
        checked(&out.topology);
        check_transfer(&t, &out.topology, &out.transfer).unwrap();
        t = out.topology;
    }
    assert_eq!(
        t,
        Topology::uniform(domain).unwrap(),
        "merging everything must restore the box"
    );
    (max_patches, max_levels, refined, merged)
}

#[test]
fn random_sequences_keep_every_invariant() {
    let cases = [
        Case {
            n0: [4, 4, 4],
            periodic: [false; 3],
            max_level: 3,
            buffer: 0,
            steps: 24,
            seed: 1,
        },
        Case {
            n0: [4, 4, 4],
            periodic: [true; 3],
            max_level: 3,
            buffer: 1,
            steps: 24,
            seed: 2,
        },
        Case {
            n0: [5, 3, 2],
            periodic: [true, false, true],
            max_level: 3,
            buffer: 0,
            steps: 24,
            seed: 3,
        },
        Case {
            n0: [3, 3, 3],
            periodic: [false, true, false],
            max_level: 4,
            buffer: 1,
            steps: 20,
            seed: 4,
        },
        Case {
            n0: [2, 2, 2],
            periodic: [true; 3],
            max_level: 4,
            buffer: 2,
            steps: 20,
            seed: 5,
        },
        Case {
            n0: [1, 1, 1],
            periodic: [true; 3],
            max_level: 5,
            buffer: 0,
            steps: 24,
            seed: 6,
        },
        Case {
            n0: [1, 1, 1],
            periodic: [false; 3],
            max_level: 5,
            buffer: 1,
            steps: 24,
            seed: 7,
        },
        Case {
            n0: [6, 1, 1],
            periodic: [true, true, false],
            max_level: 4,
            buffer: 1,
            steps: 20,
            seed: 8,
        },
        Case {
            n0: [8, 8, 1],
            periodic: [false, false, true],
            max_level: 3,
            buffer: 2,
            steps: 16,
            seed: 9,
        },
        Case {
            n0: [2, 1, 3],
            periodic: [false; 3],
            max_level: 5,
            buffer: 0,
            steps: 24,
            seed: 10,
        },
        Case {
            n0: [6, 6, 6],
            periodic: [true; 3],
            max_level: 2,
            buffer: 2,
            steps: 16,
            seed: 11,
        },
        Case {
            n0: [3, 2, 2],
            periodic: [true, false, false],
            max_level: 6,
            buffer: 0,
            steps: 28,
            seed: 12,
        },
    ];
    let mut total_steps = 0;
    for c in &cases {
        let (patches, levels, refined, merged) = run(c);
        total_steps += c.steps;
        println!(
            "box {:?} periodic {:?} buffer {} max_level {}: {} steps, up to {} patches on {} levels, {} refined, {} groups merged",
            c.n0, c.periodic, c.buffer, c.max_level, c.steps, patches, levels, refined, merged
        );
        assert!(
            refined > 0 && merged > 0,
            "the sequence must exercise both directions"
        );
    }
    println!("{total_steps} random adaptation steps passed topology, transfer and semantic checks");
}
