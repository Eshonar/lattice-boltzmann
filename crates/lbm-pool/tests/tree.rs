//! The node pool (`docs/spec/amr_pool.md` steps 2 to 4): the tables that `tree::derive` makes
//! from a tree are those of `lbm-mesh` for the same leaves (V2), a change made from marks gives
//! the topology and the transfers of `lbm_mesh::adapt`, the decision on the device gives the
//! marks of `adapt` for the same requests, and the CPU with several splits and the GPU give the
//! same bits (V1).

use lbm_mesh::{
    AdaptOptions, Bands, Domain, PatchKey, Pinned, Topology, TransferKind, TransferMap, adapt,
    adapt_pinned,
};
use lbm_pool::tree::{
    self, CHILDREN, DecideOptions, Decided, Derived, Finished, Forest, NBR, Nodes, Pool, Snapshot,
    Transfer, TreeBox, TreeExec, decide, derive, finish, load, restructure, snapshot, transfer_of,
};
use lbm_pool::{CpuTree, GpuTree, Split};

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn chance(&mut self, p: f64) -> bool {
        ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) < p
    }
}

fn gpu_present() -> bool {
    lbm_kernels::gpu_count().unwrap_or(0) >= 1
}

fn cpu_splits() -> Vec<(String, Split)> {
    vec![
        ("cpu serial".into(), Split::serial()),
        ("cpu 5 threads".into(), Split { threads: 5, grain: 1 }),
        ("cpu 64 threads".into(), Split { threads: 64, grain: 1 }),
    ]
}

/// A mesh refined by random marks, `rounds` times.
fn random_mesh(n0: [u32; 3], periodic: [bool; 3], seed: u64, rounds: usize, p: f64) -> Topology {
    let domain = Domain::new(n0, periodic).unwrap();
    let mut t = Topology::uniform(domain).unwrap();
    let mut rng = Rng(seed);
    let opts = AdaptOptions {
        max_level: rounds as u8,
        min_level: 1,
        buffer: 1,
    };
    for _ in 0..rounds {
        let np = t.num_patches();
        let refine: Vec<bool> = (0..np).map(|_| rng.chance(p)).collect();
        let coarsen = vec![false; np];
        t = adapt(&t, &opts, &refine, &coarsen).unwrap().topology;
    }
    t
}

/// A box with a ball cut out: a wall band on `level` and absent positions inside.
fn ball_mesh(n: u32, periodic: bool, c: [f64; 3], r: f64, level: u8) -> Topology {
    let t = ball_bands(n, periodic, c, r, level).base().clone();
    assert!(t.has_holes());
    t
}

/// The bands of [`ball_mesh`].
fn ball_bands(n: u32, periodic: bool, c: [f64; 3], r: f64, level: u8) -> Bands {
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
        solid_margin: 1,
        touches: &touches,
        absent: Some(&absent),
    }];
    let domain = Domain::new([n, n, n], [periodic; 3]).unwrap();
    Bands::build(domain, &walls).unwrap()
}

fn meshes() -> Vec<(String, Topology)> {
    vec![
        ("uniform 3x2x2 closed".into(), random_mesh([3, 2, 2], [false; 3], 1, 0, 0.0)),
        ("uniform 4x4x4 periodic".into(), random_mesh([4, 4, 4], [true; 3], 2, 0, 0.0)),
        ("random 2 levels, 3x3x2 closed".into(), random_mesh([3, 3, 2], [false; 3], 3, 2, 0.15)),
        (
            "random 3 levels, 4x3x2 periodic in x".into(),
            random_mesh([4, 3, 2], [true, false, false], 4, 3, 0.08),
        ),
        ("random 4 levels, 2x2x2 periodic".into(), random_mesh([2, 2, 2], [true; 3], 5, 4, 0.15)),
        ("ball, level 2".into(), ball_mesh(4, false, [2.1, 1.9, 2.2], 1.2, 2)),
        ("ball, level 3, periodic".into(), ball_mesh(4, true, [0.3, 3.8, 2.0], 1.3, 3)),
    ]
}

/// The leaves and the absent positions of a topology, per level, as Morton codes.
fn forest_of(t: &Topology) -> Forest {
    let d = t.domain();
    let mut leaves: Vec<Vec<u64>> = vec![Vec::new(); t.num_levels()];
    for k in t.leaves() {
        leaves[k.level as usize].push(k.morton());
    }
    for l in &mut leaves {
        l.sort_unstable();
    }
    let holes: Vec<Vec<u64>> = (0..t.num_levels()).map(|l| t.hole_codes(l).to_vec()).collect();
    let tbox = TreeBox {
        n0: d.n0,
        periodic: d.periodic,
    };
    Forest::from_leaves(tbox, &leaves, &holes).unwrap()
}

/// Loads and derives on a device and reads everything back.
fn run<E: TreeExec>(ex: &mut E, f: &Forest) -> Snapshot {
    load(ex, f).unwrap();
    let d = derive(ex, &f.tbox).unwrap();
    snapshot(ex, &d).unwrap()
}

/// The snapshot against the topology: the patch of index k sits at list position k, and its
/// slot's kernel row, its ghost source and its covered children name the same patches.
fn assert_matches_mesh(s: &Snapshot, t: &Topology, name: &str) {
    let d = &s.derived;
    assert_eq!(d.n_levels(), t.num_levels(), "{name}: levels");
    for l in 0..t.num_levels() {
        let r = t.level_range(l);
        let want = [
            r.start as u64,
            t.real_range(l).end as u64,
            t.ghost_range(l).end as u64,
            r.end as u64,
        ];
        assert_eq!(d.ranges[l], want, "{name}: ranges of level {l}");
    }
    let n = d.n_patches() as usize;
    assert_eq!(n, t.num_patches(), "{name}: patches");
    // Slot of every patch, and the patch of every live slot.
    let slot: Vec<u64> = s.patch_slots.clone();
    let mut patch_of = vec![-1i64; s.slot_live.len()];
    for (k, &sl) in slot.iter().enumerate() {
        assert_eq!(patch_of[sl as usize], -1, "{name}: slot {sl} given twice");
        patch_of[sl as usize] = k as i64;
    }
    let to_patch = |v: i64| if v < 0 { -1 } else { patch_of[v as usize] };
    for k in 0..n {
        let node = s.patches[k] as usize;
        assert_eq!(s.nodes.key[node], t.morton()[k], "{name}: Morton code of patch {k}");
        assert_eq!(s.nodes.data[node], slot[k] as i64, "{name}: data of patch {k}");
        let row = &s.nbr[slot[k] as usize * NBR..slot[k] as usize * NBR + NBR];
        let got: Vec<i64> = row.iter().map(|&v| to_patch(v)).collect();
        let want: Vec<i64> = t.nbr_of(k as u32).iter().map(|&v| v as i64).collect();
        assert_eq!(got, want, "{name}: kernel row of patch {k}");
    }
    for l in 0..t.num_levels() {
        let g0 = d.ghost_off[l] as usize;
        let want: Vec<i64> = t.ghost_src(l).iter().map(|&v| v as i64).collect();
        let got: Vec<i64> = s.ghost_src[g0..g0 + want.len()].iter().map(|&v| to_patch(v)).collect();
        assert_eq!(got, want, "{name}: ghost sources of level {l}");
        let c0 = d.cov_off[l] as usize * CHILDREN as usize;
        let want: Vec<i64> = t.covered_children(l).iter().map(|&v| v as i64).collect();
        let got: Vec<i64> = s.cov_children[c0..c0 + want.len()].iter().map(|&v| to_patch(v)).collect();
        assert_eq!(got, want, "{name}: covered children of level {l}");
    }
    // Pool invariants (V3): every live slot is held by exactly one node, and only by patches.
    let mut held = vec![0u32; s.slot_live.len()];
    for (i, &v) in s.nodes.data.iter().enumerate() {
        if v >= 0 {
            held[v as usize] += 1;
            let st = s.nodes.state[i];
            assert!(
                st == tree::REAL || st == tree::GHOST || (st == tree::INNER && s.nodes.role[i] == tree::ROLE_COVERED),
                "{name}: node {i} in state {st} holds slot {v}"
            );
        }
    }
    for (sl, (&h, &live)) in held.iter().zip(&s.slot_live).enumerate() {
        assert_eq!(h as u8, live, "{name}: slot {sl} held {h} times, live flag {live}");
    }
}

#[test]
fn fresh_trees_match_lbm_mesh() {
    for (name, t) in meshes() {
        let f = forest_of(&t);
        let mut cpu = CpuTree::new(f.nodes.groups(), 4, Split::serial()).unwrap();
        let s = run(&mut cpu, &f);
        // A fresh pool gives the slots in patch order.
        let order: Vec<u64> = (0..s.derived.n_patches()).collect();
        assert_eq!(s.patch_slots, order, "{name}: slots of a fresh pool");
        assert_matches_mesh(&s, &t, &name);
        let c = t.counts();
        println!(
            "{name}: {} levels, real {} ghost {} covered {}, {} groups ({} ghost groups)",
            t.num_levels(),
            c.real,
            c.ghost,
            c.covered,
            s.group_live.len(),
            s.group_live.len() as u64 - f.nodes.groups()
        );
    }
}

#[test]
fn cpu_splits_and_gpu_agree() {
    let gpu = gpu_present();
    for (name, t) in meshes() {
        let f = forest_of(&t);
        let mut base: Option<(String, Snapshot)> = None;
        let mut runs: Vec<(String, Snapshot)> = Vec::new();
        for (sname, split) in cpu_splits() {
            let mut cpu = CpuTree::new(f.nodes.groups(), 1, split).unwrap();
            runs.push((sname, run(&mut cpu, &f)));
        }
        if gpu {
            let mut g = GpuTree::new(0, f.nodes.groups(), 1).unwrap();
            runs.push(("gpu".into(), run(&mut g, &f)));
        }
        for (rname, s) in runs {
            match &base {
                None => {
                    assert_matches_mesh(&s, &t, &format!("{name}, {rname}"));
                    base = Some((rname, s));
                }
                Some((bname, b)) => assert!(
                    *b == s,
                    "{name}: {rname} differs from {bname}"
                ),
            }
        }
    }
    // Built with CUDA, a machine without a device fails the test here.
    lbm_kernels::gpu_for_test();
}

/// A pool whose slots are partly taken before the tree comes in: the slots follow the free
/// list, and the tables still name the same patches; CPU and GPU agree.
#[test]
fn slots_come_from_the_free_list() {
    let gpu = gpu_present();
    for (name, t) in meshes() {
        let f = forest_of(&t);
        let n = t.num_patches() as u64;
        let mut rng = Rng(0x5eed ^ n);
        let hwm = n + n / 2;
        let live: Vec<u8> = (0..hwm).map(|_| rng.chance(0.4) as u8).collect();
        let mut snaps = Vec::new();
        let mut devices: Vec<(String, Box<dyn FnMut() -> Snapshot>)> = Vec::new();
        {
            let (f, live) = (f.clone(), live.clone());
            devices.push((
                "cpu 7 threads".into(),
                Box::new(move || {
                    let mut c = CpuTree::new(f.nodes.groups(), hwm, Split { threads: 7, grain: 1 }).unwrap();
                    load(&mut c, &f).unwrap();
                    c.restore(Pool::Slots, &live).unwrap();
                    let d = derive(&mut c, &f.tbox).unwrap();
                    snapshot(&mut c, &d).unwrap()
                }),
            ));
        }
        if gpu {
            let (f, live) = (f.clone(), live.clone());
            devices.push((
                "gpu".into(),
                Box::new(move || {
                    let mut g = GpuTree::new(0, f.nodes.groups(), hwm).unwrap();
                    load(&mut g, &f).unwrap();
                    g.restore(Pool::Slots, &live).unwrap();
                    let d = derive(&mut g, &f.tbox).unwrap();
                    snapshot(&mut g, &d).unwrap()
                }),
            ));
        }
        for (dname, mut go) in devices {
            snaps.push((dname, go()));
        }
        let free: Vec<u64> = (0..hwm).filter(|&i| live[i as usize] == 0).collect();
        let (_, s0) = &snaps[0];
        for (k, &sl) in s0.patch_slots.iter().enumerate() {
            let want = if k < free.len() { free[k] } else { hwm + (k - free.len()) as u64 };
            assert_eq!(sl, want, "{name}: slot of patch {k}");
        }
        // The slots taken before stay live; the tables name the right patches.
        let mut s = s0.clone();
        for (i, &l) in live.iter().enumerate() {
            if l == 1 {
                assert_eq!(s.slot_live[i], 1, "{name}: slot {i} taken before");
                s.slot_live[i] = 0;
            }
        }
        assert_matches_mesh(&s, &t, &name);
        for (dname, sd) in &snaps[1..] {
            assert!(*sd == snaps[0].1, "{name}: {dname} differs from {}", snaps[0].0);
        }
    }
    // Built with CUDA, a machine without a device fails the test here.
    lbm_kernels::gpu_for_test();
}

/// Deriving twice keeps every slot and group: a patch that keeps its role keeps its slot, and
/// nothing is allocated or released.
#[test]
fn a_second_derivation_changes_nothing() {
    for (name, t) in meshes() {
        let f = forest_of(&t);
        let mut c = CpuTree::new(f.nodes.groups(), 1, Split { threads: 3, grain: 1 }).unwrap();
        let first = run(&mut c, &f);
        let d = derive(&mut c, &f.tbox).unwrap();
        assert_eq!(finish(&mut c).unwrap(), Finished::default(), "{name}");
        let second = snapshot(&mut c, &d).unwrap();
        assert!(first == second, "{name}: the second derivation changed something");
    }
}

/// The node arrays a forest loads with are complete octree covers; a broken one is refused.
#[test]
fn incomplete_covers_are_refused() {
    let tbox = TreeBox {
        n0: [2, 1, 1],
        periodic: [false; 3],
    };
    // Level-0 patch 1 is neither a leaf nor absent nor refined into leaves.
    assert!(Forest::from_leaves(tbox, &[vec![0]], &[]).is_err());
    // Eight absent children instead of one absent parent.
    let kids: Vec<u64> = (8..16).collect();
    assert!(Forest::from_leaves(tbox, &[vec![0], vec![]], &[vec![], kids]).is_err());
    // A complete cover with one refined patch.
    let kids: Vec<u64> = (8..16).collect();
    let f = Forest::from_leaves(tbox, &[vec![0], kids], &[]).unwrap();
    assert_eq!(f.nodes.groups(), 2);
    let mut n = Nodes::unused(2);
    n.set_groups(&f.nodes, 0);
    assert_eq!(n, f.nodes);
}

// ------------------------------------------------------------------ step 3: change from marks

/// The level of every patch of a topology.
fn patch_levels(t: &Topology) -> Vec<u8> {
    let mut lv = vec![0u8; t.num_patches()];
    for l in 0..t.num_levels() {
        for p in t.level_range(l) {
            lv[p as usize] = l as u8;
        }
    }
    lv
}

/// Random marks for `adapt`: refine per patch, coarsen per sibling group (all eight or none,
/// so that groups do merge).
fn random_marks(t: &Topology, seed: u64, p_refine: f64, p_coarsen: f64) -> (Vec<bool>, Vec<bool>) {
    let lv = patch_levels(t);
    let mut rng = Rng(seed);
    let refine: Vec<bool> = (0..t.num_patches()).map(|_| rng.chance(p_refine)).collect();
    let coarsen: Vec<bool> = (0..t.num_patches())
        .map(|k| {
            let group = t.morton()[k] >> 3;
            let mut g = Rng(seed ^ group.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ ((lv[k] as u64) << 58));
            g.chance(p_coarsen)
        })
        .collect();
    (refine, coarsen)
}

/// The node marks for the change that `adapt` made from the tree whose snapshot is `s`:
/// REFINE on the node of every refined patch, MERGE on the parent of every merged group.
fn marks_for(s: &Snapshot, tr: &TransferMap, name: &str) -> Vec<u8> {
    let mut mark = vec![0u8; s.nodes.mark.len()];
    for (k, &kind) in tr.kind.iter().enumerate() {
        let src = tr.src[k];
        match TransferKind::from_u8(kind) {
            Some(TransferKind::Prolong) => mark[s.patches[src as usize] as usize] = tree::MARK_REFINE,
            Some(TransferKind::Restrict) => {
                let c0 = s.patches[src as usize];
                assert_eq!(c0 % CHILDREN, 0, "{name}: merged children start a group");
                for o in 0..CHILDREN {
                    assert_eq!(s.patches[src as usize + o as usize], c0 + o, "{name}: merged child {o}");
                }
                let p = s.nodes.parent[(c0 / CHILDREN) as usize];
                mark[p as usize] = tree::MARK_MERGE;
            }
            _ => {}
        }
    }
    mark
}

/// One change on a device: the tree between `derive` and `finish` (`mid`, the data move reads
/// it) and after (`after`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Step {
    new_groups: u64,
    mid: Snapshot,
    finished: Finished,
    after: Snapshot,
}

fn regrid<E: TreeExec>(ex: &mut E, tbox: &TreeBox, mark: &[u8]) -> Step {
    let g = ex.hwm(Pool::Groups).unwrap();
    let mut n = ex.get_groups(0, g).unwrap();
    n.mark.copy_from_slice(mark);
    ex.put_groups(&n, 0).unwrap();
    change(ex, tbox)
}

/// The change the marks on the device ask for.
fn change<E: TreeExec>(ex: &mut E, tbox: &TreeBox) -> Step {
    let new_groups = restructure(ex).unwrap();
    let d = derive(ex, tbox).unwrap();
    let mid = snapshot(ex, &d).unwrap();
    let finished = finish(ex).unwrap();
    let after = snapshot(ex, &d).unwrap();
    Step {
        new_groups,
        mid,
        finished,
        after,
    }
}

/// Every real patch of the new topology has the transfer the map gives, read from the pool
/// between `derive` and `finish`; copied patches keep their slot. Returns the ghost and covered
/// patches that existed before in the same role and kept their slot.
fn assert_transfers(old: &Snapshot, mid: &Snapshot, new: &Topology, tr: &TransferMap, name: &str) -> usize {
    let mut kept = 0;
    for k in 0..new.num_patches() {
        let kind = tr.kind_of(k as u32);
        let src = tr.src[k];
        let node = mid.patches[k];
        if kind == TransferKind::Fresh {
            if src >= 0 && mid.patch_slots[k] == old.patch_slots[src as usize] {
                kept += 1;
            }
            continue;
        }
        let src = src as usize;
        let want = match kind {
            TransferKind::Copy => Transfer::Copy,
            TransferKind::Prolong => Transfer::Prolong {
                src: old.patch_slots[src] as i64,
                octant: (new.morton()[k] & 7) as u8,
            },
            TransferKind::Restrict => Transfer::Restrict {
                src: std::array::from_fn(|o| old.patch_slots[src + o] as i64),
            },
            TransferKind::Fresh => unreachable!(),
        };
        assert_eq!(transfer_of(&mid.nodes, node), want, "{name}: transfer of patch {k}");
        if kind == TransferKind::Copy {
            assert_eq!(mid.patch_slots[k], old.patch_slots[src], "{name}: copied patch {k} moved");
        }
    }
    kept
}

struct Chain {
    name: String,
    start: Topology,
    bands: Option<Bands>,
    seed: u64,
}

fn chains() -> Vec<Chain> {
    vec![
        Chain {
            name: "uniform 3x2x2 closed".into(),
            start: random_mesh([3, 2, 2], [false; 3], 1, 0, 0.0),
            bands: None,
            seed: 11,
        },
        Chain {
            name: "random 3 levels, 4x3x2 periodic in x".into(),
            start: random_mesh([4, 3, 2], [true, false, false], 4, 3, 0.08),
            bands: None,
            seed: 12,
        },
        Chain {
            name: "random 3 levels, 2x2x2 periodic".into(),
            start: random_mesh([2, 2, 2], [true; 3], 5, 3, 0.15),
            bands: None,
            seed: 13,
        },
        Chain {
            name: "ball, level 2".into(),
            start: ball_mesh(4, false, [2.1, 1.9, 2.2], 1.2, 2),
            bands: Some(ball_bands(4, false, [2.1, 1.9, 2.2], 1.2, 2)),
            seed: 14,
        },
    ]
}

/// Rounds of a chain: refine (p_refine, p_coarsen) per round.
const ROUNDS: [(f64, f64); 6] = [(0.12, 0.0), (0.0, 0.7), (0.08, 0.3), (0.0, 0.9), (0.1, 0.5), (0.0, 1.0)];

/// Changes made from the marks of `lbm_mesh::adapt`, several in a row on one pool: after each
/// one the tables are those of the new topology (with V3), every real patch has the transfer of
/// the map and copied patches keep their slot; the CPU with several splits and the GPU give
/// the same bits at every step.
#[test]
fn changes_follow_lbm_mesh_adapt() {
    let gpu = gpu_present();
    let opts = AdaptOptions {
        max_level: 4,
        min_level: 1,
        buffer: 1,
    };
    let mut merged_total = 0;
    for ch in chains() {
        let name = ch.name.as_str();
        let f = forest_of(&ch.start);
        // The reference: CPU serial, next to lbm-mesh.
        let mut cpu = CpuTree::new(f.nodes.groups(), 4, Split::serial()).unwrap();
        let first = run(&mut cpu, &f);
        assert_matches_mesh(&first, &ch.start, name);
        let mut t = ch.start.clone();
        let mut old = first.clone();
        let mut marks = Vec::new();
        let mut steps = Vec::new();
        for (r, &(pr, pc)) in ROUNDS.iter().enumerate() {
            let rname = format!("{name}, change {r}");
            let (refine, coarsen) = random_marks(&t, ch.seed * 100 + r as u64, pr, pc);
            let a = match &ch.bands {
                Some(b) => adapt_pinned(&t, &opts, &refine, &coarsen, b),
                None => adapt(&t, &opts, &refine, &coarsen),
            }
            .unwrap();
            let mark = marks_for(&old, &a.transfer, &rname);
            let step = regrid(&mut cpu, &f.tbox, &mark);
            let kept = assert_transfers(&old, &step.mid, &a.topology, &a.transfer, &rname);
            assert_matches_mesh(&step.after, &a.topology, &rname);
            assert!(step.after.nodes.mark.iter().all(|&m| m == 0), "{rname}: marks left");
            let c = a.topology.counts();
            println!(
                "{rname}: refined {} merged {} -> real {} ghost {} covered {}; new groups {}, \
                 released slots {} groups {}, ghost/covered slots kept {kept}",
                a.refined,
                a.coarsened_groups,
                c.real,
                c.ghost,
                c.covered,
                step.new_groups,
                step.finished.released_slots,
                step.finished.released_groups
            );
            merged_total += a.coarsened_groups;
            t = a.topology;
            old = step.after.clone();
            marks.push(mark);
            steps.push(step);
        }
        // The same changes on the other devices.
        let mut others: Vec<(String, Snapshot, Vec<Step>)> = Vec::new();
        for (sname, split) in cpu_splits().into_iter().skip(1) {
            let mut c = CpuTree::new(f.nodes.groups(), 1, split).unwrap();
            let s0 = run(&mut c, &f);
            let st: Vec<Step> = marks.iter().map(|m| regrid(&mut c, &f.tbox, m)).collect();
            others.push((sname, s0, st));
        }
        if gpu {
            let mut g = GpuTree::new(0, f.nodes.groups(), 1).unwrap();
            let s0 = run(&mut g, &f);
            let st: Vec<Step> = marks.iter().map(|m| regrid(&mut g, &f.tbox, m)).collect();
            others.push(("gpu".into(), s0, st));
        }
        for (dname, s0, st) in others {
            assert!(s0 == first, "{name}: {dname} differs before the changes");
            for (r, (a, b)) in st.iter().zip(&steps).enumerate() {
                assert!(a.new_groups == b.new_groups, "{name}, change {r}: {dname} new groups");
                assert!(a.mid == b.mid, "{name}, change {r}: {dname} differs before the finish");
                assert!(a.finished == b.finished, "{name}, change {r}: {dname} releases");
                assert!(a.after == b.after, "{name}, change {r}: {dname} differs after the finish");
            }
        }
    }
    assert!(merged_total > 0, "no group was merged: the chains do not test merging");
    // Built with CUDA, a machine without a device fails the test here.
    lbm_kernels::gpu_for_test();
}

/// A mark a node cannot take is refused before anything changes.
#[test]
fn wrong_marks_are_refused() {
    let t = random_mesh([3, 3, 2], [false; 3], 3, 2, 0.15);
    let f = forest_of(&t);
    let mut c = CpuTree::new(f.nodes.groups(), 1, Split { threads: 4, grain: 1 }).unwrap();
    let s = run(&mut c, &f);
    let n = &s.nodes;
    let len = n.len() as usize;
    let inner = (0..len).find(|&i| n.state[i] == tree::INNER).unwrap();
    let ghost = (0..len).find(|&i| n.state[i] == tree::GHOST).unwrap();
    let real = (0..len).find(|&i| n.state[i] == tree::REAL).unwrap();
    // A refined node with a refined child.
    let deep = (0..len)
        .find(|&i| {
            n.state[i] == tree::INNER
                && (0..CHILDREN as usize).any(|o| n.state[n.child[i] as usize + o] == tree::INNER)
        })
        .unwrap();
    let cases = [
        (inner, tree::MARK_REFINE, "refine a refined node"),
        (ghost, tree::MARK_REFINE, "refine a ghost"),
        (real, tree::MARK_MERGE, "merge a leaf"),
        (deep, tree::MARK_MERGE, "merge above a refined child"),
        (real, 7, "unknown mark"),
    ];
    for (i, m, what) in cases {
        let mut bad = s.nodes.clone();
        bad.mark[i] = m;
        c.put_groups(&bad, 0).unwrap();
        assert!(restructure(&mut c).is_err(), "{what}: accepted");
        assert!(c.get_groups(0, bad.groups()).unwrap() == bad, "{what}: changed the nodes");
    }
    // A merge whose children carry a mark of their own.
    let p = (0..len)
        .find(|&i| {
            n.state[i] == tree::INNER && (0..CHILDREN as usize).all(|o| n.state[n.child[i] as usize + o] == tree::REAL)
        })
        .unwrap();
    let mut bad = s.nodes.clone();
    bad.mark[p] = tree::MARK_MERGE;
    bad.mark[n.child[p] as usize + 3] = tree::MARK_REFINE;
    c.put_groups(&bad, 0).unwrap();
    assert!(restructure(&mut c).is_err(), "merge and refine a child: accepted");
}

// ------------------------------------------------------------------ step 4: the decision

/// The locks of the bands for the real patches of `t` (lbm-mesh bands.rs `locks`).
fn locks_of(t: &Topology, b: &Bands) -> Vec<u8> {
    let mut lock = vec![0u8; t.num_patches()];
    for l in 0..t.num_levels().min(b.num_levels()) {
        let band = b.band(l);
        for p in t.real_range(l) {
            if band.binary_search(&t.morton()[p as usize]).is_ok() {
                lock[p as usize] = tree::LOCK_BAND;
            }
        }
    }
    let base = b.base();
    for l in 1..t.num_levels().min(base.num_levels()) {
        let r = base.real_range(l);
        let c = &base.morton()[r.start as usize..r.end as usize];
        for p in t.real_range(l) {
            if lock[p as usize] == 0 && c.binary_search(&t.morton()[p as usize]).is_ok() {
                lock[p as usize] = tree::LOCK_NEXT;
            }
        }
    }
    lock
}

/// The requests (`dec`) and locks of the nodes of the tree whose snapshot is `s` and whose
/// topology is `t`, from the per-patch marks of `adapt`.
fn requests_for(s: &Snapshot, t: &Topology, refine: &[bool], coarsen: &[bool], lock: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let n = s.nodes.dec.len();
    let (mut dec, mut lk) = (vec![0u8; n], vec![0u8; n]);
    for l in 0..t.num_levels() {
        for p in t.real_range(l) {
            let (p, node) = (p as usize, s.patches[p as usize] as usize);
            dec[node] = if refine[p] { tree::DEC_SEED } else { 0 } | if coarsen[p] { tree::DEC_COK } else { 0 };
            if !lock.is_empty() {
                lk[node] = lock[p];
            }
        }
    }
    (dec, lk)
}

/// One decision and the change it asks for, on a device.
fn decide_and_change<E: TreeExec>(
    ex: &mut E,
    tbox: &TreeBox,
    d: &Derived,
    dec: &[u8],
    lock: &[u8],
    opts: &DecideOptions,
) -> (Decided, Vec<u8>, Step) {
    let g = ex.hwm(Pool::Groups).unwrap();
    let mut n = ex.get_groups(0, g).unwrap();
    n.dec.copy_from_slice(dec);
    n.lock.copy_from_slice(lock);
    ex.put_groups(&n, 0).unwrap();
    let decided = decide(ex, d, opts).unwrap();
    let mark = ex.get_groups(0, g).unwrap().mark;
    (decided, mark, change(ex, tbox))
}

fn assert_marks(got: &[u8], want: &[u8], s: &Snapshot, name: &str) {
    if got == want {
        return;
    }
    let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i] != want[i]).collect();
    let i = bad[0];
    let n = &s.nodes;
    panic!(
        "{name}: {} nodes have other marks; first node {i}: level {} key {} state {} role {}, \
         mark {} instead of {}",
        bad.len(),
        n.level[i],
        n.key[i],
        n.state[i],
        n.role[i],
        got[i],
        want[i]
    );
}

/// The decision on the device marks the leaves and groups that `lbm_mesh::adapt` refines and
/// merges for the same requests, change after change, with and without bands, for several
/// buffers and a min level; the CPU with several splits and the GPU give the same bits.
#[test]
fn decisions_follow_lbm_mesh_adapt() {
    let gpu = gpu_present();
    let mut merged_total = 0;
    let mut refined_total = 0;
    for ch in chains() {
        for (buffer, min_level) in [(1u8, 1u8), (0, 1), (2, 2)] {
            let name = format!("{}, buffer {buffer}, min level {min_level}", ch.name);
            let aopts = AdaptOptions {
                max_level: 4,
                min_level,
                buffer,
            };
            let dopts = DecideOptions {
                max_level: 4,
                min_level,
                buffer,
                locked: ch.bands.is_some(),
            };
            let f = forest_of(&ch.start);
            let mut cpu = CpuTree::new(f.nodes.groups(), 4, Split::serial()).unwrap();
            let first = run(&mut cpu, &f);
            let mut t = ch.start.clone();
            let mut old = first.clone();
            let mut inputs = Vec::new();
            let mut results = Vec::new();
            for (r, &(pr, pc)) in ROUNDS.iter().enumerate() {
                let rname = format!("{name}, change {r}");
                let seed = ch.seed * 1000 + buffer as u64 * 100 + min_level as u64 * 10 + r as u64;
                let (refine, coarsen) = random_marks(&t, seed, pr, pc);
                let a = match &ch.bands {
                    Some(b) => adapt_pinned(&t, &aopts, &refine, &coarsen, b),
                    None => adapt(&t, &aopts, &refine, &coarsen),
                }
                .unwrap();
                let lock = ch.bands.as_ref().map_or(Vec::new(), |b| locks_of(&t, b));
                let (dec, lk) = requests_for(&old, &t, &refine, &coarsen, &lock);
                let (decided, mark, step) = decide_and_change(&mut cpu, &f.tbox, &old.derived, &dec, &lk, &dopts);
                assert_marks(&mark, &marks_for(&old, &a.transfer, &rname), &old, &rname);
                assert_eq!(decided.refined as usize, a.refined, "{rname}: refined");
                assert_eq!(decided.merged as usize, a.coarsened_groups, "{rname}: merged");
                assert_matches_mesh(&step.after, &a.topology, &rname);
                println!("{rname}: refined {} merged {}", a.refined, a.coarsened_groups);
                refined_total += a.refined;
                merged_total += a.coarsened_groups;
                t = a.topology;
                old = step.after.clone();
                inputs.push((dec, lk));
                results.push((decided, mark, step));
            }
            // The same decisions on the other devices.
            let replay = |ex: &mut dyn FnMut(&Derived, &(Vec<u8>, Vec<u8>)) -> (Decided, Vec<u8>, Step)| {
                let mut d = first.derived.clone();
                let mut out = Vec::new();
                for inp in &inputs {
                    let r = ex(&d, inp);
                    d = r.2.after.derived.clone();
                    out.push(r);
                }
                out
            };
            let mut others: Vec<(String, Snapshot, Vec<(Decided, Vec<u8>, Step)>)> = Vec::new();
            for (sname, split) in cpu_splits().into_iter().skip(1) {
                let mut c = CpuTree::new(f.nodes.groups(), 1, split).unwrap();
                let s0 = run(&mut c, &f);
                let rs = replay(&mut |d, (dec, lk)| decide_and_change(&mut c, &f.tbox, d, dec, lk, &dopts));
                others.push((sname, s0, rs));
            }
            if gpu {
                let mut g = GpuTree::new(0, f.nodes.groups(), 1).unwrap();
                let s0 = run(&mut g, &f);
                let rs = replay(&mut |d, (dec, lk)| decide_and_change(&mut g, &f.tbox, d, dec, lk, &dopts));
                others.push(("gpu".into(), s0, rs));
            }
            for (dname, s0, rs) in others {
                assert!(s0 == first, "{name}: {dname} differs before the changes");
                for (r, (a, b)) in rs.iter().zip(&results).enumerate() {
                    assert!(a.0 == b.0, "{name}, change {r}: {dname} decided otherwise");
                    assert!(a.1 == b.1, "{name}, change {r}: {dname} marks differ");
                    assert!(a.2 == b.2, "{name}, change {r}: {dname} change differs");
                }
            }
        }
    }
    println!("refined {refined_total}, merged {merged_total} in all");
    assert!(merged_total > 0 && refined_total > 0, "the chains neither refine nor merge");
    // Built with CUDA, a machine without a device fails the test here.
    lbm_kernels::gpu_for_test();
}
