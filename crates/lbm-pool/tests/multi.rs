//! Several devices (`docs/spec/amr_pool.md` section 8, tests M1 to M6 of 8.9): every device
//! holds the whole tree and keeps slots for the patches it needs. What a device keeps and
//! why is what `lbm_mesh::Partition` gives for the same split points (`Halo::copies_for`,
//! the cross-level needs, `device_role_range`); cuts carried over a regrid are those of
//! `Partition::carry_over`; a regrid on several devices with the transfer of the move
//! sources gives the owned patches the bits of the same regrid on one device; a recut moves
//! the owned patches; the CPU with several splits and the GPU give the same bits.

#![allow(unused_variables)]

use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

use lbm_kernels::coupling::rebuild_cell;
use lbm_kernels::{Params, Storage};
use lbm_mesh::{
    AdaptOptions, Bands, Domain, Partition, PatchKey, Pinned, Role, Topology, adapt,
};
use lbm_pool::data_move::{GpuSlotFields, MoveExec, Moved, SlotFields, move_data};
use lbm_pool::multi::{
    self, Cuts, NEED_CKID, NEED_GSRC, NEED_HALO, NEED_MIG, NEED_MSRC, NEED_OWN, NEED_RFX, OwnSet,
    Placement, SlotRows,
};
use lbm_pool::tree::{
    self, CHILDREN, DecideOptions, Decided, Derived, Forest, NBR, Nodes, Pool, Snapshot, TreeBox,
    TreeExec, decide, derive, finish, load, restructure, snapshot,
};
use lbm_pool::{CpuTree, GpuTree, Split};

const CELLS: usize = 64;
const Q: usize = 27;
const MACRO: usize = 4;
const STORAGE: Storage = Storage::Fp64;
/// Levels the cuts are kept for (the decision's max level 4).
const LEVELS: usize = 5;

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

    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

fn gpu_present() -> bool {
    lbm_kernels::gpu_count().unwrap_or(0) >= 1
}

// ------------------------------------------------------------------ meshes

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
        t = adapt(&t, &opts, &refine, &vec![false; np]).unwrap().topology;
    }
    t
}

/// A box with a ball cut out: a wall band on `level` and absent positions inside.
fn ball_mesh(n: u32, periodic: bool, c: [f64; 3], r: f64, level: u8) -> Topology {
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
    let t = Bands::build(domain, &walls).unwrap().base().clone();
    assert!(t.has_holes());
    t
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

/// The lbm-mesh topology of the tree whose snapshot is `s`: its real leaves and its absent
/// positions (those under refined nodes and on level 0; ghost groups hold none).
fn topology_of(s: &Snapshot, tbox: &TreeBox) -> Topology {
    let n = &s.nodes;
    let domain = Domain::new(tbox.n0, tbox.periodic).unwrap();
    let (mut leaves, mut holes) = (Vec::new(), Vec::new());
    for i in 0..n.len() as usize {
        if s.group_live[i / CHILDREN as usize] == 0 {
            continue;
        }
        let key = PatchKey::from_morton(n.level[i], n.key[i]);
        if n.state[i] == tree::REAL {
            leaves.push(key);
        } else if n.state[i] == tree::ABSENT {
            let p = if n.level[i] == 0 { -1 } else { n.parent[i / CHILDREN as usize] };
            if p < 0 || n.state[p as usize] == tree::INNER {
                holes.push(key);
            }
        }
    }
    Topology::from_leaves_with_holes(domain, &leaves, &holes).unwrap()
}

// ------------------------------------------------------------------ partitions and cuts

/// Random split positions: per level `n + 1` non-decreasing positions from 0 to the level's
/// patch count (devices may be empty).
fn random_splits(t: &Topology, n: usize, rng: &mut Rng) -> Vec<Vec<u32>> {
    (0..t.num_levels())
        .map(|l| {
            let len = t.level_range(l).len() as u64;
            let mut inner: Vec<u32> = (1..n).map(|_| rng.below(len + 1) as u32).collect();
            inner.sort_unstable();
            let mut sp = vec![0u32];
            sp.extend(inner);
            sp.push(len as u32);
            sp
        })
        .collect()
}

/// The cuts at the split positions of a partition.
fn cuts_of(t: &Topology, part: &Partition) -> Cuts {
    let curves: Vec<Vec<u64>> = (0..t.num_levels())
        .map(|l| part.curve(l).iter().map(|&p| t.morton()[p as usize]).collect())
        .collect();
    let splits: Vec<Vec<u32>> = (0..t.num_levels()).map(|l| part.splits(l).to_vec()).collect();
    Cuts::from_positions(&curves, &splits, LEVELS).unwrap()
}

/// The lbm-mesh partition of a topology that the cuts give.
fn partition_of(t: &Topology, cuts: &Cuts) -> Partition {
    let n = cuts.n_devices() as usize;
    let splits: Vec<Vec<u32>> = (0..t.num_levels())
        .map(|l| {
            let keys: Vec<u64> = t.curve_order(l).iter().map(|&p| t.morton()[p as usize]).collect();
            let mut sp = vec![0u32];
            for k in 0..n - 1 {
                sp.push(keys.partition_point(|&x| x < cuts.cut(l, k)) as u32);
            }
            sp.push(keys.len() as u32);
            sp
        })
        .collect();
    Partition::from_splits(t, n, &splits).unwrap()
}

/// What lbm-mesh says device `d` needs, per patch: OWN for its patches; for the others HALO
/// for the copies of `Halo::copies_for`, GSRC for the inputs of its ghosts, CKID for the
/// children of its covered patches (`CrossLevel`) and RFX for the ghosts whose coarse leaf is
/// one of its interface patches (a real patch with a covered neighbour) and their neighbours
/// (what the fine refluxing pass reads, `amr_pool.md` 13.9). The cross-level needs are made here and
/// compared with `Partition::cross_level` where that does not panic; the levels where it
/// panics are added to `panics`.
fn mesh_needs(t: &Topology, part: &Partition, d: usize, panics: &mut Vec<usize>) -> Vec<u8> {
    let n = t.num_patches();
    let me = d as u8;
    let mut need = vec![0u8; n];
    for (k, w) in need.iter_mut().enumerate() {
        if part.owner(k as u32) == me {
            *w |= NEED_OWN;
        }
    }
    for l in 0..t.num_levels() {
        for q in part.halo(t, l).copies_for(t, d) {
            need[q as usize] |= NEED_HALO;
        }
        let mut ghost = Vec::new();
        let gr = t.ghost_range(l);
        for (i, &src) in t.ghost_src(l).iter().enumerate() {
            let g = gr.start + i as u32;
            for &q in t.nbr_of(src as u32) {
                if q >= 0 && part.owner(q as u32) != part.owner(g) {
                    ghost.push([g, q as u32]);
                }
            }
        }
        let mut covered = Vec::new();
        let cr = t.covered_range(l);
        for (i, ch) in t.covered_children(l).chunks(CHILDREN as usize).enumerate() {
            let c = cr.start + i as u32;
            for &q in ch {
                if q >= 0 && part.owner(q as u32) != part.owner(c) {
                    covered.push([c, q as u32]);
                }
            }
        }
        match catch_unwind(AssertUnwindSafe(|| part.cross_level(t, l))) {
            Ok(x) => {
                assert_eq!(x.ghost_needs, ghost, "lbm-mesh ghost needs of level {l}");
                assert_eq!(x.covered_needs, covered, "lbm-mesh covered needs of level {l}");
            }
            Err(_) => panics.push(l),
        }
        for [g, q] in ghost {
            if part.owner(g) == me {
                need[q as usize] |= NEED_GSRC;
            }
        }
        for [c, q] in covered {
            if part.owner(c) == me {
                need[q as usize] |= NEED_CKID;
            }
        }
        let interface = |p: u32| {
            t.nbr_of(p)
                .iter()
                .enumerate()
                .any(|(s, &q)| s != 13 && q >= 0 && t.role_of(q as u32) == Role::Covered)
        };
        for (i, &src) in t.ghost_src(l).iter().enumerate() {
            let g = gr.start + i as u32;
            if part.owner(src as u32) != me || !interface(src as u32) {
                continue;
            }
            for &q in t.nbr_of(g) {
                if q >= 0 {
                    need[q as usize] |= NEED_RFX;
                }
            }
        }
    }
    need
}

/// Copies a device holds for another device's patches, by reason: [held, HALO, GSRC, CKID, RFX].
type Seen = [u64; 5];

/// The snapshot of device `d` against lbm-mesh: the patch list, the need bits of `want`
/// (`mesh_needs`), a slot exactly for the patches it keeps, kernel rows, ghost sources and
/// covered children that name the same patches where this device keeps them and -1 where
/// not, nothing missing for its own patches, and every live slot held once.
fn assert_device(s: &Snapshot, t: &Topology, want: &[u8], name: &str) -> Seen {
    let d = &s.derived;
    assert_eq!(d.n_levels(), t.num_levels(), "{name}: levels");
    for l in 0..t.num_levels() {
        let r = t.level_range(l);
        let rr = [
            r.start as u64,
            t.real_range(l).end as u64,
            t.ghost_range(l).end as u64,
            r.end as u64,
        ];
        assert_eq!(d.ranges[l], rr, "{name}: ranges of level {l}");
    }
    let n = t.num_patches();
    assert_eq!(d.n_patches() as usize, n, "{name}: patches");
    let held: Vec<bool> = want.iter().map(|&w| w != 0).collect();
    let owned = |k: usize| want[k] & NEED_OWN != 0;
    let mut seen = [0u64; 5];
    let mut patch_of = vec![-1i64; s.slot_live.len()];
    for k in 0..n {
        let node = s.patches[k] as usize;
        assert_eq!(s.nodes.key[node], t.morton()[k], "{name}: Morton code of patch {k}");
        let got = s.nodes.need[node];
        assert_eq!(
            got != 0,
            held[k],
            "{name}: patch {k} (level {}, need {got:#x}) kept here, lbm-mesh says {:#x}",
            s.nodes.level[node],
            want[k]
        );
        assert_eq!(got & NEED_OWN, want[k] & NEED_OWN, "{name}: owner of patch {k}");
        if !owned(k) {
            let m = NEED_HALO | NEED_GSRC | NEED_CKID | NEED_RFX;
            assert_eq!(
                got & m,
                want[k] & m,
                "{name}: reasons for the copy of patch {k} (level {}, role {:?})",
                s.nodes.level[node],
                t.role_of(k as u32)
            );
            if got != 0 {
                seen[0] += 1;
            }
            for (b, bit) in [(1, NEED_HALO), (2, NEED_GSRC), (3, NEED_CKID), (4, NEED_RFX)] {
                if got & bit != 0 {
                    seen[b] += 1;
                }
            }
        }
        let slot = s.patch_slots[k];
        if held[k] {
            assert_eq!(s.nodes.data[node], slot as i64, "{name}: data of patch {k}");
            assert_eq!(patch_of[slot as usize], -1, "{name}: slot {slot} given twice");
            patch_of[slot as usize] = k as i64;
        } else {
            assert_eq!(slot, u64::MAX, "{name}: patch {k} has a table slot but is not kept");
            assert!(s.nodes.data[node] < 0, "{name}: patch {k} holds a slot but is not kept");
        }
    }
    let to_patch = |v: i64| if v < 0 { -1 } else { patch_of[v as usize] };
    let shown = |q: i32| if q >= 0 && held[q as usize] { q as i64 } else { -1 };
    for k in 0..n {
        if !held[k] {
            continue;
        }
        let sl = s.patch_slots[k] as usize;
        let got: Vec<i64> = s.nbr[sl * NBR..sl * NBR + NBR].iter().map(|&v| to_patch(v)).collect();
        let row = t.nbr_of(k as u32);
        let wrow: Vec<i64> = row.iter().map(|&q| shown(q)).collect();
        assert_eq!(got, wrow, "{name}: kernel row of patch {k}");
        if owned(k) {
            assert!(
                row.iter().all(|&q| q < 0 || held[q as usize]),
                "{name}: a neighbour of own patch {k} is missing"
            );
        }
    }
    for l in 0..t.num_levels() {
        let g0 = d.ghost_off[l] as usize;
        let gr = t.ghost_range(l);
        for (i, &src) in t.ghost_src(l).iter().enumerate() {
            let g = (gr.start as usize) + i;
            assert_eq!(to_patch(s.ghost_src[g0 + i]), shown(src), "{name}: source of ghost {g}");
            if owned(g) {
                assert!(held[src as usize], "{name}: own ghost {g} lacks its source");
            }
        }
        let c0 = d.cov_off[l] as usize * CHILDREN as usize;
        let cr = t.covered_range(l);
        for (i, &q) in t.covered_children(l).iter().enumerate() {
            let c = cr.start as usize + i / CHILDREN as usize;
            assert_eq!(to_patch(s.cov_children[c0 + i]), shown(q), "{name}: child {i} of covered {c}");
            if owned(c) && q >= 0 {
                assert!(held[q as usize], "{name}: own covered {c} lacks child {q}");
            }
        }
    }
    let mut count = vec![0u8; s.slot_live.len()];
    for &v in &s.nodes.data {
        if v >= 0 {
            count[v as usize] += 1;
        }
    }
    assert!(count == s.slot_live, "{name}: live slots and slots held differ");
    seen
}

/// The owned ranges of a device against `Partition::device_role_range`.
fn assert_owned_ranges(got: &[[[u64; 2]; 3]], t: &Topology, part: &Partition, d: usize, name: &str) {
    assert_eq!(got.len(), t.num_levels(), "{name}: levels of the owned ranges");
    for (l, lv) in got.iter().enumerate() {
        for (j, role) in [Role::Real, Role::Ghost, Role::Covered].into_iter().enumerate() {
            let r = part.device_role_range(t, l, d, role);
            assert_eq!(lv[j], [r.start as u64, r.end as u64], "{name}: own {role:?} patches of level {l}");
        }
    }
}

fn cpu_splits() -> Vec<(String, Split)> {
    vec![
        ("cpu serial".into(), Split::serial()),
        ("cpu 5 threads".into(), Split { threads: 5, grain: 1 }),
        ("cpu 64 threads".into(), Split { threads: 64, grain: 1 }),
    ]
}

/// A fresh tree of device `d` on an executor: its snapshot and owned ranges.
fn fresh<E: TreeExec>(ex: &mut E, f: &Forest, place: Placement) -> (Snapshot, Vec<[[u64; 2]; 3]>) {
    let d = place.device;
    ex.set_placement(place).unwrap();
    load(ex, f).unwrap();
    let der = derive(ex, &f.tbox).unwrap();
    let s = snapshot(ex, &der).unwrap();
    let r = multi::owned_ranges(ex, &der, d).unwrap();
    (s, r)
}

/// M1, M2, M6: on fresh trees, every device keeps what lbm-mesh says it needs, for 2, 3 and 5
/// devices at random split points (empty devices included), with and without absent
/// positions; the CPU with several splits and the GPU give the same bits.
#[test]
fn needs_follow_lbm_mesh_partition() {
    let gpu = gpu_present();
    let mut seen = [0u64; 5];
    let mut panics: Vec<String> = Vec::new();
    for (name, t) in meshes() {
        let f = forest_of(&t);
        let mut rng = Rng(0xc0ffee ^ t.num_patches() as u64);
        for n_dev in [2usize, 3, 5] {
            for trial in 0..2 {
                let splits = random_splits(&t, n_dev, &mut rng);
                let part = Partition::from_splits(&t, n_dev, &splits).unwrap();
                let cuts = cuts_of(&t, &part);
                assert!(partition_of(&t, &cuts) == part, "{name}: cuts and splits disagree");
                for d in 0..n_dev {
                    let dname = format!("{name}, {n_dev} devices, trial {trial}, device {d}");
                    let mut lv = Vec::new();
                    let want = mesh_needs(&t, &part, d, &mut lv);
                    if !lv.is_empty() {
                        panics.push(format!("{dname}: levels {lv:?}"));
                    }
                    let place = Placement::new(d as u32, cuts.clone()).unwrap();
                    let mut runs = Vec::new();
                    for (sname, split) in cpu_splits() {
                        let mut c = CpuTree::new(f.nodes.groups(), 1, split).unwrap();
                        runs.push((sname, fresh(&mut c, &f, place.clone())));
                    }
                    if gpu {
                        let mut g = GpuTree::new(0, f.nodes.groups(), 1).unwrap();
                        runs.push(("gpu".into(), fresh(&mut g, &f, place.clone())));
                    }
                    let (bname, (s0, r0)) = &runs[0];
                    let sn = assert_device(s0, &t, &want, &format!("{dname}, {bname}"));
                    assert_owned_ranges(r0, &t, &part, d, &dname);
                    for b in 0..5 {
                        seen[b] += sn[b];
                    }
                    for (rname, (s, r)) in &runs[1..] {
                        assert!(s == s0, "{dname}: {rname} differs from {bname}");
                        assert!(r == r0, "{dname}: {rname} owned ranges differ");
                    }
                }
            }
        }
    }
    println!(
        "copies of other devices' patches: {} (halo {}, ghost inputs {}, covered children {}, fine refluxing {})",
        seen[0], seen[1], seen[2], seen[3], seen[4]
    );
    if !panics.is_empty() {
        println!(
            "lbm-mesh Partition::cross_level panicked on {} device views (meshes with absent positions), e.g. {}",
            panics.len(),
            panics[0]
        );
    }
    assert!(seen[1..].iter().all(|&n| n > 0), "some kind of copy never occurred");
    // Built with CUDA, a machine without a device fails the test here.
    lbm_kernels::gpu_for_test();
}

// ------------------------------------------------------------------ M3: cuts over a regrid

fn patch_levels(t: &Topology) -> Vec<u8> {
    let mut lv = vec![0u8; t.num_patches()];
    for l in 0..t.num_levels() {
        for p in t.level_range(l) {
            lv[p as usize] = l as u8;
        }
    }
    lv
}

/// Random marks for `adapt`: refine per patch, coarsen per sibling group.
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

/// M3: the cuts at the split points of a partition give, on the topology after a regrid, the
/// owners of `Partition::carry_over` (the cuts themselves do not move with the regrid, the
/// split points of lbm-mesh snap to the next patch: over a chain the two may part).
#[test]
fn cuts_follow_carry_over() {
    let opts = AdaptOptions {
        max_level: 4,
        min_level: 1,
        buffer: 1,
    };
    let rounds = [(0.02, 0.0), (0.0, 0.7), (0.015, 0.3), (0.0, 0.9), (0.02, 0.5), (0.02, 0.2)];
    let (mut compared, mut drift) = (0u64, 0u64);
    for (name, t0) in meshes().into_iter().filter(|(_, t)| !t.has_holes()) {
        for n_dev in [2usize, 3, 4] {
            let mut rng = Rng(77 + n_dev as u64);
            let mut t = t0.clone();
            let mut part = Partition::from_splits(&t, n_dev, &random_splits(&t, n_dev, &mut rng)).unwrap();
            let first = cuts_of(&t, &part);
            for (r, &(pr, pc)) in rounds.iter().enumerate() {
                let rname = format!("{name}, {n_dev} devices, round {r}");
                let cuts = cuts_of(&t, &part);
                let (refine, coarsen) = random_marks(&t, 1000 * n_dev as u64 + r as u64, pr, pc);
                let a = adapt(&t, &opts, &refine, &coarsen).unwrap();
                let carried = part.carry_over(&t, &a.topology);
                let nt = &a.topology;
                for l in 0..nt.num_levels() {
                    for k in nt.level_range(l) {
                        let key = nt.morton()[k as usize];
                        assert_eq!(cuts.owner(l, key), carried.owner(k) as u32, "{rname}: owner of patch {k}");
                        compared += 1;
                        if first.owner(l, key) != carried.owner(k) as u32 {
                            drift += 1;
                        }
                    }
                }
                assert!(partition_of(nt, &cuts) == carried, "{rname}: partitions differ");
                part = carried;
                t = a.topology;
            }
        }
    }
    println!("{compared} owners compared; the first cuts, never snapped, give {drift} other owners than lbm-mesh's chain");
    assert!(compared > 0);
}

// ------------------------------------------------------------------ devices with data

fn params() -> Vec<Params> {
    (0..6).map(|l| Params::new(2e-4 * (1u64 << l) as f64, 0.6)).collect()
}

/// A smooth field in level-0 patch units (as in `tests/data_move.rs`).
#[derive(Clone, Copy)]
struct Smooth {
    solid: Option<([f64; 3], f64)>,
}

impl Smooth {
    fn at(&self, x: [f64; 3]) -> (f64, [f64; 3], [[f64; 3]; 3], [f64; 3]) {
        let [a, b, c] = x;
        let drho = 1e-3 * (0.3 * a - 0.2 * b * b + 0.05 * a * b * c - 0.02 * c * c * c);
        let gr = [
            1e-3 * (0.3 + 0.05 * b * c),
            1e-3 * (-0.4 * b + 0.05 * a * c),
            1e-3 * (0.05 * a * b - 0.06 * c * c),
        ];
        let u = [0.04 + 0.01 * b - 0.002 * a * a, -0.01 + 0.005 * c * a, 0.02 * b * c - 0.003 * a];
        let g = [
            [-0.004 * a, 0.005 * c, -0.003],
            [0.01, 0.0, 0.02 * c],
            [0.0, 0.005 * a, 0.02 * b],
        ];
        (drho, u, g, gr)
    }

    fn flag(&self, x: [f64; 3]) -> u8 {
        match self.solid {
            Some((c, r)) => {
                let d2: f64 = (0..3).map(|k| (x[k] - c[k]) * (x[k] - c[k])).sum();
                if d2 < r * r { 1 } else { 0 }
            }
            None => 0,
        }
    }
}

fn centre(key: PatchKey, c: usize) -> ([f64; 3], f64) {
    let (lo, hi) = key.unit_box();
    let h = (hi[0] - lo[0]) / 4.0;
    let ijk = [c & 3, (c >> 2) & 3, c >> 4];
    (std::array::from_fn(|a| lo[a] + (ijk[a] as f64 + 0.5) * h), h)
}

/// The patches of a snapshot this device keeps: (patch, node, slot, key).
fn held_patches(s: &Snapshot) -> Vec<(usize, usize, usize, PatchKey)> {
    (0..s.patches.len())
        .filter(|&k| s.patch_slots[k] != u64::MAX)
        .map(|k| {
            let node = s.patches[k] as usize;
            let key = PatchKey::from_morton(s.nodes.level[node], s.nodes.key[node]);
            (k, node, s.patch_slots[k] as usize, key)
        })
        .collect()
}

fn write_field(f: &mut SlotFields, slot: usize, key: PatchKey, field: &Smooth, prm: &Params) {
    for c in 0..CELLS {
        let (x, h) = centre(key, c);
        let (drho, u, g, gr) = field.at(x);
        let gl: [[f64; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| g[a][b] * h));
        let grl: [f64; 3] = std::array::from_fn(|a| gr[a] * h);
        let df = rebuild_cell(prm, drho, u, &gl, grl).unwrap();
        for q in 0..Q {
            f.f[(slot * Q + q) * CELLS + c] = df[q].to_bits();
        }
        let m = [drho, u[0], u[1], u[2]];
        for k in 0..MACRO {
            f.m[(slot * MACRO + k) * CELLS + c] = m[k];
        }
        f.flags[slot * CELLS + c] = field.flag(x);
    }
}

/// What a copy holds before the exchange that writes it: nothing a move could use.
fn poison(f: &mut SlotFields, slot: usize) {
    for e in &mut f.f[slot * Q * CELLS..(slot + 1) * Q * CELLS] {
        *e = 0x7ff8_dead_0000_0000 | slot as u64;
    }
    for e in &mut f.m[slot * MACRO * CELLS..(slot + 1) * MACRO * CELLS] {
        *e = f64::NAN;
    }
    for e in &mut f.flags[slot * CELLS..(slot + 1) * CELLS] {
        *e = 0x5a;
    }
}

enum Kind {
    Cpu(Split),
    Gpu,
}

/// One device: its tree and its slot fields.
enum Dev {
    Cpu(CpuTree, SlotFields),
    Gpu(GpuTree, GpuSlotFields),
}

/// Runs `$body` with `$ex` the tree and `$f` the fields of a device.
macro_rules! on {
    ($dev:expr, |$ex:ident, $f:ident| $body:expr) => {
        match $dev {
            Dev::Cpu($ex, $f) => $body,
            Dev::Gpu($ex, $f) => $body,
        }
    };
}

impl Dev {
    fn host(&self) -> SlotFields {
        match self {
            Dev::Cpu(_, f) => f.clone(),
            Dev::Gpu(_, f) => f.download().unwrap(),
        }
    }

    fn set_host(&mut self, h: &SlotFields) {
        match self {
            Dev::Cpu(_, f) => *f = h.clone(),
            Dev::Gpu(_, f) => f.replace(h).unwrap(),
        }
    }

    /// The fields raised to the slot capacity of the tree.
    fn grow_fields(&mut self) {
        let cap = on!(&*self, |ex, f| ex.capacity(Pool::Slots).unwrap());
        let mut h = self.host();
        if h.slots() < cap {
            h.grow(cap);
            self.set_host(&h);
        }
    }

    fn snap(&mut self, d: &Derived) -> Snapshot {
        on!(self, |ex, f| snapshot(ex, d).unwrap())
    }
}

/// Several devices and the same mesh on one device (the reference).
struct Run {
    tbox: TreeBox,
    derived: Derived,
    cuts: Cuts,
    reference: Dev,
    devs: Vec<Dev>,
}

fn make_dev(kind: &Kind, f: &Forest, place: Placement) -> (Dev, Derived) {
    match kind {
        Kind::Cpu(split) => {
            let mut ex = CpuTree::new(f.nodes.groups(), 1, *split).unwrap();
            ex.set_placement(place).unwrap();
            load(&mut ex, f).unwrap();
            let d = derive(&mut ex, &f.tbox).unwrap();
            let fields = SlotFields::new(ex.capacity(Pool::Slots).unwrap());
            (Dev::Cpu(ex, fields), d)
        }
        Kind::Gpu => {
            let mut ex = GpuTree::new(0, f.nodes.groups(), 1).unwrap();
            ex.set_placement(place).unwrap();
            load(&mut ex, f).unwrap();
            let d = derive(&mut ex, &f.tbox).unwrap();
            let fields = GpuSlotFields::upload(0, &SlotFields::new(ex.capacity(Pool::Slots).unwrap())).unwrap();
            (Dev::Gpu(ex, fields), d)
        }
    }
}

fn start(t: &Topology, kinds: &[Kind], cuts: &Cuts) -> Run {
    let f = forest_of(t);
    let (reference, derived) = make_dev(&Kind::Cpu(Split::serial()), &f, Placement::single());
    let mut devs = Vec::new();
    for (d, kind) in kinds.iter().enumerate() {
        let (dev, der) = make_dev(kind, &f, Placement::new(d as u32, cuts.clone()).unwrap());
        assert!(der == derived, "device {d} derived another patch list");
        devs.push(dev);
    }
    Run {
        tbox: f.tbox,
        derived,
        cuts: cuts.clone(),
        reference,
        devs,
    }
}

/// Every device writes the field into its own patches and poisons its copies; the reference
/// writes every patch.
fn fill(run: &mut Run, field: &Smooth) {
    let prm = params();
    let derived = run.derived.clone();
    for dev in std::iter::once(&mut run.reference).chain(run.devs.iter_mut()) {
        dev.grow_fields();
        let s = dev.snap(&derived);
        let mut h = dev.host();
        for (k, node, slot, key) in held_patches(&s) {
            if s.nodes.need[node] & NEED_OWN != 0 {
                write_field(&mut h, slot, key, field, &prm[key.level as usize]);
            } else {
                poison(&mut h, slot);
            }
        }
        dev.set_host(&h);
    }
}

/// The exchange of one reason between every pair of devices (8.4): both build the list, the
/// sender gathers, the receiver scatters. Returns the rows sent.
fn transfer(devs: &mut [Dev], n_patches: u64, mask: u8, name: &str) -> u64 {
    let nd = devs.len();
    let mut rows = 0;
    for from in 0..nd {
        for to in 0..nd {
            if from == to {
                continue;
            }
            let (a, b) = (from as u32, to as u32);
            let (nf, sf) = on!(&mut devs[from], |ex, f| multi::peer_list(ex, n_patches, a, b, mask).unwrap());
            let (nt, st) = on!(&mut devs[to], |ex, f| multi::peer_list(ex, n_patches, a, b, mask).unwrap());
            assert_eq!(nf, nt, "{name}: the lists of {from} -> {to} differ");
            let packed = on!(&mut devs[from], |ex, f| f.gather(&sf).unwrap());
            on!(&mut devs[to], |ex, f| f.scatter(&st, &packed).unwrap());
            rows += nf.len() as u64;
        }
    }
    rows
}

/// The node arrays without what differs between devices or is work space.
fn shared(n: &Nodes) -> Nodes {
    let mut c = n.clone();
    c.data.fill(0);
    c.need.fill(0);
    c.peer.fill(0);
    c.dec.fill(0);
    c.dist.fill(0);
    c.dist_next.fill(0);
    c
}

const OPTS: DecideOptions = DecideOptions {
    max_level: 4,
    min_level: 1,
    buffer: 1,
    locked: false,
};

#[derive(Debug, Default)]
struct RoundStats {
    decided: Decided,
    moved: Moved,
    sent: u64,
    compared: u64,
    moved_owned: u64,
}

/// One regrid on every device (8.6) and on the reference.
fn regrid_round(run: &mut Run, rng: &mut Rng, probs: (f64, f64), field: &Smooth, name: &str) -> RoundStats {
    let prm = params();
    let mut st = RoundStats::default();
    // 1. the fields (the step's state: owned patches hold data, copies not yet exchanged)
    fill(run, field);
    // 2. requests on the reference, the same on every device
    let g = on!(&mut run.reference, |ex, f| ex.hwm(Pool::Groups).unwrap());
    let mut rn = on!(&mut run.reference, |ex, f| ex.get_groups(0, g).unwrap());
    for i in 0..rn.state.len() {
        rn.dec[i] = 0;
        rn.lock[i] = 0;
        if rn.state[i] == tree::REAL {
            if rng.chance(probs.0) {
                rn.dec[i] |= tree::DEC_SEED;
            }
            if rng.chance(probs.1) {
                rn.dec[i] |= tree::DEC_COK;
            }
        }
    }
    on!(&mut run.reference, |ex, f| ex.put_groups(&rn, 0).unwrap());
    for (d, dev) in run.devs.iter_mut().enumerate() {
        let mut n = on!(&mut *dev, |ex, f| ex.get_groups(0, g).unwrap());
        assert!(shared(&n) == shared(&rn), "{name}: device {d} has another tree");
        n.dec.copy_from_slice(&rn.dec);
        n.lock.copy_from_slice(&rn.lock);
        on!(&mut *dev, |ex, f| ex.put_groups(&n, 0).unwrap());
    }
    // 3. the decision (here on every device: the same bits as a broadcast of the marks)
    let derived = run.derived.clone();
    st.decided = on!(&mut run.reference, |ex, f| decide(ex, &derived, &OPTS).unwrap());
    let marks = on!(&mut run.reference, |ex, f| ex.get_groups(0, g).unwrap().mark);
    for (d, dev) in run.devs.iter_mut().enumerate() {
        let dd = on!(&mut *dev, |ex, f| decide(ex, &derived, &OPTS).unwrap());
        assert_eq!(dd, st.decided, "{name}: device {d} decided otherwise");
        let m = on!(&mut *dev, |ex, f| ex.get_groups(0, g).unwrap().mark);
        assert!(m == marks, "{name}: device {d} has other marks");
    }
    // 4. move sources: needs, slots, rows; the fields grown; the rows saved
    for dev in run.devs.iter_mut() {
        on!(&mut *dev, |ex, f| multi::prepare_moves(ex, &derived).unwrap());
    }
    for dev in std::iter::once(&mut run.reference).chain(run.devs.iter_mut()) {
        dev.grow_fields();
        on!(&mut *dev, |ex, f| ex.save_rows().unwrap());
    }
    // 5. the move sources from their owners
    st.sent = transfer(&mut run.devs, derived.n_patches(), NEED_MSRC, name);
    // 6. the change
    let mut new_derived = None;
    for (d, dev) in std::iter::once(&mut run.reference).chain(run.devs.iter_mut()).enumerate() {
        let nd = on!(&mut *dev, |ex, f| {
            restructure(ex).unwrap();
            derive(ex, &run.tbox).unwrap()
        });
        match &new_derived {
            None => new_derived = Some(nd),
            Some(r) => assert!(*r == nd, "{name}: device {} derived another patch list", d - 1),
        }
    }
    let nd = new_derived.unwrap();
    // 7. fields grown, flags of every kept slot from the geometry
    for dev in std::iter::once(&mut run.reference).chain(run.devs.iter_mut()) {
        dev.grow_fields();
        let s = dev.snap(&nd);
        let mut h = dev.host();
        for (k, node, slot, key) in held_patches(&s) {
            for c in 0..CELLS {
                h.flags[slot * CELLS + c] = field.flag(centre(key, c).0);
            }
        }
        dev.set_host(&h);
    }
    // 8. the move into own patches, 9. the finish
    st.moved = on!(&mut run.reference, |ex, f| move_data(ex, &nd, f, &prm, STORAGE).unwrap());
    on!(&mut run.reference, |ex, f| finish(ex).unwrap());
    let mut sum = Moved::default();
    for dev in run.devs.iter_mut() {
        let m = on!(&mut *dev, |ex, f| move_data(ex, &nd, f, &prm, STORAGE).unwrap());
        on!(&mut *dev, |ex, f| finish(ex).unwrap());
        sum.patches += m.patches;
        sum.fallback_cells += m.fallback_cells;
    }
    assert_eq!(sum, st.moved, "{name}: the devices moved other patches than one device");
    st.moved_owned = sum.patches;
    run.derived = nd;
    st.compared = check_run(run, name, false);
    st
}


/// Every device against lbm-mesh for the reference's tree and the cuts, its nodes against
/// the reference's, and the flags and the F of the fluid cells of its own real patches
/// (`all`: every own patch, every cell, with M) against the reference's.
fn check_run(run: &mut Run, name: &str, all: bool) -> u64 {
    let derived = run.derived.clone();
    let sr = run.reference.snap(&derived);
    let t = topology_of(&sr, &run.tbox);
    let part = partition_of(&t, &run.cuts);
    let hr = run.reference.host();
    let mut compared = 0;
    for (d, dev) in run.devs.iter_mut().enumerate() {
        let dname = format!("{name}, device {d}");
        let s = dev.snap(&derived);
        let mut lv = Vec::new();
        let want = mesh_needs(&t, &part, d, &mut lv);
        assert_device(&s, &t, &want, &dname);
        let r = on!(&mut *dev, |ex, f| multi::owned_ranges(ex, &derived, d as u32).unwrap());
        assert_owned_ranges(&r, &t, &part, d, &dname);
        assert!(shared(&s.nodes) == shared(&sr.nodes), "{dname}: nodes differ from one device");
        let h = dev.host();
        for k in 0..t.num_patches() {
            let node = s.patches[k] as usize;
            if want[k] & NEED_OWN == 0 || (!all && s.nodes.state[node] != tree::REAL) {
                continue;
            }
            let (a, b) = (s.patch_slots[k] as usize, sr.patch_slots[k] as usize);
            assert!(
                h.flags[a * CELLS..(a + 1) * CELLS] == hr.flags[b * CELLS..(b + 1) * CELLS],
                "{dname}: flags of own patch {k}"
            );
            // A move leaves the F of solid cells as the slot held it (`coupling.h`): after a
            // regrid only fluid cells are data.
            for c in 0..CELLS {
                if !all && h.flags[a * CELLS + c] != 0 {
                    continue;
                }
                let same = (0..Q).all(|q| h.f[(a * Q + q) * CELLS + c] == hr.f[(b * Q + q) * CELLS + c]);
                assert!(same, "{dname}: F of own patch {k}, cell {c} differs from one device");
            }
            if all {
                let ma = &h.m[a * MACRO * CELLS..(a + 1) * MACRO * CELLS];
                let mb = &hr.m[b * MACRO * CELLS..(b + 1) * MACRO * CELLS];
                assert!(
                    ma.iter().zip(mb).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{dname}: M of own patch {k}"
                );
            }
            compared += 1;
        }
    }
    compared
}

/// Device kinds: the GPU (when present) as device 0, the search device.
fn kinds(n: usize, gpu: bool) -> Vec<Kind> {
    let mut v = Vec::new();
    if gpu {
        v.push(Kind::Gpu);
    }
    let cpus = [Split { threads: 5, grain: 1 }, Split { threads: 64, grain: 1 }, Split::serial()];
    for s in cpus {
        if v.len() < n {
            v.push(Kind::Cpu(s));
        }
    }
    v
}

fn cases() -> Vec<(String, Topology, Smooth)> {
    vec![
        (
            "random 3 levels, 4x3x2 periodic in x".into(),
            random_mesh([4, 3, 2], [true, false, false], 4, 3, 0.08),
            Smooth { solid: None },
        ),
        (
            "random 2 levels, 3x3x2 closed, solid ball".into(),
            random_mesh([3, 3, 2], [false; 3], 3, 2, 0.15),
            Smooth {
                solid: Some(([1.4, 1.6, 1.0], 0.45)),
            },
        ),
    ]
}

/// M4: chains of regrids on 2 and 3 devices: the move sources reach the owners of the new
/// patches, and every device's own real patches hold the bits of the same regrid on one
/// device; the tables and needs follow lbm-mesh after every regrid.
#[test]
fn regrids_on_several_devices_match_one() {
    let gpu = gpu_present();
    let (mut moved, mut sent, mut merged) = (0u64, 0u64, 0u64);
    for (name, t, field) in cases() {
        for n_dev in [2usize, 3] {
            let mut rng = Rng(31 + n_dev as u64);
            let part = Partition::from_splits(&t, n_dev, &random_splits(&t, n_dev, &mut rng)).unwrap();
            let cuts = cuts_of(&t, &part);
            let mut run = start(&t, &kinds(n_dev, gpu), &cuts);
            for (r, p) in [(0.01, 0.0), (0.0, 1.0), (0.008, 0.4), (0.005, 1.0)].into_iter().enumerate() {
                let rname = format!("{name}, {n_dev} devices, round {r}");
                let st = regrid_round(&mut run, &mut rng, p, &field, &rname);
                println!(
                    "{rname}: refined {} merged {}, moved {} patches ({} fallback cells), {} rows sent, {} own real patches compared",
                    st.decided.refined, st.decided.merged, st.moved.patches, st.moved.fallback_cells, st.sent, st.compared
                );
                moved += st.moved_owned;
                sent += st.sent;
                merged += st.decided.merged;
            }
        }
    }
    assert!(moved > 0 && sent > 0 && merged > 0, "the chains move, send or merge nothing");
    // Built with CUDA, a machine without a device fails the test here.
    lbm_kernels::gpu_for_test();
}

/// M5: recuts (8.7) between regrids: the patches that change owner reach their new owner,
/// every device's own patches (all roles, F, M and flags) hold what one device holds, the
/// slots no longer needed are released, and regrids after a recut still match one device.
#[test]
fn recuts_move_owned_patches() {
    let gpu = gpu_present();
    let (mut sent_total, mut released_total) = (0u64, 0u64);
    for (name, t, field) in cases() {
        for n_dev in [2usize, 3] {
            let mut rng = Rng(53 + n_dev as u64);
            let part = Partition::from_splits(&t, n_dev, &random_splits(&t, n_dev, &mut rng)).unwrap();
            let mut run = start(&t, &kinds(n_dev, gpu), &cuts_of(&t, &part));
            fill(&mut run, &field);
            for r in 0..4 {
                let rname = format!("{name}, {n_dev} devices, recut {r}");
                // new cuts at random split points of the current tree
                let derived = run.derived.clone();
                let sr = run.reference.snap(&derived);
                let tt = topology_of(&sr, &run.tbox);
                let new_part = Partition::from_splits(&tt, n_dev, &random_splits(&tt, n_dev, &mut rng)).unwrap();
                let new_cuts = cuts_of(&tt, &new_part);
                let old_part = partition_of(&tt, &run.cuts);
                let changing = (0..tt.num_patches() as u32)
                    .filter(|&k| old_part.owner(k) != new_part.owner(k))
                    .count() as u64;
                for (d, dev) in run.devs.iter_mut().enumerate() {
                    let place = Placement {
                        device: d as u32,
                        cuts: new_cuts.clone(),
                        old: Some(run.cuts.clone()),
                    };
                    on!(&mut *dev, |ex, f| {
                        ex.set_placement(place).unwrap();
                        multi::prepare_recut(ex, &derived).unwrap()
                    });
                    dev.grow_fields();
                }
                let sent = transfer(&mut run.devs, derived.n_patches(), NEED_MIG, &rname);
                assert_eq!(sent, changing, "{rname}: rows sent and patches changing owner");
                let mut released = 0;
                for (d, dev) in run.devs.iter_mut().enumerate() {
                    let place = Placement::new(d as u32, new_cuts.clone()).unwrap();
                    released += on!(&mut *dev, |ex, f| {
                        ex.set_placement(place).unwrap();
                        multi::finish_recut(ex, &derived).unwrap()
                    });
                }
                run.cuts = new_cuts;
                let compared = check_run(&mut run, &rname, true);
                println!("{rname}: {sent} patches changed owner, {released} slots released, {compared} own patches compared");
                sent_total += sent;
                released_total += released;
                // a regrid after the recut
                let gname = format!("{name}, {n_dev} devices, regrid after recut {r}");
                let st = regrid_round(&mut run, &mut rng, [(0.01, 0.3), (0.005, 1.0)][r % 2], &field, &gname);
                println!(
                    "{gname}: refined {} merged {}, moved {}, {} rows sent",
                    st.decided.refined, st.decided.merged, st.moved.patches, st.sent
                );
                fill(&mut run, &field);
            }
        }
    }
    assert!(sent_total > 0 && released_total > 0, "the recuts move or release nothing");
    // Built with CUDA, a machine without a device fails the test here.
    lbm_kernels::gpu_for_test();
}

/// Slot rows go between the CPU and the GPU in the packed layout: a gather on one and a
/// scatter on the other copy the rows bit for bit, other rows keep theirs.
#[test]
fn slot_rows_cross_devices() {
    let gpu = gpu_present();
    let mut rng = Rng(99);
    let n = 37u64;
    let mut a = SlotFields::new(n);
    for v in a.f.iter_mut() {
        *v = rng.next_u64();
    }
    for v in a.m.iter_mut() {
        *v = f64::from_bits(rng.next_u64() >> 2);
    }
    for v in a.flags.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    let mut b = SlotFields::new(n);
    let src: Vec<u64> = vec![3, 0, 36, 17, 5];
    let dst: Vec<u64> = vec![10, 11, 2, 35, 20];
    let packed = a.gather(&src).unwrap();
    assert_eq!(packed.len(), src.len() * (Q * CELLS * 8 + MACRO * CELLS * 8 + CELLS));
    let mut want = b.clone();
    want.scatter(&dst, &packed).unwrap();
    for (&s, &d) in src.iter().zip(&dst) {
        let (s, d) = (s as usize, d as usize);
        assert!(want.f[d * Q * CELLS..(d + 1) * Q * CELLS] == a.f[s * Q * CELLS..(s + 1) * Q * CELLS]);
        assert!(want.flags[d * CELLS..(d + 1) * CELLS] == a.flags[s * CELLS..(s + 1) * CELLS]);
    }
    let untouched: HashSet<u64> = dst.iter().copied().collect();
    for sl in 0..n {
        if !untouched.contains(&sl) {
            let s = sl as usize;
            assert!(want.f[s * Q * CELLS..(s + 1) * Q * CELLS].iter().all(|&v| v == 0));
        }
    }
    // out-of-range slots are refused
    assert!(a.gather(&[n]).is_err());
    assert!(b.scatter(&[n], &packed[..packed.len() / src.len()]).is_err());
    if gpu {
        let mut ga = GpuSlotFields::upload(0, &a).unwrap();
        let gp = ga.gather(&src).unwrap();
        assert!(gp == packed, "GPU gather differs from the CPU's");
        let mut gb = GpuSlotFields::upload(0, &b).unwrap();
        gb.scatter(&dst, &packed).unwrap();
        assert!(gb.download().unwrap() == want, "GPU scatter differs from the CPU's");
        assert!(ga.gather(&[n]).is_err());
    }
    // Built with CUDA, a machine without a device fails the test here.
    lbm_kernels::gpu_for_test();
}

// ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
// ------------------------------------------------------------------ M7: an own set

/// A random own set of the finest level of `t` (some of its real leaves and a key that is no
/// patch) and random cuts of `n_dev` devices in the order of its cut keys.
fn own_case(t: &Topology, n_dev: usize, top: bool, rng: &mut Rng) -> (OwnSet, Cuts) {
    let lw = t.num_levels() - 1;
    let mut keys: Vec<u64> = t.leaves().iter().filter(|k| k.level as usize == lw).map(|k| k.morton()).filter(|_| rng.chance(0.4)).collect();
    keys.push(t.leaves().iter().filter(|k| k.level as usize == lw).map(|k| k.morton()).max().unwrap_or(0) + 1);
    keys.sort_unstable();
    keys.dedup();
    let set = OwnSet::new(lw, top, keys).unwrap();
    let cuts: Vec<Vec<u64>> = (0..t.num_levels())
        .map(|l| {
            let mut at: Vec<u64> = t.leaves().iter().filter(|k| k.level as usize == l).map(|k| set.cut_key(l, k.morton())).collect();
            at.sort_unstable();
            let mut pick: Vec<usize> = (1..n_dev).map(|_| rng.below(at.len() as u64 + 1) as usize).collect();
            pick.sort_unstable();
            pick.into_iter().map(|i| at.get(i).copied().unwrap_or(u64::MAX)).collect()
        })
        .collect();
    (set.clone(), Cuts::new(n_dev as u32, cuts).unwrap().with_own(Some(set)))
}

/// The patches of every level and role of a snapshot by key, and the keys in list order.
fn role_keys(s: &Snapshot) -> Vec<[Vec<u64>; 3]> {
    s.derived
        .ranges
        .iter()
        .map(|r| [0, 1, 2].map(|j| (r[j]..r[j + 1]).map(|k| s.nodes.key[s.patches[k as usize] as usize]).collect()))
        .collect()
}

/// M7 (C-D96): with an own set the tree lists the patches of its level apart, in the order of
/// their cut keys, every role (the same patches as without one); the patches a device owns by
/// the cuts are its owned ranges and carry its OWN flag; CPU splits give the same bits.
#[test]
fn an_own_set_lists_its_level_by_the_cut_keys() {
    let mut checked = 0usize;
    for (name, t) in meshes() {
        if t.num_levels() < 2 {
            continue;
        }
        let f = forest_of(&t);
        let lw = t.num_levels() - 1;
        let mut plain = CpuTree::new(f.nodes.groups(), 1, Split::serial()).unwrap();
        load(&mut plain, &f).unwrap();
        let der = derive(&mut plain, &f.tbox).unwrap();
        let plain = role_keys(&snapshot(&mut plain, &der).unwrap());
        let mut rng = Rng(0x0c0d96 ^ t.num_patches() as u64);
        for n_dev in [2usize, 3] {
            for top in [false, true] {
                let (set, cuts) = own_case(&t, n_dev, top, &mut rng);
                for d in 0..n_dev {
                    let dname = format!("{name}, {n_dev} devices, top {top}, device {d}");
                    let mut runs = Vec::new();
                    for (sname, split) in cpu_splits() {
                        let mut c = CpuTree::new(f.nodes.groups(), 1, split).unwrap();
                        c.set_own(Some(set.clone())).unwrap();
                        runs.push((sname, fresh(&mut c, &f, Placement::new(d as u32, cuts.clone()).unwrap())));
                    }
                    let (bname, (s0, r0)) = &runs[0];
                    for (rname, (s, r)) in &runs[1..] {
                        assert!(s == s0, "{dname}: {rname} differs from {bname}");
                        assert!(r == r0, "{dname}: {rname} owned ranges differ");
                    }
                    let got = role_keys(s0);
                    for (l, roles) in got.iter().enumerate() {
                        for (j, keys) in roles.iter().enumerate() {
                            let ck: Vec<u64> = keys.iter().map(|&k| set.cut_key(l, k)).collect();
                            assert!(ck.windows(2).all(|w| w[0] < w[1]), "{dname}: level {l} role {j} not in the order of the cut keys");
                            let mut sorted = keys.clone();
                            sorted.sort_unstable();
                            assert_eq!(sorted, plain[l][j], "{dname}: level {l} role {j} lists other patches");
                            let at = s0.derived.ranges[l][j];
                            let [a, b] = r0[l][j];
                            for (i, &k) in keys.iter().enumerate() {
                                let mine = cuts.owner(l, k) == d as u32;
                                let pos = at + i as u64;
                                let range = format!("{dname}: level {l} role {j} key {k} and the owned range [{a}, {b})");
                                assert_eq!(mine, (a..b).contains(&pos), "{range}");
                                let node = s0.patches[pos as usize] as usize;
                                assert_eq!(s0.nodes.need[node] & NEED_OWN != 0, mine, "{dname}: OWN of level {l} key {k}");
                            }
                            if l == lw && j == 0 && keys.iter().any(|&k| set.contains(k)) {
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 0, "no mesh had a real patch of the set");
}
// ==================== own set of a level: end
