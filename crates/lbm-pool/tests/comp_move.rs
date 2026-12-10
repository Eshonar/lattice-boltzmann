//! The compressible part of the data move of a regrid (`docs/spec/amr_pool.md` 6.9,
//! `docs/spec/compressible.md` 13.8), regrid after regrid on random meshes: E, its remainder r
//! and A of every new real patch are the level rules of `lbm_kernels::comp::level` applied
//! cell by cell to the fields before the move, with the kernel rows of the old tree; with
//! every cell fluid and holding E, the sum of `E * N_l + r` over the real cells does not
//! change; the CPU with several splits and the GPU give the same bits.

use lbm_kernels::comp::{ENERGY_NONE, level};
use lbm_mesh::{AdaptOptions, Domain, PatchKey, Topology, adapt};
use lbm_pool::comp_move::{CompMoveExec, CompSlotFields, GpuCompSlotFields, move_comp};
use lbm_pool::tree::{
    self, DecideOptions, Derived, Forest, Pool, Snapshot, Transfer, TreeBox, TreeExec, decide, derive, finish,
    load, restructure, snapshot, transfer_of,
};
use lbm_pool::{CpuTree, GpuTree, Split};

const CELLS: usize = 64;
const N_MACRO: usize = 7;

const OPTS: DecideOptions = DecideOptions {
    max_level: 4,
    min_level: 1,
    buffer: 1,
    locked: false,
};
/// The finest level of the run: N_l = 8^(FINEST - l).
const FINEST: u8 = 4;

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

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn chance(&mut self, p: f64) -> bool {
        self.uniform() < p
    }
}

fn gpu_present() -> bool {
    lbm_kernels::gpu_count().unwrap_or(0) >= 1
}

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

/// The setting of one chain: a solid ball (cells inside are not fluid) and the share of
/// fluid cells without total energy.
#[derive(Clone, Copy)]
struct Setting {
    solid: Option<([f64; 3], f64)>,
    none: f64,
}

impl Setting {
    fn flag(&self, x: [f64; 3]) -> u8 {
        match self.solid {
            Some((c, r)) => {
                let d2: f64 = (0..3).map(|k| (x[k] - c[k]) * (x[k] - c[k])).sum();
                u8::from(d2 < r * r)
            }
            None => 0,
        }
    }
}

/// Cell centre of cell `c` of the patch `key`, in level-0 patch units.
fn centre(key: PatchKey, c: usize) -> [f64; 3] {
    let (lo, hi) = key.unit_box();
    let h = (hi[0] - lo[0]) / 4.0;
    let ijk = [c & 3, (c >> 2) & 3, c >> 4];
    std::array::from_fn(|a| lo[a] + (ijk[a] as f64 + 0.5) * h)
}

/// Every patch of the snapshot: (node, slot, key).
fn patches_of(s: &Snapshot) -> Vec<(usize, usize, PatchKey)> {
    (0..s.patches.len())
        .map(|k| {
            let node = s.patches[k] as usize;
            let key = PatchKey::from_morton(s.nodes.level[node], s.nodes.key[node]);
            (node, s.patch_slots[k] as usize, key)
        })
        .collect()
}

fn subunits(level: usize) -> u32 {
    level::energy_subunits((FINEST as usize - level) as u32)
}

/// Random state in every slot of the snapshot: E about 1.5 in units of 2^-60 with a smooth
/// part and noise (so the slopes are neither all zero nor all limited), r below N of the
/// level, A, drho and the flags of the geometry.
fn fill(s: &Snapshot, set: &Setting, rng: &mut Rng, f: &mut CompSlotFields) {
    for (node, slot, key) in patches_of(s) {
        let level = s.nodes.level[node] as usize;
        let n = subunits(level);
        for c in 0..CELLS {
            let x = centre(key, c);
            let i = slot * CELLS + c;
            let smooth = 1.5 + 0.2 * (0.7 * x[0]).sin() * (0.5 * x[1]).cos() + 0.05 * x[2];
            let noise = (rng.uniform() - 0.5) * 1e-3;
            f.e[i] = ((smooth + noise) * (1u64 << 60) as f64) as i64;
            f.r[i] = (rng.next_u64() % n as u64) as u32;
            if rng.chance(set.none) {
                f.e[i] = ENERGY_NONE;
                f.r[i] = 0;
            }
            f.a[i] = 0.9 + 0.2 * rng.uniform();
            for k in 0..N_MACRO {
                f.m[(slot * N_MACRO + k) * CELLS + c] = if k == 0 { 2e-3 * (rng.uniform() - 0.5) } else { 0.1 * k as f64 };
            }
            f.flags[i] = set.flag(x);
        }
    }
}

/// The flags of every slot of the snapshot from the geometry (new slots included).
fn set_flags(s: &Snapshot, set: &Setting, f: &mut CompSlotFields) {
    for (_, slot, key) in patches_of(s) {
        for c in 0..CELLS {
            f.flags[slot * CELLS + c] = set.flag(centre(key, c));
        }
    }
}

/// E of the cell (x, y, z) around the patch whose kernel row is `nb` (old rows), as the move
/// reads it: none where the patch is missing or the cell is not fluid.
fn energy_near(f: &CompSlotFields, nb: &[i64], x: i32, y: i32, z: i32) -> i64 {
    let slot = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    let p = nb[slot as usize];
    if p < 0 {
        return ENERGY_NONE;
    }
    let i = p as usize * CELLS + ((x & 3) + 4 * (y & 3) + 16 * (z & 3)) as usize;
    if f.flags[i] == 0 { f.e[i] } else { ENERGY_NONE }
}

/// What the move must give: the level rules applied cell by cell to `before`, with the rows
/// of the old tree (`old.nbr`) and the transfers read between the derive and the finish.
fn expected(old: &Snapshot, mid: &Snapshot, before: &CompSlotFields) -> (CompSlotFields, u64) {
    let mut out = before.clone();
    let mut moved = 0u64;
    let d = &mid.derived;
    for l in 0..d.n_levels() {
        for k in d.ranges[l][0]..d.ranges[l][1] {
            let node = mid.patches[k as usize];
            let dst = mid.patch_slots[k as usize] as usize;
            match transfer_of(&mid.nodes, node) {
                Transfer::Copy => {}
                Transfer::Prolong { src: p, octant } => {
                    moved += 1;
                    let p = p as usize;
                    let nb = &old.nbr[p * 27..p * 27 + 27];
                    let n_child = subunits(l);
                    for c in 0..CELLS {
                        let di = dst * CELLS + c;
                        if before.flags[di] != 0 {
                            continue;
                        }
                        let (x, y, z) = ((c & 3) as i32, ((c >> 2) & 3) as i32, (c >> 4) as i32);
                        let o = octant as i32;
                        let (px, py, pz) =
                            (2 * (o & 1) + (x >> 1), 2 * ((o >> 1) & 1) + (y >> 1), 2 * ((o >> 2) & 1) + (z >> 1));
                        let pc = p * CELLS + (px + 4 * py + 16 * pz) as usize;
                        let e_p = energy_near(before, nb, px, py, pz);
                        let r_p = if e_p == ENERGY_NONE { 0 } else { before.r[pc] };
                        let slope = [
                            level::energy_slope(
                                energy_near(before, nb, px - 1, py, pz),
                                e_p,
                                energy_near(before, nb, px + 1, py, pz),
                            ),
                            level::energy_slope(
                                energy_near(before, nb, px, py - 1, pz),
                                e_p,
                                energy_near(before, nb, px, py + 1, pz),
                            ),
                            level::energy_slope(
                                energy_near(before, nb, px, py, pz - 1),
                                e_p,
                                energy_near(before, nb, px, py, pz + 1),
                            ),
                        ];
                        let (e8, r8) = level::prolong_energy(e_p, r_p, &slope, n_child).unwrap();
                        let kk = ((x & 1) + 2 * (y & 1) + 4 * (z & 1)) as usize;
                        out.e[di] = e8[kk];
                        out.r[di] = r8[kk];
                        out.a[di] = before.a[pc];
                    }
                }
                Transfer::Restrict { src: kids } => {
                    moved += 1;
                    let n_child = subunits(l + 1);
                    for c in 0..CELLS {
                        let di = dst * CELLS + c;
                        if before.flags[di] != 0 {
                            continue;
                        }
                        let (x, y, z) = (c & 3, (c >> 2) & 3, c >> 4);
                        let kid = kids[(x >> 1) + 2 * (y >> 1) + 4 * (z >> 1)] as usize;
                        let (mut e8, mut r8) = ([0i64; 8], [0u32; 8]);
                        let (mut drho8, mut a8, mut fluid8) = ([0f64; 8], [0f64; 8], [false; 8]);
                        for k in 0..8 {
                            let cell = (2 * (x & 1) + (k & 1)) + 4 * (2 * (y & 1) + ((k >> 1) & 1)) + 16 * (2 * (z & 1) + (k >> 2));
                            let i = kid * CELLS + cell;
                            fluid8[k] = before.flags[i] == 0;
                            e8[k] = before.e[i];
                            r8[k] = if e8[k] == ENERGY_NONE { 0 } else { before.r[i] };
                            drho8[k] = before.m[kid * N_MACRO * CELLS + cell];
                            a8[k] = before.a[i];
                        }
                        let all = fluid8.iter().all(|&b| b);
                        let (ep, rp) = level::restrict_energy(&e8, &r8, all, n_child).unwrap();
                        out.e[di] = ep;
                        out.r[di] = rp;
                        out.a[di] = level::restrict_entropy(&drho8, &a8, &fluid8).unwrap();
                    }
                }
            }
        }
    }
    (out, moved)
}

/// The energy of the real fluid cells, `sum (E * N_l + r)`, in units of 2^-60 times a finest
/// cell; None when a real fluid cell has no total energy.
fn energy_sum(s: &Snapshot, f: &CompSlotFields) -> Option<i128> {
    let d = &s.derived;
    let mut sum = 0i128;
    for l in 0..d.n_levels() {
        let n = subunits(l) as i128;
        for k in d.ranges[l][0]..d.ranges[l][1] {
            let slot = s.patch_slots[k as usize] as usize;
            for c in 0..CELLS {
                let i = slot * CELLS + c;
                if f.flags[i] != 0 {
                    continue;
                }
                if f.e[i] == ENERGY_NONE {
                    return None;
                }
                sum += f.e[i] as i128 * n + f.r[i] as i128;
            }
        }
    }
    Some(sum)
}

/// Random requests on the real nodes.
fn request<E: TreeExec>(ex: &mut E, rng: &mut Rng, p_refine: f64, p_coarsen: f64) {
    let g = ex.hwm(Pool::Groups).unwrap();
    let mut n = ex.get_groups(0, g).unwrap();
    for i in 0..n.state.len() {
        n.dec[i] = 0;
        n.lock[i] = 0;
        if n.state[i] == tree::REAL {
            if rng.chance(p_refine) {
                n.dec[i] |= tree::DEC_SEED;
            }
            if rng.chance(p_coarsen) {
                n.dec[i] |= tree::DEC_COK;
            }
        }
    }
    ex.put_groups(&n, 0).unwrap();
}

/// One regrid with the compressible move.
struct Round {
    refined: u64,
    merged: u64,
    moved: u64,
    fields: CompSlotFields,
    expected: (CompSlotFields, u64),
    energy: (Option<i128>, Option<i128>),
}

#[allow(clippy::too_many_arguments)]
fn regrid_comp<E: CompMoveExec>(
    ex: &mut E,
    tbox: &TreeBox,
    derived: &mut Derived,
    fields: &mut E::CompFields,
    to_host: &dyn Fn(&E::CompFields) -> CompSlotFields,
    to_dev: &dyn Fn(&mut E::CompFields, &CompSlotFields),
    rng: &mut Rng,
    probs: (f64, f64),
    set: &Setting,
) -> Round {
    request(ex, rng, probs.0, probs.1);
    let dec = decide(ex, derived, &OPTS).unwrap();
    let old = snapshot(ex, derived).unwrap();
    let before_sum = energy_sum(&old, &to_host(fields));
    ex.save_rows().unwrap();
    restructure(ex).unwrap();
    let d = derive(ex, tbox).unwrap();
    let mid = snapshot(ex, &d).unwrap();
    let mut host = to_host(fields);
    host.grow(ex.capacity(Pool::Slots).unwrap());
    set_flags(&mid, set, &mut host);
    to_dev(fields, &host);
    let want = expected(&old, &mid, &host);
    let moved = move_comp(ex, &d, fields, FINEST).unwrap();
    finish(ex).unwrap();
    let after = to_host(fields);
    let after_sum = energy_sum(&mid, &after);
    *derived = d;
    Round {
        refined: dec.refined,
        merged: dec.merged,
        moved,
        fields: after,
        expected: want,
        energy: (before_sum, after_sum),
    }
}

fn chain<E: CompMoveExec>(
    ex: &mut E,
    t: &Topology,
    set: &Setting,
    seed: u64,
    to_host: &dyn Fn(&E::CompFields) -> CompSlotFields,
    make: &dyn Fn(&CompSlotFields) -> E::CompFields,
    to_dev: &dyn Fn(&mut E::CompFields, &CompSlotFields),
) -> Vec<Round> {
    let forest = forest_of(t);
    load(ex, &forest).unwrap();
    let mut d = derive(ex, &forest.tbox).unwrap();
    let s = snapshot(ex, &d).unwrap();
    let mut rng = Rng(seed);
    let mut host = CompSlotFields::new(ex.capacity(Pool::Slots).unwrap(), N_MACRO);
    fill(&s, set, &mut rng, &mut host);
    let mut fields = make(&host);
    let probs = [(0.15, 0.0), (0.0, 1.0), (0.1, 0.4), (0.05, 1.0)];
    probs
        .iter()
        .map(|&p| regrid_comp(ex, &forest.tbox, &mut d, &mut fields, to_host, to_dev, &mut rng, p, set))
        .collect()
}

fn cpu_chain(split: Split, t: &Topology, set: &Setting, seed: u64) -> Vec<Round> {
    let mut ex = CpuTree::new(1, 1, split).unwrap();
    chain(
        &mut ex,
        t,
        set,
        seed,
        &|f: &CompSlotFields| f.clone(),
        &|h: &CompSlotFields| h.clone(),
        &|f: &mut CompSlotFields, h: &CompSlotFields| *f = h.clone(),
    )
}

fn gpu_chain(t: &Topology, set: &Setting, seed: u64) -> Vec<Round> {
    let mut ex = GpuTree::new(0, 1, 1).unwrap();
    chain(
        &mut ex,
        t,
        set,
        seed,
        &|f: &GpuCompSlotFields| f.download().unwrap(),
        &|h: &CompSlotFields| GpuCompSlotFields::upload(0, h).unwrap(),
        &|f: &mut GpuCompSlotFields, h: &CompSlotFields| f.replace(h).unwrap(),
    )
}

fn cases() -> Vec<(&'static str, Topology, Setting)> {
    vec![
        (
            "random 3 levels, 4x3x2 periodic in x, all fluid",
            random_mesh([4, 3, 2], [true, false, false], 11, 3, 0.08),
            Setting { solid: None, none: 0.0 },
        ),
        (
            "random 2 levels, 3x3x2 closed, solid ball, 2 % without E",
            random_mesh([3, 3, 2], [false; 3], 12, 2, 0.15),
            Setting {
                solid: Some(([1.4, 1.6, 1.0], 0.7)),
                none: 0.02,
            },
        ),
    ]
}

/// The moves are the level rules, cell by cell, and keep the energy of an all-fluid mesh.
#[test]
fn moves_are_the_level_rules() {
    for (name, t, set) in cases() {
        let rounds = cpu_chain(Split::serial(), &t, &set, 3);
        let (mut refined, mut merged) = (0, 0);
        for (r, round) in rounds.iter().enumerate() {
            println!(
                "{name}, round {r}: refined {} merged {}, moved {} patches, energy {:?} -> {:?}",
                round.refined, round.merged, round.moved, round.energy.0, round.energy.1
            );
            let (want, moved) = &round.expected;
            assert_eq!(round.moved, *moved, "{name}, round {r}: moved patches");
            assert!(round.fields.e == want.e, "{name}, round {r}: E differs");
            assert!(round.fields.r == want.r, "{name}, round {r}: r differs");
            assert!(
                round.fields.a.iter().zip(&want.a).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{name}, round {r}: A differs"
            );
            assert!(round.fields.m == want.m && round.fields.flags == want.flags, "{name}, round {r}: M or flags changed");
            if set.solid.is_none() && set.none == 0.0 {
                assert!(round.energy.0.is_some(), "{name}, round {r}: a cell without E");
                assert_eq!(round.energy.0, round.energy.1, "{name}, round {r}: energy changed");
            }
            refined += round.refined;
            merged += round.merged;
        }
        assert!(refined > 0 && merged > 0, "{name}: refined {refined}, merged {merged}");
    }
}

/// The CPU with any split and the GPU give the same bits.
#[test]
fn cpu_splits_and_gpu_agree() {
    for (name, t, set) in cases() {
        let want = cpu_chain(Split::serial(), &t, &set, 5);
        let mut others = vec![
            ("cpu 5 threads", cpu_chain(Split { threads: 5, grain: 1 }, &t, &set, 5)),
            ("cpu 64 threads", cpu_chain(Split { threads: 64, grain: 1 }, &t, &set, 5)),
        ];
        if gpu_present() {
            others.push(("gpu", gpu_chain(&t, &set, 5)));
        } else {
            println!("no GPU: CPU splits only");
        }
        let total: u64 = want.iter().map(|r| r.moved).sum();
        println!("{name}: {total} patches moved over {} rounds", want.len());
        for (dev, got) in others {
            for (r, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.moved, w.moved, "{name}, {dev}, round {r}: moved");
                assert!(
                    g.fields.e == w.fields.e
                        && g.fields.r == w.fields.r
                        && g.fields.a.iter().zip(&w.fields.a).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{name}, {dev}, round {r}: fields differ"
                );
            }
        }
    }
}
