//! The data move of a regrid (`docs/spec/amr_pool.md` section 6.3, step 5): every real patch
//! the change made gets what the level coupling's operators (`lbm_kernels::coupling`) give
//! from the old slots and the kernel rows before the derive, the other slots keep their bits,
//! a smooth field survives refinement and merging, and the CPU with several splits and the GPU
//! give the same bits over chains of regrids.

use lbm_kernels::coupling::{CoveredLinks, GhostLinks, prolong, rebuild_cell, restrict};
use lbm_kernels::{HostLevel, Params, Storage};
use lbm_mesh::{AdaptOptions, Domain, PatchKey, Topology, adapt};
use lbm_pool::data_move::{GpuSlotFields, MoveExec, Moved, SlotFields, move_data};
use lbm_pool::tree::{
    self, DecideOptions, Derived, Forest, Pool, Snapshot, Transfer, TreeBox,
    TreeExec, decide, derive, finish, load, restructure, snapshot, transfer_of,
};
use lbm_pool::{CpuTree, GpuTree, Split};

const CELLS: usize = 64;
const Q: usize = 27;
const STORAGE: Storage = Storage::Fp64;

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

/// Acoustic scaling: the lattice viscosity doubles from one level to the next finer one.
fn params() -> Vec<Params> {
    (0..6).map(|l| Params::new(2e-4 * (1u64 << l) as f64, 0.6)).collect()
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

/// A smooth field in level-0 patch units: density deviation and velocity, cubic in each
/// coordinate (the coarse-to-fine interpolant is exact for it), and its gradient.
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
        // grad[a][b] = d u_b / d x_a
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

/// Cell centre of cell `c` of the patch `key`, in level-0 patch units, and the cell size.
fn centre(key: PatchKey, c: usize) -> ([f64; 3], f64) {
    let (lo, hi) = key.unit_box();
    let h = (hi[0] - lo[0]) / 4.0;
    let ijk = [c & 3, (c >> 2) & 3, c >> 4];
    (std::array::from_fn(|a| lo[a] + (ijk[a] as f64 + 0.5) * h), h)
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

/// Writes the smooth field into every slot of the snapshot: M, flags, and F rebuilt from the
/// field and its gradient in the lattice units of the patch's level.
fn fill(s: &Snapshot, field: &Smooth, prm: &[Params], f: &mut SlotFields) {
    for (node, slot, key) in patches_of(s) {
        let level = s.nodes.level[node] as usize;
        for c in 0..CELLS {
            let (x, h) = centre(key, c);
            let (drho, u, g, gr) = field.at(x);
            let gl: [[f64; 3]; 3] = std::array::from_fn(|a| std::array::from_fn(|b| g[a][b] * h));
            let grl: [f64; 3] = std::array::from_fn(|a| gr[a] * h);
            let df = rebuild_cell(&prm[level], drho, u, &gl, grl).unwrap();
            for q in 0..Q {
                f.f[(slot * Q + q) * CELLS + c] = df[q].to_bits();
            }
            let m = [drho, u[0], u[1], u[2]];
            for k in 0..4 {
                f.m[(slot * 4 + k) * CELLS + c] = m[k];
            }
            f.flags[slot * CELLS + c] = field.flag(x);
        }
    }
}

/// The flags of every slot of the snapshot from the geometry (new slots included).
fn set_flags(s: &Snapshot, field: &Smooth, f: &mut SlotFields) {
    for (_, slot, key) in patches_of(s) {
        for c in 0..CELLS {
            f.flags[slot * CELLS + c] = field.flag(centre(key, c).0);
        }
    }
}

/// A slot-indexed host level of `fields` with the kernel rows `rows` (`[slot][27]`, shorter
/// rows are -1).
fn host_level(fields: &SlotFields, rows: &[i64]) -> HostLevel {
    let n = fields.slots() as usize;
    let mut lv = HostLevel::new(n, STORAGE, Vec::new()).unwrap();
    lv.f_src_bits_mut().copy_from_slice(&fields.f);
    lv.m_mut().copy_from_slice(&fields.m);
    lv.flags_mut().copy_from_slice(&fields.flags);
    let nb = lv.nbr_mut();
    for (i, e) in nb.iter_mut().enumerate() {
        *e = rows.get(i).copied().unwrap_or(-1);
    }
    lv
}

/// What the move must give: the coupling operators applied patch by patch to the fields
/// before the move, with the rows of the old tree (`old.nbr`) and the transfers read from
/// the tree between the derive and the finish (`mid`).
fn expected(old: &Snapshot, mid: &Snapshot, before: &SlotFields, prm: &[Params]) -> (SlotFields, u64, u64) {
    let src = host_level(before, &old.nbr);
    let mut out = host_level(before, &old.nbr);
    let (mut moved, mut fallback) = (0u64, 0u64);
    let d = &mid.derived;
    for l in 0..d.n_levels() {
        for k in d.ranges[l][0]..d.ranges[l][1] {
            let node = mid.patches[k as usize];
            let dst = mid.patch_slots[k as usize];
            match transfer_of(&mid.nodes, node) {
                Transfer::Copy => {}
                Transfer::Prolong { src: p, octant } => {
                    let links = GhostLinks {
                        first: dst,
                        src: vec![p],
                        octant: vec![octant],
                    };
                    fallback += prolong(&src, &prm[l.saturating_sub(1)], &mut out, &prm[l], &links).unwrap();
                    moved += 1;
                }
                Transfer::Restrict { src: kids } => {
                    let links = CoveredLinks {
                        first: dst,
                        children: kids.to_vec(),
                    };
                    restrict(&src, &prm[l + 1], &mut out, &prm[l], &links).unwrap();
                    moved += 1;
                }
            }
        }
    }
    let mut f = before.clone();
    f.f.copy_from_slice(out.f_src_bits());
    (f, moved, fallback)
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

/// One regrid with data on a device. `put`/`get` move the fields between the host and the
/// device form.
struct Round {
    moved: Moved,
    refined: u64,
    merged: u64,
    fields: SlotFields,
    expected: (SlotFields, u64, u64),
}

const OPTS: DecideOptions = DecideOptions {
    max_level: 4,
    min_level: 1,
    buffer: 1,
    locked: false,
};

#[allow(clippy::too_many_arguments)]
fn regrid_with_data<E: MoveExec>(
    ex: &mut E,
    tbox: &TreeBox,
    derived: &mut Derived,
    fields: &mut E::Fields,
    to_host: &dyn Fn(&E::Fields) -> SlotFields,
    to_dev: &dyn Fn(&mut E::Fields, &SlotFields),
    rng: &mut Rng,
    probs: (f64, f64),
    field: &Smooth,
) -> Round {
    let prm = params();
    request(ex, rng, probs.0, probs.1);
    let dec = decide(ex, derived, &OPTS).unwrap();
    let old = snapshot(ex, derived).unwrap();
    ex.save_rows().unwrap();
    restructure(ex).unwrap();
    let d = derive(ex, tbox).unwrap();
    let mid = snapshot(ex, &d).unwrap();
    // fields over the slot capacity, flags of the new slots from the geometry
    let mut host = to_host(fields);
    host.grow(ex.capacity(Pool::Slots).unwrap());
    set_flags(&mid, field, &mut host);
    to_dev(fields, &host);
    let want = expected(&old, &mid, &host, &prm);
    let moved = move_data(ex, &d, fields, &prm, STORAGE).unwrap();
    finish(ex).unwrap();
    *derived = d;
    Round {
        moved,
        refined: dec.refined,
        merged: dec.merged,
        fields: to_host(fields),
        expected: want,
    }
}

/// Loads a mesh, fills the field and returns the derived tree and the host fields.
fn start<E: TreeExec>(ex: &mut E, t: &Topology, field: &Smooth) -> (TreeBox, Derived, SlotFields) {
    let forest = forest_of(t);
    load(ex, &forest).unwrap();
    let d = derive(ex, &forest.tbox).unwrap();
    let s = snapshot(ex, &d).unwrap();
    let mut f = SlotFields::new(ex.capacity(Pool::Slots).unwrap());
    fill(&s, field, &params(), &mut f);
    (forest.tbox, d, f)
}

/// The chain of regrids of one mesh on one device: every round's fields.
fn chain<E: MoveExec>(
    ex: &mut E,
    t: &Topology,
    field: &Smooth,
    seed: u64,
    to_host: &dyn Fn(&E::Fields) -> SlotFields,
    make: &dyn Fn(&SlotFields) -> E::Fields,
    to_dev: &dyn Fn(&mut E::Fields, &SlotFields),
) -> Vec<Round> {
    let (tbox, mut d, host) = start(ex, t, field);
    let mut fields = make(&host);
    let mut rng = Rng(seed);
    let probs = [(0.15, 0.0), (0.0, 1.0), (0.1, 0.4), (0.05, 1.0)];
    probs
        .iter()
        .map(|&p| regrid_with_data(ex, &tbox, &mut d, &mut fields, to_host, to_dev, &mut rng, p, field))
        .collect()
}

fn cpu_chain(split: Split, t: &Topology, field: &Smooth, seed: u64) -> Vec<Round> {
    let mut ex = CpuTree::new(1, 1, split).unwrap();
    chain(
        &mut ex,
        t,
        field,
        seed,
        &|f: &SlotFields| f.clone(),
        &|h: &SlotFields| h.clone(),
        &|f: &mut SlotFields, h: &SlotFields| *f = h.clone(),
    )
}

fn gpu_chain(t: &Topology, field: &Smooth, seed: u64) -> Vec<Round> {
    let mut ex = GpuTree::new(0, 1, 1).unwrap();
    chain(
        &mut ex,
        t,
        field,
        seed,
        &|f: &GpuSlotFields| f.download().unwrap(),
        &|h: &SlotFields| GpuSlotFields::upload(0, h).unwrap(),
        &|f: &mut GpuSlotFields, h: &SlotFields| f.replace(h).unwrap(),
    )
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

/// Every round on the CPU gives what the coupling operators give from the old slots, and the
/// slots that nothing moved into keep their bits.
#[test]
fn moves_are_the_coupling_operators() {
    for (name, t, field) in cases() {
        let rounds = cpu_chain(Split::serial(), &t, &field, 11);
        let (mut total, mut merged) = (0, 0);
        for (r, round) in rounds.iter().enumerate() {
            let (want, moved, fallback) = &round.expected;
            println!(
                "{name}, round {r}: refined {} merged {}, moved {} patches, fallback cells {}",
                round.refined, round.merged, round.moved.patches, round.moved.fallback_cells
            );
            assert_eq!(round.moved.patches, *moved, "{name}, round {r}: moved patches");
            assert_eq!(round.moved.fallback_cells, *fallback, "{name}, round {r}: fallback cells");
            assert!(round.fields.f == want.f, "{name}, round {r}: F differs from the coupling operators");
            assert!(round.fields.m == want.m && round.fields.flags == want.flags, "{name}, round {r}: M or flags changed");
            total += moved;
            merged += round.merged;
        }
        assert!(total > 0, "{name}: nothing moved");
        assert!(merged > 0, "{name}: nothing merged");
    }
}

/// Density deviation and momentum of the 27 stored deviations of a cell.
fn moments(df: &[f64; 27]) -> (f64, [f64; 3]) {
    let mut drho = 0.0;
    let mut j = [0.0; 3];
    for (q, &v) in df.iter().enumerate() {
        drho += v;
        let c = [(q % 3) as f64 - 1.0, ((q / 3) % 3) as f64 - 1.0, (q / 9) as f64 - 1.0];
        for a in 0..3 {
            j[a] += c[a] * v;
        }
    }
    (drho, j)
}

/// A cubic field: the fluid cells of new children whose coarse stencil was complete hold the
/// field at their centres (the interpolant is exact for it), and the cells of a merged patch
/// hold the mean density and momentum of the eight fine cells they cover.
#[test]
fn a_smooth_field_survives_the_moves() {
    // closed: the cubic field is not periodic
    let name = "random 2 levels, 3x3x2 closed";
    let t = random_mesh([3, 3, 2], [false; 3], 3, 2, 0.15);
    let field = Smooth { solid: None };
    let mut ex = CpuTree::new(1, 1, Split::serial()).unwrap();
    let (tbox, mut d, host) = start(&mut ex, &t, &field);
    let mut fields = host;
    let mut rng = Rng(5);
    for (r, p) in [(0.2, 0.0), (0.0, 1.0)].into_iter().enumerate() {
        let before = host_level(&fields, &[]);
        let old = snapshot(&mut ex, &d).unwrap();
        let round = regrid_with_data(
            &mut ex,
            &tbox,
            &mut d,
            &mut fields,
            &|f: &SlotFields| f.clone(),
            &|f: &mut SlotFields, h: &SlotFields| *f = h.clone(),
            &mut rng,
            p,
            &field,
        );
        let after = host_level(&round.fields, &[]);
        let s = snapshot(&mut ex, &d).unwrap();
        let (mut new_fluid, mut exact, mut merged) = (0u64, 0u64, 0u64);
        for (node, slot, key) in patches_of(&s) {
            if s.nodes.state[node] != tree::REAL {
                continue;
            }
            match old.nodes.state.get(node).copied() {
                Some(st) if st == tree::REAL => continue,
                Some(st) if st == tree::INNER => {
                    let kids = old.nodes.child[node] as usize;
                    for c in 0..CELLS {
                        let (cx, cy, cz) = (c & 3, (c >> 2) & 3, c >> 4);
                        let oct = (cx >> 1) + 2 * (cy >> 1) + 4 * (cz >> 1);
                        let kslot = old.nodes.data[kids + oct] as usize;
                        let (mut rho, mut j) = (0.0, [0.0; 3]);
                        for k in 0..8 {
                            let fc = (2 * (cx & 1) + (k & 1))
                                + 4 * (2 * (cy & 1) + ((k >> 1) & 1))
                                + 16 * (2 * (cz & 1) + (k >> 2));
                            let (dr, jk) = moments(&before.cell_df(kslot, fc));
                            rho += 1.0 + dr;
                            for a in 0..3 {
                                j[a] += jk[a];
                            }
                        }
                        let (dr, jg) = moments(&after.cell_df(slot, c));
                        let err = ((1.0 + dr) - rho / 8.0)
                            .abs()
                            .max((0..3).map(|a| (jg[a] - j[a] / 8.0).abs()).fold(0.0, f64::max));
                        assert!(err < 1e-13, "{name}, round {r}: merged slot {slot} cell {c}: error {err}");
                        merged += 1;
                    }
                }
                _ => {
                    for c in 0..CELLS {
                        if round.fields.flags[slot * CELLS + c] != 0 {
                            continue;
                        }
                        new_fluid += 1;
                        let (dr, jg) = moments(&after.cell_df(slot, c));
                        let (drho, u, _, _) = field.at(centre(key, c).0);
                        let rho = 1.0 + drho;
                        let err = (dr - drho)
                            .abs()
                            .max((0..3).map(|a| (jg[a] - rho * u[a]).abs()).fold(0.0, f64::max));
                        if err < 1e-12 {
                            exact += 1;
                        }
                    }
                }
            }
        }
        println!(
            "{name}, round {r}: {new_fluid} fluid cells of new children, {exact} exact, {} fell back; {merged} merged cells",
            round.moved.fallback_cells
        );
        assert!(new_fluid + merged > 0, "{name}, round {r}: nothing moved");
        assert!(
            exact + round.moved.fallback_cells >= new_fluid,
            "{name}, round {r}: {exact} exact and {} fallback cells of {new_fluid}",
            round.moved.fallback_cells
        );
    }
}

/// The chains on the CPU with several splits and on the GPU give the same bits.
#[test]
fn cpu_splits_and_gpu_agree() {
    let gpu = gpu_present();
    for (name, t, field) in cases() {
        let base = cpu_chain(Split::serial(), &t, &field, 23);
        let bits = |rs: &[Round]| -> Vec<(Moved, SlotFields)> { rs.iter().map(|r| (r.moved, r.fields.clone())).collect() };
        for split in [Split { threads: 5, grain: 1 }, Split { threads: 64, grain: 1 }] {
            let other = cpu_chain(split, &t, &field, 23);
            assert!(bits(&other) == bits(&base), "{name}: {split:?}");
        }
        if gpu {
            let other = gpu_chain(&t, &field, 23);
            assert!(bits(&other) == bits(&base), "{name}: gpu");
        }
        let n: u64 = base.iter().map(|r| r.moved.patches).sum();
        println!("{name}: {n} patches moved over {} rounds", base.len());
    }
    // Built with CUDA, a machine without a device fails the test here.
    lbm_kernels::gpu_for_test();
}
