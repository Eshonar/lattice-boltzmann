//! The slot origins of the pool (`docs/spec/force.md` 2.4, 5.2): after a derive the origin
//! table holds, for the slot of every patch, the patch coordinates of the patch at its level
//! (its Morton code decoded), on the CPU and the GPU alike; after regrids the new slots hold
//! theirs and the kept ones are unchanged.

use lbm_mesh::{AdaptOptions, Domain, Topology, adapt};
use lbm_pool::tree::{
    self, DecideOptions, Derived, Forest, Pool, Snapshot, TreeBox, TreeExec, decide, derive, finish, load,
    morton_decode, origins_of, restructure, snapshot,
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

fn gpu_ok() -> bool {
    if lbm_kernels::gpu_count().map(|n| n < 1).unwrap_or(true) {
        println!("no CUDA device: GPU part skipped");
        return false;
    }
    true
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

/// Every patch of the snapshot against the origin of its slot. Returns the patches checked.
fn check(s: &Snapshot, what: &str) -> usize {
    let origin = origins_of(&s.origin);
    for k in 0..s.patches.len() {
        let node = s.patches[k] as usize;
        let slot = s.patch_slots[k] as usize;
        let want = morton_decode(s.nodes.key[node]).map(|v| v as i32);
        let got = [origin[3 * slot], origin[3 * slot + 1], origin[3 * slot + 2]];
        assert_eq!(
            got, want,
            "{what}: patch {k} (level {}, key {}) in slot {slot}",
            s.nodes.level[node], s.nodes.key[node]
        );
    }
    s.patches.len()
}

/// Random refinement and merge requests on the real leaves.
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

const OPTS: DecideOptions = DecideOptions {
    max_level: 3,
    min_level: 1,
    buffer: 1,
    locked: false,
};

/// A derive, then regrids with random requests: the origins after each, and the same
/// snapshot (origins included) on every device.
fn chain<E: TreeExec>(ex: &mut E, forest: &Forest, seed: u64, rounds: usize, what: &str) -> Vec<Snapshot> {
    load(ex, forest).unwrap();
    let mut d: Derived = derive(ex, &forest.tbox).unwrap();
    let mut out = vec![snapshot(ex, &d).unwrap()];
    let n = check(&out[0], &format!("{what}, derive"));
    println!("{what}: {n} patches after the derive");
    let mut rng = Rng(seed);
    for r in 0..rounds {
        request(ex, &mut rng, 0.15, 0.3);
        decide(ex, &d, &OPTS).unwrap();
        restructure(ex).unwrap();
        d = derive(ex, &forest.tbox).unwrap();
        // before the finish: the new slots hold their origins and the old ones still theirs
        let s = snapshot(ex, &d).unwrap();
        let n = check(&s, &format!("{what}, regrid {} before the finish", r + 1));
        finish(ex).unwrap();
        let s = snapshot(ex, &d).unwrap();
        check(&s, &format!("{what}, regrid {}", r + 1));
        println!("{what}: regrid {}: {n} patches", r + 1);
        out.push(s);
    }
    out
}

#[test]
fn origins_follow_the_slots() {
    let gpu = gpu_ok();
    for (k, (n0, periodic)) in [([4u32, 3, 2], [true, false, true]), ([3, 3, 3], [true; 3])]
        .into_iter()
        .enumerate()
    {
        let topo = random_mesh(n0, periodic, 11 + k as u64, 2, 0.2);
        let forest = forest_of(&topo);
        let mut cpu = CpuTree::new(1, 1, Split::new(3)).unwrap();
        let a = chain(&mut cpu, &forest, 5 + k as u64, 4, &format!("mesh {k} CPU"));
        if gpu {
            let mut dev = GpuTree::new(0, 1, 1).unwrap();
            let b = chain(&mut dev, &forest, 5 + k as u64, 4, &format!("mesh {k} GPU"));
            assert_eq!(a.len(), b.len());
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert_eq!(
                    x.origin, y.origin,
                    "mesh {k}, snapshot {i}: origins of the CPU and the GPU"
                );
                assert_eq!(x.patch_slots, y.patch_slots, "mesh {k}, snapshot {i}: slots");
            }
            println!("mesh {k}: GPU same origins");
        }
    }
}
