//! Helpers shared by the integration tests.
#![allow(dead_code)]

use lbm_mesh::{
    AdaptOptions, Adapted, CheckReport, Domain, PatchKey, Role, Topology, adapt, check_topology,
    check_transfer,
};

/// SplitMix64: small, deterministic, good enough for test inputs.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n.max(1)
    }

    pub fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
}

/// Runs the invariant checker and panics with its message on a violation.
pub fn checked(t: &Topology) -> CheckReport {
    match check_topology(t) {
        Ok(r) => r,
        Err(e) => panic!("topology check failed: {e}\n{}", describe(t)),
    }
}

/// Patch counts per level, one line each.
pub fn describe(t: &Topology) -> String {
    let mut s = String::new();
    for l in 0..t.num_levels() {
        let c = t.level_counts(l);
        s += &format!(
            "  level {l}: real {:>8}  ghost {:>8}  covered {:>8}\n",
            c.real, c.ghost, c.covered
        );
    }
    let c = t.counts();
    s += &format!(
        "  total  : real {:>8}  ghost {:>8}  covered {:>8}  cells {:>10}  overhead {:.3}\n",
        c.real,
        c.ghost,
        c.covered,
        c.cells(),
        c.overhead()
    );
    s
}

/// Applies explicit marks given as patch keys and checks the result and its transfer map.
pub fn adapt_keys(
    old: &Topology,
    opts: &AdaptOptions,
    refine: &[PatchKey],
    coarsen: &[PatchKey],
) -> Adapted {
    let mut r = vec![false; old.num_patches()];
    let mut c = vec![false; old.num_patches()];
    for k in refine {
        let p = old.find(*k).unwrap_or_else(|| panic!("no patch {k:?}"));
        assert_eq!(old.role_of(p), Role::Real, "{k:?} is not a real patch");
        r[p as usize] = true;
    }
    for k in coarsen {
        let p = old.find(*k).unwrap_or_else(|| panic!("no patch {k:?}"));
        assert_eq!(old.role_of(p), Role::Real, "{k:?} is not a real patch");
        c[p as usize] = true;
    }
    let out = adapt(old, opts, &r, &c).expect("adapt");
    checked(&out.topology);
    if let Err(e) = check_transfer(old, &out.topology, &out.transfer) {
        panic!("transfer check failed: {e}");
    }
    out
}

pub fn options(max_level: u8, buffer: u8) -> AdaptOptions {
    AdaptOptions {
        max_level,
        min_level: 1,
        buffer,
    }
}

pub fn cube(n: u32, periodic: bool) -> Domain {
    Domain::new([n, n, n], [periodic; 3]).expect("domain")
}

/// Index of the real patch with this key.
pub fn real(t: &Topology, level: u8, x: u32, y: u32, z: u32) -> u32 {
    let p = t.find(PatchKey::new(level, x, y, z)).expect("patch exists");
    assert_eq!(t.role_of(p), Role::Real);
    p
}
