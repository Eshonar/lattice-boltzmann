//! Serialisation: the bytes restore the same topology with the same patch indices, a run can
//! continue from them, and damaged or foreign bytes are refused.

mod common;

use common::{Rng, checked, options};
use lbm_mesh::{
    Domain, FORMAT_VERSION, MeshError, Partition, PatchKey, Role, Topology, adapt, check_transfer,
};

/// A few levels of random refinement.
fn random_mesh(n0: [u32; 3], periodic: [bool; 3], max_level: u8, seed: u64) -> Topology {
    let mut rng = Rng(seed);
    let mut t = Topology::uniform(Domain::new(n0, periodic).unwrap()).unwrap();
    for _ in 0..max_level as usize + 1 {
        let c = [
            rng.unit() * n0[0] as f64,
            rng.unit() * n0[1] as f64,
            rng.unit() * n0[2] as f64,
        ];
        let mut refine = vec![false; t.num_patches()];
        for l in 0..t.num_levels() {
            for p in t.real_range(l) {
                let x = t.key(p).unit_centre();
                let d = (0..3).map(|a| (x[a] - c[a]).powi(2)).sum::<f64>().sqrt();
                refine[p as usize] = d < 1.2 || rng.chance(0.03);
            }
        }
        let none = vec![false; t.num_patches()];
        t = adapt(&t, &options(max_level, 1), &refine, &none)
            .unwrap()
            .topology;
    }
    checked(&t);
    t
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Rewrites the checksum so that only the content decides.
fn reseal(bytes: &mut [u8]) {
    let n = bytes.len() - 8;
    let sum = fnv1a(&bytes[..n]);
    bytes[n..].copy_from_slice(&sum.to_le_bytes());
}

#[test]
fn round_trip_restores_identical_tables() {
    println!(" box          periodic               levels  patches     bytes  bytes/patch");
    let cases: [([u32; 3], [bool; 3], u8, u64); 6] = [
        ([4, 4, 4], [false; 3], 0, 1),
        ([1, 1, 1], [true; 3], 4, 2),
        ([4, 4, 4], [true; 3], 3, 3),
        ([5, 3, 2], [true, false, true], 3, 4),
        ([8, 8, 1], [false, false, true], 2, 5),
        ([6, 6, 6], [false; 3], 3, 6),
    ];
    for (n0, periodic, max_level, seed) in cases {
        let t = random_mesh(n0, periodic, max_level, seed);
        let bytes = t.to_bytes();
        let back = Topology::from_bytes(&bytes).unwrap_or_else(|e| panic!("from_bytes: {e}"));
        // Equality covers the index ranges, the Morton codes, the neighbour table and the
        // cross-level tables: field buffers indexed by the saved topology stay valid.
        assert_eq!(back, t);
        assert_eq!(back.to_bytes(), bytes);
        assert_eq!(
            bytes.len(),
            32 + 16 * t.num_levels() + 8 * t.num_patches() + 8
        );
        println!(
            "{:<12} {:<22} {:>6} {:>8} {:>9} {:>12.3}",
            format!("{n0:?}"),
            format!("{periodic:?}"),
            t.num_levels(),
            t.num_patches(),
            bytes.len(),
            bytes.len() as f64 / t.num_patches() as f64
        );
        for p in (0..t.num_patches() as u32).step_by(97) {
            assert_eq!(back.key(p), t.key(p));
            assert_eq!(back.role_of(p), t.role_of(p));
            assert_eq!(back.nbr_of(p), t.nbr_of(p));
        }
    }
}

#[test]
fn a_run_continues_from_the_restored_topology() {
    let t = random_mesh([4, 4, 4], [true, false, true], 3, 21);
    let restored = Topology::from_bytes(&t.to_bytes()).unwrap();
    // The same marks on both give the same new topology and the same transfer map.
    let mut rng = Rng(8);
    let refine: Vec<bool> = (0..t.num_patches() as u32)
        .map(|p| t.role_of(p) == Role::Real && rng.chance(0.1))
        .collect();
    let coarsen: Vec<bool> = refine.iter().map(|r| !r).collect();
    let a = adapt(&t, &options(3, 1), &refine, &coarsen).unwrap();
    let b = adapt(&restored, &options(3, 1), &refine, &coarsen).unwrap();
    assert_eq!(a.topology, b.topology);
    assert_eq!(a.transfer, b.transfer);
    check_transfer(&restored, &b.topology, &b.transfer).unwrap();
    // A partition rebuilt from its split points on the restored topology is the same.
    let part = Partition::by_shares(&t, &[0.6, 0.4], None).unwrap();
    let splits: Vec<Vec<u32>> = (0..t.num_levels())
        .map(|l| part.splits(l).to_vec())
        .collect();
    let again = Partition::from_splits(&restored, 2, &splits).unwrap();
    assert_eq!(again, part);
    println!(
        "continued from {} bytes: {} patches, {} refined and {} groups merged after the restart, split points {:?}",
        t.to_bytes().len(),
        b.topology.num_patches(),
        b.refined,
        b.coarsened_groups,
        splits.iter().map(|s| s[1]).collect::<Vec<_>>()
    );
}

#[test]
fn damaged_and_foreign_bytes_are_refused() {
    let t = random_mesh([3, 3, 3], [false; 3], 2, 31);
    let bytes = t.to_bytes();

    // Every truncation fails with a format error.
    let mut cuts = 0;
    for len in (0..bytes.len()).step_by(7).chain([bytes.len() - 1]) {
        let e = Topology::from_bytes(&bytes[..len]).unwrap_err();
        assert!(matches!(e, MeshError::Format(_)), "length {len}: {e}");
        cuts += 1;
    }
    // Trailing bytes too.
    let mut longer = bytes.clone();
    longer.extend_from_slice(&[0; 8]);
    assert!(matches!(
        Topology::from_bytes(&longer),
        Err(MeshError::Format(_))
    ));

    // Every single flipped bit is caught (checked on a sample of positions).
    let mut rng = Rng(3);
    let mut flips = 0;
    for _ in 0..400 {
        let mut b = bytes.clone();
        let at = rng.below(b.len() as u64) as usize;
        b[at] ^= 1 << rng.below(8);
        assert!(
            Topology::from_bytes(&b).is_err(),
            "flipped bit in byte {at} went unnoticed"
        );
        flips += 1;
    }

    // Another format version is reported as such.
    let mut b = bytes.clone();
    b[8..12].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
    reseal(&mut b);
    match Topology::from_bytes(&b) {
        Err(MeshError::Version { found, supported }) => {
            assert_eq!((found, supported), (FORMAT_VERSION + 1, FORMAT_VERSION));
        }
        other => panic!("expected a version error, got {other:?}"),
    }
    let mut b = bytes.clone();
    b[0] = b'X';
    reseal(&mut b);
    assert!(matches!(
        Topology::from_bytes(&b),
        Err(MeshError::Format(_))
    ));

    // A valid checksum does not help when the content is not a mesh this build would generate:
    // a ghost patch replaced by another key, a leaf moved, a role count changed.
    let header = 32 + 16 * t.num_levels();
    let ghost = t.ghost_range(1).start as usize;
    let mut b = bytes.clone();
    let other = PatchKey::new(1, 0, 0, 0).morton() ^ 1;
    b[header + 8 * ghost..header + 8 * ghost + 8].copy_from_slice(&other.to_le_bytes());
    reseal(&mut b);
    let e = Topology::from_bytes(&b).unwrap_err();
    assert!(matches!(e, MeshError::Format(_)), "{e}");

    let mut b = bytes.clone();
    let leaf = t.real_range(t.num_levels() - 1).start as usize;
    b[header + 8 * leaf] ^= 0x40;
    reseal(&mut b);
    let e = Topology::from_bytes(&b).unwrap_err();
    assert!(matches!(e, MeshError::Format(_)), "{e}");

    let mut b = bytes.clone();
    // Level 1: one real patch fewer, one ghost patch more.
    let at = 32 + 16;
    let real = u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    let ghosts = u32::from_le_bytes([b[at + 4], b[at + 5], b[at + 6], b[at + 7]]);
    b[at..at + 4].copy_from_slice(&(real - 1).to_le_bytes());
    b[at + 4..at + 8].copy_from_slice(&(ghosts + 1).to_le_bytes());
    reseal(&mut b);
    let e = Topology::from_bytes(&b).unwrap_err();
    assert!(matches!(e, MeshError::Format(_)), "{e}");

    println!(
        "{} bytes: {cuts} truncations, {flips} bit flips, a foreign version, a bad magic and 3 resealed content changes were all refused",
        bytes.len()
    );
}
