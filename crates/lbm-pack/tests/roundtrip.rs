//! Every method must return every data set bit for bit.

#[path = "../devsrc/data.rs"]
mod data;

use data::State;
use lbm_pack::{Group, Method, Options, PackError, pack, unpack, unpack_lenient};

/// Packs and unpacks `state` with every candidate and returns `(name, ratio)`.
fn round_trip_all(state: &State, block: usize, only_fast: bool) -> Vec<(&'static str, f64)> {
    let kind = data::pack_kind(state.kind);
    let mut out = Vec::new();
    for (name, method) in data::methods() {
        // zlib level 6 on hundreds of megabytes is slow; the level changes nothing in the
        // code path, so large files take the level-1 variants only.
        if only_fast && name.contains("zlib-6") {
            continue;
        }
        let packed = pack(
            &state.f,
            kind,
            Some(&state.nbr),
            &Options::new(method, block),
        )
        .expect("pack");
        let (back_kind, back) = unpack(&packed).expect("unpack");
        assert_eq!(back_kind, kind);
        assert!(
            back == state.f,
            "{}: `{name}` did not return the input",
            state.name
        );
        out.push((name, state.f_bytes() as f64 / packed.len() as f64));
    }
    out
}

fn report(state: &State, ratios: &[(&'static str, f64)]) {
    let pick = |n: &str| {
        ratios
            .iter()
            .find(|(name, _)| *name == n)
            .map_or(0.0, |r| r.1)
    };
    println!(
        "{:44} {:5} {:7.1} MB  bytes+zlib-1 {:5.2}  Lorenzo in patch {:5.2}  order 4 + directions {:5.2}  ({} methods bit-exact)",
        state.name,
        state.kind.name(),
        state.f_bytes() as f64 / 1e6,
        pick("bytes grouped, zlib-1"),
        pick("Lorenzo in patch, lengths"),
        pick("order 4 + directions, lengths"),
        ratios.len()
    );
}

#[test]
fn checkpoints_round_trip() {
    let paths = data::checkpoint_paths();
    if paths.is_empty() {
        println!("no checkpoints under runs/: nothing to check");
        return;
    }
    for path in paths {
        let state = data::load_checkpoint(&path).expect("checkpoint");
        let large = state.f_bytes() > 100 << 20;
        report(&state, &round_trip_all(&state, 512, large));
        // The same state in fixed point, converted and with the low bits filled.
        if !large {
            let fixed = state.to_fixed();
            report(&fixed, &round_trip_all(&fixed, 512, true));
        }
        let dithered = state.to_fixed_dithered();
        report(&dithered, &round_trip_all(&dithered, 512, true));
    }
}

#[test]
fn generated_states_round_trip() {
    for state in data::synthetic(32, 12) {
        // A block size that does not divide the number of patches, and one patch per block.
        report(&state, &round_trip_all(&state, 96, false));
        let kind = data::pack_kind(state.kind);
        let packed = pack(
            &state.f,
            kind,
            Some(&state.nbr),
            &Options::new(Method::predictive(4), 1),
        )
        .unwrap();
        assert!(unpack(&packed).unwrap().1 == state.f);
    }
}

#[test]
fn fixed_point_far_field_packs_several_times_smaller() {
    // Weak sound in a medium at rest, the case the fixed-point format is meant for.
    let n = [32usize; 3];
    let init = data::sound(n, 1e-6, [0.0; 3]);
    let state = data::run_fx62("sound 1e-6", n, 0.002, 40, &init);
    let packed = pack(
        &state.f,
        lbm_pack::Kind::Fixed,
        Some(&state.nbr),
        &Options::new(Method::predictive(4), 512),
    )
    .unwrap();
    let ratio = state.f_bytes() as f64 / packed.len() as f64;
    println!("fixed point, sound 1e-6 at rest, 32^3: ratio {ratio:.2} (limit: above 3)");
    assert!(ratio > 3.0);
}

#[test]
fn result_does_not_depend_on_the_number_of_threads() {
    let state = &data::synthetic(32, 4)[6];
    let kind = data::pack_kind(state.kind);
    let options = Options::new(Method::predictive(4), 64);
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let a = one.install(|| pack(&state.f, kind, Some(&state.nbr), &options).unwrap());
    let b = pack(&state.f, kind, Some(&state.nbr), &options).unwrap();
    assert!(a == b);
}

#[test]
fn a_damaged_block_does_not_take_the_others_with_it() {
    let state = &data::synthetic(32, 4)[7];
    let kind = data::pack_kind(state.kind);
    let per_block = 64;
    for method in [Method::predictive(4), Method::deflate(1, Group::Bytes)] {
        let mut packed = pack(
            &state.f,
            kind,
            Some(&state.nbr),
            &Options::new(method, per_block),
        )
        .unwrap();
        let info = lbm_pack::info(&packed).unwrap();
        assert_eq!(info.blocks.len(), 8);
        // Flip one bit in the middle of block 3.
        let block = info.blocks[3];
        packed[block.at + block.len / 2] ^= 0x10;
        assert_eq!(
            unpack(&packed).unwrap_err(),
            PackError::Checksum { block: 3 }
        );
        let mut back = vec![u64::MAX; state.f.len()];
        let (_, errors) = unpack_lenient(&packed, &mut back).unwrap();
        assert_eq!(errors, vec![PackError::Checksum { block: 3 }]);
        let slots = per_block * lbm_pack::PATCH_VALUES;
        for b in 0..8 {
            let range = b * slots..(b + 1) * slots;
            if b == 3 {
                assert!(
                    back[range].iter().all(|v| *v == u64::MAX),
                    "the damaged block is left alone"
                );
            } else {
                assert!(back[range.clone()] == state.f[range], "block {b} is intact");
            }
        }
    }
}

#[test]
fn damaged_input_is_an_error_not_a_panic() {
    let state = &data::synthetic(32, 2)[0];
    let kind = data::pack_kind(state.kind);
    let packed = pack(
        &state.f[..8 * lbm_pack::PATCH_VALUES],
        kind,
        None,
        &Options::new(Method::predictive(2), 4),
    )
    .unwrap();
    // Shorter than the 16-byte header, then a whole header and a cut frame.
    assert_eq!(unpack(&packed[..10]).unwrap_err(), PackError::NotPacked);
    assert_eq!(
        unpack(&packed[..20]).unwrap_err(),
        PackError::Truncated { blocks: 0 }
    );
    assert!(matches!(
        unpack(&packed[..packed.len() - 1]),
        Err(PackError::Truncated { .. })
    ));
    let mut bad = packed.clone();
    bad[0] = b'X';
    assert_eq!(unpack(&bad).unwrap_err(), PackError::NotPacked);
    // Every single-byte change of a block with a corrected checksum must decode to
    // something or fail cleanly.
    let info = lbm_pack::info(&packed).unwrap();
    let (at, len) = (info.blocks[0].at, info.blocks[0].len);
    let mut refused = 0;
    for k in (0..len).step_by(len / 97 + 1) {
        let mut bad = packed.clone();
        bad[at + k] ^= 0xff;
        // The payload checksum is the second field of the 16-byte frame before the payload.
        let crc = crc32(&bad[at..at + len]);
        bad[at - 12..at - 8].copy_from_slice(&crc.to_le_bytes());
        if unpack(&bad).is_err() {
            refused += 1;
        }
    }
    println!(
        "{refused} of 98 corrupted blocks with a valid checksum were refused by the decoder; none panicked"
    );
    let mut small = vec![0u64; 7];
    assert!(matches!(
        lbm_pack::unpack_into(&packed, &mut small),
        Err(PackError::Length { .. })
    ));
    assert_eq!(
        pack(
            &state.f[..100],
            kind,
            None,
            &Options::new(Method::predictive(2), 4)
        )
        .unwrap_err(),
        PackError::NotPatches(100)
    );
    assert!(matches!(
        pack(
            &state.f,
            kind,
            Some(&state.nbr[..27]),
            &Options::new(Method::predictive(2), 4)
        ),
        Err(PackError::NeighbourTable { .. })
    ));
    assert!(matches!(
        pack(
            &state.f,
            kind,
            None,
            &Options::new(Method::deflate(0, Group::None), 4)
        ),
        Err(PackError::BadOption(_))
    ));
    assert!(matches!(
        pack(
            &state.f,
            kind,
            None,
            &Options::new(Method::predictive(5), 4)
        ),
        Err(PackError::BadOption(_))
    ));
}

/// CRC-32 (IEEE), bit by bit: independent of the crate under test.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

#[test]
fn empty_and_all_zero_buffers() {
    for method in [Method::predictive(4), Method::deflate(3, Group::Bits)] {
        let packed = pack(&[], lbm_pack::Kind::Fixed, None, &Options::new(method, 8)).unwrap();
        assert_eq!(
            unpack(&packed).unwrap(),
            (lbm_pack::Kind::Fixed, Vec::new())
        );
        let zeros = vec![0u64; 3 * lbm_pack::PATCH_VALUES];
        let packed = pack(&zeros, lbm_pack::Kind::Fp64, None, &Options::new(method, 2)).unwrap();
        println!("3 empty patches (41472 bytes) -> {} bytes", packed.len());
        assert!(packed.len() < 200);
        assert_eq!(unpack(&packed).unwrap().1, zeros);
    }
}
