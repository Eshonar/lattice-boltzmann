//! 128-bit sums of the stored values of patch lists (`docs/spec/amr_pool.md` section 7): the
//! CPU with several splits and the GPU against a plain Rust sum in `i128`.

use lbm_kernels::level::F_PER_PATCH;
use lbm_kernels::{Buffer, GpuLevel, Storage};
use lbm_pool::{GpuSlots, Split, cpu_patch_sum};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

const PATCHES: usize = 37;

/// Patch 0 all i64::MAX, patch 1 all i64::MIN, patch 2 alternating extremes, patch 3 small
/// values, the rest the full i64 range.
fn field() -> Vec<i64> {
    let mut rng = Rng(5);
    let mut f = vec![0i64; PATCHES * F_PER_PATCH];
    for (p, patch) in f.chunks_mut(F_PER_PATCH).enumerate() {
        for (k, v) in patch.iter_mut().enumerate() {
            *v = match p {
                0 => i64::MAX,
                1 => i64::MIN,
                2 => {
                    if k % 2 == 0 {
                        i64::MAX
                    } else {
                        i64::MIN
                    }
                }
                3 => (rng.next() % 2001) as i64 - 1000,
                _ => rng.next() as i64,
            };
        }
    }
    f
}

fn reference(f: &[i64], slots: &[u64]) -> i128 {
    slots
        .iter()
        .map(|&s| {
            let p = &f[s as usize * F_PER_PATCH..(s as usize + 1) * F_PER_PATCH];
            p.iter().map(|&v| v as i128).sum::<i128>()
        })
        .sum()
}

fn lists() -> Vec<(&'static str, Vec<u64>)> {
    let all: Vec<u64> = (0..PATCHES as u64).collect();
    let mut rng = Rng(9);
    vec![
        ("empty", vec![]),
        ("patch of i64::MAX", vec![0]),
        ("patch of i64::MIN", vec![1]),
        ("all", all.clone()),
        ("all reversed", all.iter().rev().copied().collect()),
        ("i64::MAX 3000 times", vec![0; 3000]),
        ("i64::MIN 3000 times", vec![1; 3000]),
        (
            "random with repeats",
            (0..2500).map(|_| rng.next() % PATCHES as u64).collect(),
        ),
    ]
}

fn splits() -> [Split; 3] {
    [
        Split::serial(),
        Split {
            threads: 5,
            grain: 1,
        },
        Split {
            threads: 64,
            grain: 2,
        },
    ]
}

#[test]
fn cpu_sums_are_exact() {
    let f = field();
    for (name, slots) in lists() {
        let want = reference(&f, &slots);
        for split in splits() {
            assert_eq!(
                cpu_patch_sum(&f, &slots, split).unwrap(),
                want,
                "{name}, {split:?}"
            );
        }
    }
    // One patch of i64::MAX is past 2^64: the case the 128-bit counter exists for.
    assert!(reference(&f, &[0]) > u64::MAX as i128);
    assert!(cpu_patch_sum(&f, &[PATCHES as u64], Split::serial()).is_err());
    assert!(cpu_patch_sum(&f[1..], &[0], Split::serial()).is_err());
}

#[test]
fn gpu_sums_equal_the_cpu() {
    assert!(
        lbm_kernels::gpu_count().unwrap_or(0) >= 1,
        "no CUDA device found"
    );
    let f = field();
    let mut level = GpuLevel::new(0, PATCHES, 0, Storage::Fx64 { frac: 60 }).unwrap();
    level.upload(Buffer::FSrc, 0, &f).unwrap();
    let mut pool = GpuSlots::new(0, 1).unwrap();
    for (name, slots) in lists() {
        let want = reference(&f, &slots);
        assert_eq!(
            pool.patch_sum(&mut level, &slots).unwrap(),
            want,
            "gpu: {name}"
        );
        assert_eq!(
            cpu_patch_sum(&f, &slots, Split::new(4)).unwrap(),
            want,
            "cpu: {name}"
        );
    }
    assert!(pool.patch_sum(&mut level, &[PATCHES as u64]).is_err());
    let mut fp = GpuLevel::new(0, 1, 0, Storage::Fp64).unwrap();
    assert!(
        pool.patch_sum(&mut fp, &[0]).is_err(),
        "an fp64 level has no integer sum"
    );
}
