//! The slot allocator against a sequential model of `docs/spec/amr_pool.md` section 5, on the
//! CPU with several splits and on the GPU, compared bit for bit after every operation.

use lbm_pool::{Alloc, CpuSlots, GpuSlots, Round, SlotPool, Split, gpu_scan64_selftest};

// ------------------------------------------------------------------------ sequential model

/// The allocator written as plainly as possible: one loop per step, no ranges, no scans.
#[derive(Clone, Debug)]
struct Model {
    live: Vec<u8>,
    hwm: u64,
    round: Option<Round>,
}

impl Model {
    fn new(capacity: u64) -> Self {
        Model {
            live: vec![0; capacity as usize],
            hwm: 0,
            round: None,
        }
    }

    fn capacity(&self) -> u64 {
        self.live.len() as u64
    }

    fn free_list(&self) -> Vec<u64> {
        (0..self.hwm)
            .filter(|&i| self.live[i as usize] == 0)
            .collect()
    }

    fn scan(&mut self, counts: &[u64]) -> Option<Vec<u64>> {
        self.round = None;
        exclusive_scan(counts)
    }

    fn allocate(&mut self, counts: &[u64]) -> Option<Alloc> {
        self.round = None;
        let offsets = exclusive_scan(counts)?;
        let total = *offsets.last().unwrap();
        let free = self.free_list();
        let n_free = free.len() as u64;
        let available = n_free + self.capacity() - self.hwm;
        if total > available {
            return Some(Alloc::Short {
                needed: total,
                available,
            });
        }
        let mut slots = Vec::new();
        for j in 0..total {
            let s = if j < n_free {
                free[j as usize]
            } else {
                self.hwm + (j - n_free)
            };
            assert_eq!(self.live[s as usize], 0, "model: slot {s} given twice");
            self.live[s as usize] = 1;
            slots.push(s);
        }
        if total > n_free {
            self.hwm += total - n_free;
        }
        self.round = Some(Round { offsets, slots });
        Some(Alloc::Done { total })
    }

    fn release(&mut self, slots: &[u64]) -> bool {
        if slots
            .iter()
            .any(|&s| s >= self.hwm || self.live[s as usize] == 0)
        {
            return false;
        }
        for &s in slots {
            self.live[s as usize] = 0;
        }
        true
    }

    fn grow(&mut self, capacity: u64) {
        if capacity > self.capacity() {
            self.live.resize(capacity as usize, 0);
        }
    }

    fn live_slots(&self) -> Vec<u64> {
        (0..self.hwm)
            .filter(|&i| self.live[i as usize] == 1)
            .collect()
    }
}

fn exclusive_scan(counts: &[u64]) -> Option<Vec<u64>> {
    let mut out = Vec::with_capacity(counts.len() + 1);
    let mut t = 0u64;
    for &c in counts {
        out.push(t);
        t = t.checked_add(c)?;
    }
    out.push(t);
    Some(out)
}

// ------------------------------------------------------------------------------- helpers

/// splitmix64: a fixed sequence for every seed, no crate needed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn assert_same_state(pool: &mut dyn SlotPool, model: &Model, name: &str, at: &str) {
    assert_eq!(
        pool.capacity(),
        model.capacity(),
        "{name}: capacity after {at}"
    );
    assert_eq!(pool.hwm(), model.hwm, "{name}: mark after {at}");
    assert_eq!(
        pool.live().unwrap(),
        model.live,
        "{name}: live flags after {at}"
    );
    assert_eq!(
        pool.free_list().unwrap(),
        model.free_list(),
        "{name}: free list after {at}"
    );
}

fn gpu_present() -> bool {
    lbm_kernels::gpu_count().unwrap_or(0) >= 1
}

/// The splits the CPU is run with: one range, a few, and more ranges than items.
fn cpu_splits() -> Vec<(String, Split)> {
    vec![
        ("cpu 1 thread".to_string(), Split::serial()),
        (
            "cpu 5 threads".to_string(),
            Split {
                threads: 5,
                grain: 1,
            },
        ),
        (
            "cpu 64 threads".to_string(),
            Split {
                threads: 64,
                grain: 3,
            },
        ),
    ]
}

/// Random rounds, releases, growth and scans on every pool and on the model; every result
/// and the whole state are compared after every operation.
fn drive(pools: &mut [(String, Box<dyn SlotPool>)], seed: u64, ops: usize, capacity: u64) {
    let mut rng = Rng(seed);
    let mut model = Model::new(capacity);
    let mut shorts = 0;
    let mut reuses = 0;
    for op in 0..ops {
        let at = format!("op {op} (seed {seed})");
        let kind = rng.below(100);
        if kind < 55 {
            let n = rng.below(24) as usize;
            let counts: Vec<u64> = (0..n)
                .map(|_| match rng.below(10) {
                    0..=2 => 0,
                    3..=8 => 1 + rng.below(4),
                    _ => 9 + rng.below(30),
                })
                .collect();
            let n_free = model.free_list().len();
            let mut want = model.allocate(&counts).unwrap();
            if let Alloc::Short { needed, available } = want {
                shorts += 1;
                for (name, pool) in pools.iter_mut() {
                    let got = pool.allocate(&counts).unwrap();
                    assert_eq!(got, want, "{name}: short round at {at}");
                    assert_same_state(pool.as_mut(), &model, name, &at);
                }
                let capacity = model.capacity() + (needed - available) + rng.below(8);
                model.grow(capacity);
                for (_, pool) in pools.iter_mut() {
                    pool.grow(capacity).unwrap();
                }
                want = model.allocate(&counts).unwrap();
            }
            let Alloc::Done { total } = want else {
                panic!("model: still short after growing at {at}");
            };
            if total > 0 && n_free > 0 {
                reuses += 1;
            }
            let round = model.round.clone().unwrap();
            for (name, pool) in pools.iter_mut() {
                assert_eq!(
                    pool.allocate(&counts).unwrap(),
                    want,
                    "{name}: round at {at}"
                );
                assert_eq!(
                    pool.round().unwrap(),
                    round,
                    "{name}: offsets and slots at {at}"
                );
                assert_same_state(pool.as_mut(), &model, name, &at);
            }
        } else if kind < 90 {
            // A random subset of the live slots, in random order.
            let mut slots: Vec<u64> = model
                .live_slots()
                .into_iter()
                .filter(|_| rng.below(3) == 0)
                .collect();
            for i in (1..slots.len()).rev() {
                slots.swap(i, rng.below(i as u64 + 1) as usize);
            }
            assert!(model.release(&slots));
            for (name, pool) in pools.iter_mut() {
                pool.release(&slots).unwrap();
                assert_same_state(pool.as_mut(), &model, name, &at);
            }
        } else if kind < 95 {
            let capacity = model.capacity() + rng.below(50);
            model.grow(capacity);
            for (name, pool) in pools.iter_mut() {
                pool.grow(capacity).unwrap();
                assert_same_state(pool.as_mut(), &model, name, &at);
            }
        } else {
            let n = rng.below(40) as usize;
            let counts: Vec<u64> = (0..n).map(|_| rng.below(1 << 40)).collect();
            let want = model.scan(&counts).unwrap();
            for (name, pool) in pools.iter_mut() {
                assert_eq!(pool.scan(&counts).unwrap(), want, "{name}: scan at {at}");
                assert!(
                    pool.round().is_err(),
                    "{name}: a scan ends the round ({at})"
                );
            }
        }
    }
    assert!(shorts > 0, "seed {seed}: no round ran short");
    assert!(reuses > 0, "seed {seed}: no round reused released slots");
}

// --------------------------------------------------------------------------------- tests

#[test]
fn cpu_splits_match_the_model() {
    for seed in 1..=6u64 {
        let mut pools: Vec<(String, Box<dyn SlotPool>)> = cpu_splits()
            .into_iter()
            .map(|(name, split)| {
                let pool: Box<dyn SlotPool> = Box::new(CpuSlots::new(16, split).unwrap());
                (name, pool)
            })
            .collect();
        drive(&mut pools, seed, 400, 16);
    }
}

#[test]
fn gpu_matches_the_model_and_the_cpu() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    for seed in 11..=14u64 {
        let pools_cpu = Split {
            threads: 7,
            grain: 2,
        };
        let mut pools: Vec<(String, Box<dyn SlotPool>)> = vec![
            ("gpu".to_string(), Box::new(GpuSlots::new(0, 16).unwrap())),
            (
                "cpu 7 threads".to_string(),
                Box::new(CpuSlots::new(16, pools_cpu).unwrap()),
            ),
        ];
        drive(&mut pools, seed, 400, 16);
    }
}

/// A larger pool, so that the GPU passes run with many blocks and the CPU ranges are long.
#[test]
fn large_rounds_match() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let mut rng = Rng(77);
    let capacity = 3_000_000u64;
    let mut model = Model::new(capacity);
    let mut gpu = GpuSlots::new(0, capacity).unwrap();
    let mut cpu = CpuSlots::new(capacity, Split::new(8)).unwrap();
    for round in 0..6 {
        let at = format!("large round {round}");
        let counts: Vec<u64> = (0..100_000).map(|_| rng.below(8)).collect();
        let want = model.allocate(&counts).unwrap();
        assert!(matches!(want, Alloc::Done { .. }), "{at}: {want:?}");
        let r = model.round.clone().unwrap();
        assert_eq!(gpu.allocate(&counts).unwrap(), want, "gpu {at}");
        assert_eq!(cpu.allocate(&counts).unwrap(), want, "cpu {at}");
        assert_eq!(gpu.round().unwrap(), r, "gpu {at}");
        assert_eq!(cpu.round().unwrap(), r, "cpu {at}");
        let slots: Vec<u64> = model
            .live_slots()
            .into_iter()
            .filter(|_| rng.below(2) == 0)
            .collect();
        assert!(model.release(&slots));
        gpu.release(&slots).unwrap();
        cpu.release(&slots).unwrap();
        assert_same_state(&mut gpu, &model, "gpu", &at);
        assert_same_state(&mut cpu, &model, "cpu", &at);
    }
}

/// Rejected releases and counts change nothing; restore carries a state between devices.
#[test]
fn rejections_and_restore() {
    let mut pools: Vec<(String, Box<dyn SlotPool>)> = vec![(
        "cpu 5 threads".to_string(),
        Box::new(
            CpuSlots::new(
                32,
                Split {
                    threads: 5,
                    grain: 1,
                },
            )
            .unwrap(),
        ),
    )];
    if gpu_present() {
        pools.push(("gpu".to_string(), Box::new(GpuSlots::new(0, 32).unwrap())));
    }
    let mut model = Model::new(32);
    model.allocate(&[3, 0, 5, 2]).unwrap();
    model.release(&[1, 4]);
    for (name, pool) in pools.iter_mut() {
        pool.allocate(&[3, 0, 5, 2]).unwrap();
        pool.release(&[1, 4]).unwrap();
        assert_same_state(pool.as_mut(), &model, name, "setup");
        // A free slot, a slot at the mark, a slot past the capacity: nothing changes.
        for bad in [vec![0, 1], vec![2, 10], vec![5, 1000]] {
            assert!(pool.release(&bad).is_err(), "{name}: released {bad:?}");
            assert_same_state(pool.as_mut(), &model, name, "a rejected release");
        }
        // Counts beyond 64 bits.
        assert!(
            pool.allocate(&[u64::MAX, 1]).is_err(),
            "{name}: allocate overflow"
        );
        assert!(pool.scan(&[1, u64::MAX]).is_err(), "{name}: scan overflow");
        assert!(
            pool.round().is_err(),
            "{name}: round after a failed allocate"
        );
        assert_same_state(pool.as_mut(), &model, name, "rejected counts");
        // An empty round.
        assert_eq!(pool.allocate(&[]).unwrap(), Alloc::Done { total: 0 });
        assert_eq!(
            pool.round().unwrap(),
            Round {
                offsets: vec![0],
                slots: vec![]
            }
        );
        // Restore: bad flags and a mark past the capacity are refused.
        assert!(pool.restore(&[0, 2, 1]).is_err(), "{name}: flag 2");
        assert!(
            pool.restore(&[0u8; 33]).is_err(),
            "{name}: mark past capacity"
        );
        assert_same_state(pool.as_mut(), &model, name, "rejected restore");
    }
    // A state moves from one pool to the other and the next rounds agree.
    let state = pools[0].1.live().unwrap()[..model.hwm as usize].to_vec();
    let mut fresh: Vec<(String, Box<dyn SlotPool>)> = vec![(
        "restored cpu".to_string(),
        Box::new(CpuSlots::new(40, Split::serial()).unwrap()),
    )];
    if gpu_present() {
        fresh.push((
            "restored gpu".to_string(),
            Box::new(GpuSlots::new(0, 40).unwrap()),
        ));
    }
    model.grow(40);
    for (name, pool) in fresh.iter_mut() {
        pool.restore(&state).unwrap();
        assert!(pool.round().is_err(), "{name}: restore ends the round");
        assert_same_state(pool.as_mut(), &model, name, "restore");
    }
    let want = model.allocate(&[4, 1, 9]).unwrap();
    let r = model.round.clone().unwrap();
    for (name, pool) in fresh.iter_mut() {
        assert_eq!(pool.allocate(&[4, 1, 9]).unwrap(), want, "{name}");
        assert_eq!(pool.round().unwrap(), r, "{name}");
        assert_same_state(pool.as_mut(), &model, name, "round after restore");
    }
}

/// Totals past 2^32: the scans and the shortage report stay exact in 64 bits.
#[test]
fn counts_past_32_bits() {
    let counts = [
        3_000_000_000u64,
        3_000_000_000,
        5,
        1 << 40,
        0,
        u32::MAX as u64,
        (1 << 62) + 7,
    ];
    let want = exclusive_scan(&counts).unwrap();
    assert!(want[2] > u32::MAX as u64);
    let mut pools: Vec<(String, Box<dyn SlotPool>)> = cpu_splits()
        .into_iter()
        .map(|(name, split)| {
            let pool: Box<dyn SlotPool> = Box::new(CpuSlots::new(1000, split).unwrap());
            (name, pool)
        })
        .collect();
    if gpu_present() {
        pools.push(("gpu".to_string(), Box::new(GpuSlots::new(0, 1000).unwrap())));
    }
    let mut model = Model::new(1000);
    model.allocate(&[10, 20]).unwrap();
    model.release(&[3, 4, 25]);
    for (name, pool) in pools.iter_mut() {
        pool.allocate(&[10, 20]).unwrap();
        pool.release(&[3, 4, 25]).unwrap();
        assert_eq!(pool.scan(&counts).unwrap(), want, "{name}: scan");
        let short = pool.allocate(&counts).unwrap();
        assert_eq!(
            short,
            Alloc::Short {
                needed: *want.last().unwrap(),
                available: 3 + 1000 - 30
            },
            "{name}: short round"
        );
        assert_same_state(pool.as_mut(), &model, name, "a short round past 2^32");
    }
}

/// The GPU scan with more than 2^32 items: CUB's 64-bit item count and 64-bit sums.
#[test]
fn gpu_scan_past_2_pow_32_items() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let prefix = |i: u64| 3 * (i / 3) + [0, 2, 3][(i % 3) as usize];
    for n in [0u64, 1, 2, 3, 1000, (1 << 32) + 3] {
        let (total, bad) = gpu_scan64_selftest(0, n).unwrap();
        assert_eq!(bad, 0, "n = {n}: entries differ from the closed form");
        assert_eq!(total, prefix(n), "n = {n}: total");
    }
}
