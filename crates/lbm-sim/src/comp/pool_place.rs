//! Where the patches of the pool live (`docs/spec/amr_pool.md` 14.39): the size of every
//! device's pool from its memory (C-D49, C-D50) and the split of every level among the devices
//! from their capacities and speeds (Rule P, C-D51).
//!
//! Nothing here names a kind of device (C-D48): a device is the slots it holds and the cell
//! updates it does in a second. The functions are pure; [`host_memory`] alone asks the system.

use lbm_core::PATCH_CELLS;

/// Bytes a cell takes for the pass of the refinement indicator (its Laplacian and a flag).
const INDICATOR_BYTES_PER_CELL: u64 = 9;

/// Bytes a data slot takes in one tree: the kernel rows and those saved for the data move
/// (`[27]` i64 each), the slot origin (three int32) and the slot allocator.
const TABLE_BYTES_PER_SLOT: u64 = 2 * 27 * 8 + 12 + 20;

/// Trees of a device: the tree of the run and the trial tree the search and the rehearsals
/// change (C-D52).
pub const TREES: u64 = 2;

/// Bytes of one data slot on a device when the fields of a cell take `cell` bytes
/// (`Config::pool_bytes_per_cell`: more with the Spalart-Allmaras model): the fields of its 64
/// cells, the indicator's scratch, and its rows in both trees.
pub const fn slot_bytes(cell: u64) -> u64 {
    PATCH_CELLS as u64 * (cell + INDICATOR_BYTES_PER_CELL) + TREES * TABLE_BYTES_PER_SLOT
}

/// Bytes of one node in one tree: the key, ten byte arrays, child, data slot, the 27
/// neighbours, an eighth of a parent, eight lists, the ghost source and the eight child slots
/// of a covered patch, and the group allocator.
pub const NODE_BYTES: u64 = 8 + 10 + 8 + 8 + 27 * 8 + 1 + 8 * 8 + 8 + 64 + 5;

/// Tree nodes per patch of the levels above 0 when no tree says (a first grid of level 0
/// alone): a refined node's eight children and the ghost groups around them.
const NODES_PER_PATCH: f64 = 1.5;

/// Part of a device's free memory left for the buffers of the exchanges, the scratch of a
/// regrid and what the count of bytes misses, with [`RESERVE_BYTES`] (C-D49).
pub const RESERVE_FRACTION: f64 = 0.05;
pub const RESERVE_BYTES: u64 = 512 << 20;

/// The bytes of `room` left out of the pools ([`RESERVE_FRACTION`] and [`RESERVE_BYTES`]; a
/// room so small that the fixed part would be the larger one leaves the fraction twice).
pub fn reserve(room: u64) -> u64 {
    let part = (RESERVE_FRACTION * room as f64) as u64;
    part + part.min(RESERVE_BYTES)
}

/// What the pools are sized from (C-D49).
#[derive(Clone, Debug, PartialEq)]
pub struct Room {
    /// Bytes each device may still take for its pool and the growth of its trees: its limit
    /// less what is in use, the walls' tables and the reserve.
    pub bytes: Vec<u64>,
    /// Nodes of the tree now and the patches of its patch list, and those of level 0.
    pub nodes: u64,
    pub patches: u64,
    pub nodes0: u64,
    pub patches0: u64,
    /// The most patches the run can hold at once whatever the memory (the cell budget of the
    /// user, twice: the old and the new patches of a regrid): the trees are sized for no more.
    /// `None`: the memory decides.
    pub most: Option<u64>,
    /// Bytes of one data slot ([`slot_bytes`]).
    pub slot: u64,
}

/// The pools of a run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sizes {
    /// Data slots of each device.
    pub slots: Vec<u64>,
    /// Nodes the trees of every device are sized for.
    pub nodes: u64,
}

impl Room {
    /// Nodes per patch of the levels above 0.
    fn nodes_per_patch(&self) -> f64 {
        if self.patches > self.patches0 && self.nodes > self.nodes0 {
            (self.nodes - self.nodes0) as f64 / (self.patches - self.patches0) as f64
        } else {
            NODES_PER_PATCH
        }
    }

    /// Nodes of a tree whose patch list holds `patches` patches: the nodes above level 0 grow
    /// with the patches above level 0.
    pub fn nodes_for(&self, patches: u64) -> u64 {
        self.nodes + (self.nodes_per_patch() * patches.saturating_sub(self.patches) as f64).ceil() as u64
    }

    /// Patches the trees are sized for when the pools have `total` slots.
    fn held(&self, total: u64) -> u64 {
        self.most.map_or(total, |m| total.min(m))
    }

    /// Slots of device `d` when the pools have `total` slots in all.
    fn slots_at(&self, d: usize, total: u64) -> u64 {
        let trees = TREES * NODE_BYTES * (self.nodes_for(self.held(total)) - self.nodes);
        self.bytes[d].saturating_sub(trees) / self.slot
    }

    /// The pools (C-D49, C-D50): every device's memory holds its slots and both its trees,
    /// which hold the nodes of as many patches as all pools have slots, or of [`Room::most`]
    /// when that is less. The largest total with that property (the slots fall as the trees
    /// grow, so it is found by bisection). The slots are what the memory holds: a pool larger
    /// than the run can fill need not be made whole.
    pub fn sizes(&self) -> Sizes {
        let n = self.bytes.len();
        let sum = |t: u64| (0..n).map(|d| self.slots_at(d, t)).sum::<u64>();
        // sum(t) - t falls with t: the largest t with sum(t) >= t
        let (mut lo, mut hi) = (0u64, sum(0));
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if sum(mid) >= mid {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let mut slots: Vec<u64> = (0..n).map(|d| self.slots_at(d, lo)).collect();
        // whole numbers can leave a slot or two beyond the total the trees are sized for: the
        // largest pools give them up
        let mut excess = slots.iter().sum::<u64>() - lo;
        while excess > 0 {
            let d = (0..n).max_by_key(|&d| (slots[d], std::cmp::Reverse(d))).expect("a device");
            slots[d] -= 1;
            excess -= 1;
        }
        Sizes { slots, nodes: self.nodes_for(self.held(lo)) }
    }
}

/// Splits `n` among the devices in proportion to their `speed`, none above its `cap`:
/// `x_d = min(cap_d, lambda speed_d)` with the `x_d` summing to `n` (C-D51). Whole numbers:
/// the parts are rounded down and the rest goes to the largest remainders, the lower device
/// first among equals. `None` when the caps do not hold `n`.
pub fn split_by_speed(n: u64, caps: &[u64], speed: &[f64]) -> Option<Vec<u64>> {
    let nd = caps.len();
    if caps.iter().sum::<u64>() < n {
        return None;
    }
    let mut x = vec![0u64; nd];
    let mut open: Vec<usize> = (0..nd).filter(|&d| caps[d] > 0).collect();
    let mut left = n;
    // devices that reach their cap take it; the others share the rest
    loop {
        let total: f64 = open.iter().map(|&d| speed[d].max(0.0)).sum();
        let part = |d: usize| -> f64 {
            if total > 0.0 { left as f64 * speed[d].max(0.0) / total } else { left as f64 / open.len().max(1) as f64 }
        };
        let full: Vec<usize> = open.iter().copied().filter(|&d| part(d) >= caps[d] as f64).collect();
        if full.is_empty() || full.len() == open.len() {
            if full.len() == open.len() {
                // every open device is at its cap: the caps hold exactly what is left, or more
                // by rounding of the parts; fill in order
                for &d in &open {
                    x[d] = caps[d].min(left);
                    left -= x[d];
                }
                break;
            }
            let parts: Vec<f64> = open.iter().map(|&d| part(d)).collect();
            let mut rest = left;
            for (i, &d) in open.iter().enumerate() {
                x[d] = (parts[i].floor() as u64).min(caps[d]);
                rest -= x[d];
            }
            let mut order: Vec<usize> = (0..open.len()).collect();
            order.sort_by(|&a, &b| {
                let (fa, fb) = (parts[a] - parts[a].floor(), parts[b] - parts[b].floor());
                fb.total_cmp(&fa).then(open[a].cmp(&open[b]))
            });
            while rest > 0 {
                let before = rest;
                for &i in &order {
                    let d = open[i];
                    if rest > 0 && x[d] < caps[d] {
                        x[d] += 1;
                        rest -= 1;
                    }
                }
                if rest == before {
                    return None;
                }
            }
            left = 0;
            break;
        }
        for &d in &full {
            x[d] = caps[d];
            left -= caps[d];
        }
        open.retain(|d| !full.contains(d));
        if open.is_empty() {
            break;
        }
    }
    (left == 0).then_some(x)
}

/// The patches of one level: the real ones, whose Morton order the cuts divide, and all of
/// its patch list (real, ghost, covered), which take slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelLoad {
    pub real: u64,
    pub listed: u64,
}

impl LevelLoad {
    /// Real patches of the level that `slots` slots hold.
    pub fn real_in(&self, slots: u64) -> u64 {
        if self.listed == 0 { u64::MAX } else { (slots as u128 * self.real as u128 / self.listed as u128) as u64 }
    }
}

/// The memory of the host as the system counts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostMemory {
    /// Bytes this process has committed. On Linux: its private writable memory (`VmData`),
    /// which like the commit charge of Windows counts memory when it is allocated, not
    /// when it is first written.
    pub committed: u64,
    /// Bytes of physical memory free now. On Linux: `MemAvailable`, what new work can take
    /// without swapping.
    pub available: u64,
    /// Bytes this process may still commit: what is left of the commit limit of the system
    /// (physical memory and page files). The memory a process takes on a GPU counts against
    /// it as well on Windows (measured, `amr_pool.md` 14.39.4). Linux has no such limit
    /// unless it is configured to (it overcommits): there this is the memory that is
    /// available plus the swap space that is free.
    pub commit_free: u64,
}

/// The memory of the host now; `None` where the system is not asked (neither Windows nor
/// Linux) or does not answer.
pub fn host_memory() -> Option<HostMemory> {
    sys::host_memory()
}

// ==================== load movement: begin (amr_pool.md 14.40.4)
/// Faces of a cube: a chunk of `n` patches loads about `CHUNK_FACES * n^(2/3)` patches around
/// it (the layer of one patch on each face of a cube of `n`).
const CHUNK_FACES: f64 = 6.0;

/// The devices whose patches move (the homes) and those that compute them in transit buffers
/// (C-D61, `docs/spec/load_queue.md` Q-D27): a pool of `caps` slots holds more for its device's
/// `speed` than all pools together hold for all speeds, or less. The first ones work longest in a
/// step, the second ones wait for them. `None` when there is no such pair; a device whose pool
/// its memory does not bind (`fixed`) gets its share by its speed (Rule P) and has no buffer.
pub fn transit_ends(caps: &[u64], speed: &[f64], fixed: &[bool]) -> Option<(Vec<usize>, Vec<usize>)> {
    let ds: Vec<usize> = (0..caps.len()).filter(|&d| speed[d] > 0.0 && speed[d].is_finite()).collect();
    let sum = |f: &dyn Fn(usize) -> f64| ds.iter().map(|&d| f(d)).sum::<f64>();
    let mean = sum(&|d| caps[d] as f64) / sum(&|d| speed[d]);
    let ratio = |d: usize| caps[d] as f64 / speed[d];
    let homes: Vec<usize> = ds.iter().copied().filter(|&d| ratio(d) > mean).collect();
    let buffers: Vec<usize> = ds.iter().copied().filter(|&d| fixed[d] && ratio(d) < mean).collect();
    (!homes.is_empty() && !buffers.is_empty()).then_some((homes, buffers))
}

/// Slots of the transit buffer (C-D61) for a home with `n_home` patches of the finest level
/// when the buffer's device does the part `w` of the work of both ends (`w = s_b / (s_h +
/// s_b)` of their speeds). A buffer of `B` slots takes the memory of `B` patches from its
/// device, which the home then holds; chunks of `B` slots load `1 + 6 B^(-1/3)` slots for
/// every patch they compute. The time of a window, `r_h r_t (n + B) / (r_h + r_t)` with
/// `r_t` proportional to `1 + 6 B^(-1/3)`, is least where
///
/// ```text
/// B^(4/3) + 6 B = 2 w n
/// ```
///
/// (the derivative of its logarithm: `1 / n = w 2 B^(-4/3) / (1 + 6 B^(-1/3))`).
///
/// A buffer of `sets` sets of fields (C-D69: one runs a chunk while the next is packed) takes
/// the memory of `sets B` patches: the time is `r_h r_t (n + sets B) / (r_h + r_t)`, least where
/// `B^(4/3) + 6 B = 2 w n / sets`.
pub fn transit_slots(n_home: u64, w: f64, sets: u64) -> u64 {
    let rhs = (CHUNK_FACES / 3.0) * w.clamp(0.0, 1.0) * n_home as f64 / sets.max(1) as f64;
    let f = |b: u64| (b as f64).powf(4.0 / 3.0) + CHUNK_FACES * b as f64;
    // f grows with B and f(n) >= rhs: the largest B with f(B) <= rhs
    let (mut lo, mut hi) = (0u64, n_home);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if f(mid) <= rhs {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// What a patch costs the thread of a transit buffer in a window, in seconds, as measured when
/// the run starts (`docs/spec/load_queue.md` Q-D10). Windows of two steps and of one have costs
/// of their own: the passes take half as long in the second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransitCost {
    /// Every patch loaded: its rows packed in host memory and sent.
    pub up: f64,
    /// Every patch whose rows come back: the passes the thread waits for, its rows back and in
    /// their places.
    pub down: f64,
    /// Every window, before the patches come at the pace of the two above: the buffer starts
    /// empty (Q-D25). It is that of a full chunk, `slots` patches loaded; a window that does not
    /// fill one has its part of it.
    pub lead: f64,
    pub slots: u64,
}

/// Patches loaded for every patch a chunk of a buffer of `slots` slots computes, before a plan
/// says it (the model of [`transit_slots`]).
pub fn transit_loaded(slots: u64) -> f64 {
    1.0 + CHUNK_FACES / (slots.max(1) as f64).cbrt()
}

/// A home in a window of load movement (`docs/spec/load_queue.md` Q-D10).
#[derive(Clone, Copy, Debug)]
pub struct TransitHome {
    /// Steps of the level in the window: two on the finest level, one on the others (Q-D7).
    pub steps: usize,
    /// Its real patches of the level.
    pub n_home: u64,
    /// Its speed in cell updates per second (or its share, without `cost`), while the buffers work
    /// beside it, where the start measured it (Q-D25).
    pub s_home: f64,
    /// Patches the home computes again beside those that move (the plan's rings).
    pub ring: u64,
    /// For every patch that moves: patches loaded, ghosts and covered patches whose rows come
    /// back with it, and patches computed in the buffer for others alone.
    pub loaded: f64,
    pub back: f64,
    pub twice: f64,
    /// What the buffer's thread takes for them; `None`: the passes at the speed of its device
    /// alone.
    pub cost: Option<TransitCost>,
    /// Seconds of the home in a window beside its passes ([`HomeCost`]).
    pub beside: f64,
}

/// What the home does in a window beside its passes, in seconds, as measured when the run
/// starts (`docs/spec/load_queue.md` Q-D23).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HomeCost {
    /// Every ghost patch it fills while the buffer works.
    pub ghost: f64,
    /// Every patch it restricts.
    pub child: f64,
}

/// Patches of every home that move in a window, when the buffers are on devices with `(patches,
/// speed)` of their own: all of them end it together, after `T` seconds, when
///
/// ```text
/// T = (n_home - X + ring) w / s_home + beside                           for every home with X > 0
/// sum_buffers max(0, T - n w / s)
///   = sum_homes [X (loaded up + (1 + back) down + twice w / s_mean) + B lead min(1, X loaded / (B slots))]
/// ```
///
/// with `w` the cell updates of a patch in a window and `B` the number of buffers: what every
/// device does in the window, and the time the buffers have for patches of others. The right side
/// falls and the left one grows with `T`, so halving finds it. Everything in it is known before
/// the step: the patch list, the plan, and the values measured when the run starts. No time of a
/// step enters (user decision 2026-12-16).
pub fn transit_shares(homes: &[TransitHome], buffers: &[(u64, f64)]) -> Vec<u64> {
    let able: Vec<(u64, f64)> = buffers.iter().copied().filter(|&(_, s)| s > 0.0).collect();
    if able.is_empty() || homes.is_empty() {
        return vec![0; homes.len()];
    }
    let nb = able.len() as f64;
    let mean = able.iter().map(|b| b.1).sum::<f64>() / nb;
    let w = |h: &TransitHome| (h.steps * PATCH_CELLS) as f64;
    // the patches of a home that move when it ends after `t`
    let moved = |h: &TransitHome, t: f64| -> f64 {
        if h.s_home > 0.0 {
            ((h.n_home + h.ring) as f64 - (t - h.beside) * h.s_home / w(h)).clamp(0.0, h.n_home as f64)
        } else {
            0.0
        }
    };
    let cost = |h: &TransitHome, x: f64| -> f64 {
        let own = w(h) / mean;
        let each = h.cost.map_or(own, |c| h.loaded * c.up + (1.0 + h.back) * c.down) + h.twice * own;
        let lead = h.cost.map_or(0.0, |c| nb * c.lead * (x * h.loaded / (nb * c.slots as f64)).min(1.0));
        x * each + lead
    };
    let w0 = w(&homes[0]);
    let early = |t: f64| {
        let free: f64 = able.iter().map(|&(n, s)| (t - n as f64 * w0 / s).max(0.0)).sum();
        free < homes.iter().map(|h| cost(h, moved(h, t))).sum::<f64>()
    };
    // at `hi` no patch moves
    let hi = homes.iter().filter(|h| h.s_home > 0.0).map(|h| (h.n_home + h.ring) as f64 * w(h) / h.s_home + h.beside);
    let (mut lo, mut hi) = (0.0, hi.fold(0.0, f64::max));
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if early(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    homes.iter().map(|h| moved(h, hi).round() as u64).collect()
}

// ==================== load movement: end

#[cfg(windows)]
mod sys {
    use super::HostMemory;
    use std::ffi::c_void;

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut ProcessMemoryCounters, cb: u32) -> i32;
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }

    pub fn host_memory() -> Option<HostMemory> {
        // SAFETY: both structures are plain data of the sizes passed, zeroed, with their
        // length fields set as the calls ask; the pseudo handle of the process needs no close.
        unsafe {
            let mut pmc: ProcessMemoryCounters = std::mem::zeroed();
            pmc.cb = size_of::<ProcessMemoryCounters>() as u32;
            if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) == 0 {
                return None;
            }
            let mut ms: MemoryStatusEx = std::mem::zeroed();
            ms.length = size_of::<MemoryStatusEx>() as u32;
            if GlobalMemoryStatusEx(&mut ms) == 0 {
                return None;
            }
            Some(HostMemory {
                committed: pmc.pagefile_usage as u64,
                available: ms.avail_phys,
                commit_free: ms.avail_page_file,
            })
        }
    }
}

#[cfg(target_os = "linux")]
mod sys {
    use super::HostMemory;

    /// The value of `key` (with its colon) in a file of `/proc` whose lines read
    /// `Key:   123 kB`, in bytes.
    fn kib_field(text: &str, key: &str) -> Option<u64> {
        let rest = text.lines().find_map(|line| line.strip_prefix(key))?;
        let mut words = rest.split_whitespace();
        let value: u64 = words.next()?.parse().ok()?;
        (words.next() == Some("kB")).then(|| value.saturating_mul(1024))
    }

    pub(super) fn parse(status: &str, meminfo: &str) -> Option<HostMemory> {
        let available = kib_field(meminfo, "MemAvailable:")?;
        Some(HostMemory {
            committed: kib_field(status, "VmData:")?,
            available,
            commit_free: available.saturating_add(kib_field(meminfo, "SwapFree:").unwrap_or(0)),
        })
    }

    pub fn host_memory() -> Option<HostMemory> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse(&status, &meminfo)
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod sys {
    pub fn host_memory() -> Option<super::HostMemory> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbm_io::config::{POOL_BYTES_PER_CELL, POOL_SA_BYTES_PER_CELL};

    /// A data slot of a run without the Spalart-Allmaras model.
    const SLOT_BYTES: u64 = slot_bytes(POOL_BYTES_PER_CELL);

    #[test]
    fn a_split_follows_the_speeds_up_to_the_caps() {
        // room for all: the speed shares
        assert_eq!(split_by_speed(1000, &[10_000, 10_000], &[0.9, 0.1]), Some(vec![900, 100]));
        // the fast device is full: the other takes the rest
        assert_eq!(split_by_speed(1000, &[300, 10_000], &[0.9, 0.1]), Some(vec![300, 700]));
        // three devices, one full: the others by their speeds
        assert_eq!(split_by_speed(1000, &[100, 10_000, 10_000], &[0.5, 0.3, 0.2]), Some(vec![100, 540, 360]));
        // rounding: the parts sum to n, the larger remainder first
        let x = split_by_speed(10, &[100, 100, 100], &[1.0, 1.0, 1.0]).unwrap();
        assert_eq!(x.iter().sum::<u64>(), 10);
        assert_eq!(x, vec![4, 3, 3]);
        // no room
        assert_eq!(split_by_speed(1000, &[300, 600], &[0.9, 0.1]), None);
        // the caps hold exactly n
        assert_eq!(split_by_speed(900, &[300, 600], &[0.9, 0.1]), Some(vec![300, 600]));
        // a device without speed takes only what the others cannot
        assert_eq!(split_by_speed(1000, &[300, 10_000], &[1.0, 0.0]), Some(vec![300, 700]));
        assert_eq!(split_by_speed(0, &[5, 5], &[1.0, 1.0]), Some(vec![0, 0]));
    }

    #[test]
    fn the_pools_fill_the_memory_with_slots_and_trees() {
        let room = Room {
            bytes: vec![16 << 30, 64 << 30],
            nodes: 2_000_000,
            patches: 1_600_000,
            nodes0: 1_000_000,
            patches0: 1_000_000,
            most: None,
            slot: SLOT_BYTES,
        };
        // the fields of the Spalart-Allmaras model in every cell of a slot (turbulence.md 9.1)
        assert_eq!(slot_bytes(POOL_BYTES_PER_CELL + POOL_SA_BYTES_PER_CELL) - SLOT_BYTES, 12 * PATCH_CELLS as u64);
        let s = room.sizes();
        let total: u64 = s.slots.iter().sum();
        assert_eq!(s.nodes, room.nodes_for(total));
        // every device's bytes hold its slots and the growth of both its trees
        for d in 0..2 {
            let used = s.slots[d] * SLOT_BYTES + TREES * NODE_BYTES * (s.nodes - room.nodes);
            assert!(used <= room.bytes[d], "device {d}: {used} of {}", room.bytes[d]);
            // and not a thousand slots more
            assert!(used + 1000 * SLOT_BYTES + TREES * NODE_BYTES * 4000 > room.bytes[d], "device {d}: {used} of {}", room.bytes[d]);
        }
        // a budget of the user below the memory: the trees stay as they are and the slots are
        // what the memory holds
        let small = Room { most: Some(50_000), ..room.clone() };
        let s = small.sizes();
        assert_eq!(s.nodes, room.nodes);
        assert_eq!(s.slots, vec![(16u64 << 30) / SLOT_BYTES, (64u64 << 30) / SLOT_BYTES]);
        // the reserve: 5 % and 512 MiB of a large room, 10 % of a small one
        assert_eq!(reserve(100 << 30), (5u64 << 30) + (512 << 20));
        assert_eq!(reserve(1 << 30), 2 * ((0.05 * (1u64 << 30) as f64) as u64));
        // a device without room for the trees holds nothing
        let none = Room { bytes: vec![1 << 20, 64 << 30], ..room };
        assert_eq!(none.sizes().slots[0], 0);
    }

    #[test]
    fn the_host_reports_its_memory() {
        if let Some(m) = host_memory() {
            assert!(m.committed > 0 && m.available > 0);
        }
        #[cfg(any(windows, target_os = "linux"))]
        {
            let m = host_memory().expect("the system tells its memory");
            println!(
                "host memory: {:.3} GiB committed by this process, {:.2} GiB available, {:.2} GiB of commit left",
                m.committed as f64 / (1u64 << 30) as f64,
                m.available as f64 / (1u64 << 30) as f64,
                m.commit_free as f64 / (1u64 << 30) as f64
            );
            assert!(m.commit_free >= m.available / 2);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_files_of_proc_are_read_in_bytes() {
        let status =
            "Name:\tlbm\nVmPeak:\t  900000 kB\nVmData:\t  524288 kB\nVmStk:\t     132 kB\n";
        let meminfo = "MemTotal:       131072000 kB\nMemFree:         1000000 kB\nMemAvailable:   67108864 kB\nSwapTotal:       8388608 kB\nSwapFree:        4194304 kB\n";
        let m = sys::parse(status, meminfo).unwrap();
        assert_eq!(m.committed, 512 << 20);
        assert_eq!(m.available, 64 << 30);
        assert_eq!(m.commit_free, (64u64 << 30) + (4 << 30));
        // a system without swap, and a kernel too old to tell what is available
        let no_swap = "MemAvailable:   1024 kB\n";
        assert_eq!(sys::parse(status, no_swap).unwrap().commit_free, 1 << 20);
        assert_eq!(sys::parse(status, "MemFree: 1024 kB\n"), None);
    }

    // ==================== load movement: begin (amr_pool.md 14.40.4)
    #[test]
    fn transit_ends_follow_the_memory_per_speed() {
        let ends = |h: &[usize], b: &[usize]| Some((h.to_vec(), b.to_vec()));
        // the fast device with the small pool waits: the buffer is there
        assert_eq!(transit_ends(&[581_064, 2_901_143], &[37.3e6, 4.3e6], &[true, true]), ends(&[1], &[0]));
        assert_eq!(transit_ends(&[2_901_143, 581_064], &[4.3e6, 37.3e6], &[true, true]), ends(&[0], &[1]));
        // its pool is not bound by its memory, the same memory for the speed, one device
        assert_eq!(transit_ends(&[581_064, 2_901_143], &[37.3e6, 4.3e6], &[false, true]), None);
        assert_eq!(transit_ends(&[100, 200], &[1.0, 2.0], &[true, true]), None);
        assert_eq!(transit_ends(&[100], &[1.0], &[true]), None);
        // several homes, several buffers, and a device that holds what it can step
        assert_eq!(transit_ends(&[100, 900, 300], &[10.0, 1.0, 1.0], &[true; 3]), ends(&[1, 2], &[0]));
        assert_eq!(transit_ends(&[100, 900, 100], &[10.0, 1.0, 12.0], &[true; 3]), ends(&[1], &[0, 2]));
        assert_eq!(transit_ends(&[100, 500, 200, 1000], &[10.0, 2.5, 1.0, 4.5], &[true; 4]), ends(&[1, 2, 3], &[0]));
        assert_eq!(transit_ends(&[100, 700, 100], &[8.0, 0.0, 1.0], &[true; 3]), ends(&[2], &[0]));
    }

    #[test]
    fn transit_slots_solve_their_equation() {
        for sets in [1u64, 2] {
            for (n, w) in [(1_530_000u64, 0.897), (300_000, 0.9), (36_000, 0.5), (1000, 1.0)] {
                let b = transit_slots(n, w, sets);
                let f = |b: u64| (b as f64).powf(4.0 / 3.0) + 6.0 * b as f64;
                let rhs = 2.0 * w * n as f64 / sets as f64;
                assert!(f(b) <= rhs && f(b + 1) > rhs, "{n} {w} {sets}: {b}");
                // the time of a window is least there among the sizes around it: r_t of the
                // model, r_h the one that makes the buffer's part of the work w at the solution
                if w < 1.0 {
                    let rt = |b: u64| 1.0 + 6.0 / (b as f64).cbrt();
                    let rh = rt(b) * w / (1.0 - w);
                    let t = |x: u64| rh * rt(x) * (n + sets * x) as f64 / (rh + rt(x));
                    assert!(t(b) <= t(b / 2) && t(b) <= t(b * 2), "{n} {w} {sets}: {} {} {}", t(b / 2), t(b), t(b * 2));
                }
            }
        }
        assert_eq!(transit_slots(0, 0.9, 2), 0);
        assert_eq!(transit_slots(1000, 0.0, 2), 0);
    }

    #[test]
    fn transit_share_meets_both_ends() {
        // one home and one buffer
        let share = |h: &TransitHome, n: u64, s: f64| transit_shares(&[*h], &[(n, s)])[0];
        let e = TransitHome {
            steps: 2,
            n_home: 300_000,
            s_home: 4.3e6,
            ring: 0,
            loaded: 1.0,
            back: 0.0,
            twice: 0.0,
            cost: None,
            beside: 0.0,
        };
        // speeds alone: both ends take as long
        let x = share(&e, 547_000, 37.3e6);
        let (a, t) = ((300_000 - x) as f64 / 4.3e6, (547_000 + x) as f64 / 37.3e6);
        assert!((a - t).abs() < 1e-5 * a, "{x}: {a} {t}");
        let e0 = TransitHome {
            n_home: 1000,
            s_home: 1.0,
            ..e
        };
        assert_eq!(share(&e0, 0, 1e30), 1000);
        assert_eq!(share(&e0, 0, 0.0), 0);
        assert_eq!(share(&e0, 100_000, 10.0), 0);
        // with the ways of the rows and the rings
        let cost = TransitCost {
            up: 1.8e-6,
            down: 3.1e-6,
            lead: 0.0,
            slots: 30_000,
        };
        let e = TransitHome {
            steps: 2,
            n_home: 800_000,
            s_home: 4.8e6,
            ring: 15_000,
            loaded: 1.7,
            back: 0.0,
            twice: 0.0,
            cost: Some(cost),
            beside: 0.0,
        };
        let x = share(&e, 250_000, 56e6);
        let home = (800_000 - x + 15_000) as f64 * 128.0 / 4.8e6;
        let buffer = 250_000.0 * 128.0 / 56e6 + x as f64 * (1.7 * 1.8e-6 + 3.1e-6);
        assert!(x > 0 && x < 800_000 && (home - buffer).abs() < 1e-4 * home, "{x}: {home} {buffer}");
        // dearer ways: fewer patches move
        let dear = TransitCost { up: 3.6e-6, ..cost };
        assert!(share(&TransitHome { cost: Some(dear), ..e }, 250_000, 56e6) < x);
        // a buffer that starts late: fewer, and both still end together
        let late = TransitCost { lead: 0.2, ..cost };
        let y = share(&TransitHome { cost: Some(late), ..e }, 250_000, 56e6);
        let home = (800_000 - y + 15_000) as f64 * 128.0 / 4.8e6;
        let buffer = 250_000.0 * 128.0 / 56e6 + 0.2 + y as f64 * (1.7 * 1.8e-6 + 3.1e-6);
        assert!(y < x && (home - buffer).abs() < 1e-4 * home, "{y}: {home} {buffer}");
        // patches that fill no chunk: their part of it
        let few = TransitHome {
            n_home: 9000,
            ring: 500,
            cost: Some(late),
            ..e
        };
        let y = share(&few, 3000, 56e6);
        let home = (9000 - y + 500) as f64 * 128.0 / 4.8e6;
        let buffer = 3000.0 * 128.0 / 56e6 + y as f64 * (1.7 * 1.8e-6 + 3.1e-6 + 0.2 * 1.7 / 30_000.0);
        assert!(y > 0 && (home - buffer).abs() < 1e-3 * home, "{y}: {home} {buffer}");
        // other work of the home in the window: more move, and both still end together
        let x1 = share(&TransitHome { beside: 0.9, ..e }, 250_000, 56e6);
        let home = (800_000 - x1 + 15_000) as f64 * 128.0 / 4.8e6 + 0.9;
        let buffer = 250_000.0 * 128.0 / 56e6 + x1 as f64 * (1.7 * 1.8e-6 + 3.1e-6);
        assert!(x1 > x && x1 < 800_000 && (home - buffer).abs() < 1e-4 * home, "{x1}: {home} {buffer}");
        // a window of one step, with rows of ghosts and covered patches and patches computed twice
        let e = TransitHome {
            steps: 1,
            n_home: 140_000,
            ring: 4_000,
            back: 0.5,
            twice: 0.25,
            ..e
        };
        let x = share(&e, 40_000, 56e6);
        let home = (140_000 - x + 4_000) as f64 * 64.0 / 4.8e6;
        let buffer = 40_000.0 * 64.0 / 56e6 + x as f64 * (1.7 * 1.8e-6 + 1.5 * 3.1e-6 + 0.25 * 64.0 / 56e6);
        assert!(x > 0 && x < 140_000 && (home - buffer).abs() < 1e-4 * home, "{x}: {home} {buffer}");
        assert!((transit_loaded(27_000) - 1.2).abs() < 1e-12);
    }

    /// Several homes and buffers (Q-D27): all that take part end together, a home that is done
    /// before keeps its patches.
    #[test]
    fn transit_shares_meet_every_end() {
        let h = |n_home: u64, s_home: f64, lead: f64| TransitHome {
            steps: 2,
            n_home,
            s_home,
            ring: 1000,
            loaded: 1.7,
            back: 0.0,
            twice: 0.0,
            cost: Some(TransitCost {
                up: 1.8e-6,
                down: 3.1e-6,
                lead,
                slots: 30_000,
            }),
            beside: 0.1,
        };
        let each = 1.7 * 1.8e-6 + 3.1e-6;
        let end = |h: &TransitHome, x: u64| (h.n_home - x + h.ring) as f64 * 128.0 / h.s_home + h.beside;
        // one home, two buffers of different speeds: as much as both have time for
        let buffers = [(250_000, 56e6), (100_000, 30e6)];
        let home = h(900_000, 4.8e6, 0.2);
        let x = transit_shares(&[home], &buffers)[0];
        let t = end(&home, x);
        let free: f64 = buffers.iter().map(|&(n, s)| t - n as f64 * 128.0 / s - 0.2).sum();
        assert!(x > 0 && (free - x as f64 * each).abs() < 1e-4 * free, "{x}: {t} {free}");
        // two homes, one buffer
        let homes = [h(500_000, 4.8e6, 0.0), h(400_000, 2.4e6, 0.0)];
        let x = transit_shares(&homes, &buffers[..1]);
        let t = [end(&homes[0], x[0]), end(&homes[1], x[1])];
        let free = t[0] - 250_000.0 * 128.0 / 56e6;
        assert!(x[0] > 0 && x[1] > 0 && (t[0] - t[1]).abs() < 1e-3 * t[0], "{x:?}: {t:?}");
        assert!((free - (x[0] + x[1]) as f64 * each).abs() < 1e-3 * free, "{x:?}: {free}");
        // a small home is done first: nothing of it moves
        let homes = [h(500_000, 4.8e6, 0.0), h(2_000, 4.8e6, 0.0)];
        let x = transit_shares(&homes, &buffers[..1]);
        assert!(x[0] > 0 && x[1] == 0, "{x:?}");
        assert_eq!(x[0], transit_shares(&homes[..1], &buffers[..1])[0]);
        assert_eq!(transit_shares(&homes, &[]), [0, 0]);
    }
    // ==================== load movement: end
}
