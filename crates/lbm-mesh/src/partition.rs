//! Ownership of patches by devices (`docs/DESIGN.md` section 7).
//!
//! Devices are not assigned whole levels. On every level the patches of all roles are put in
//! the order of the space-filling curve (Morton order) and the curve is cut into one contiguous
//! run per device. With two devices a level has one split point: device 0 owns the curve
//! positions below it, device 1 the rest. Moving the split point by `k` patches moves `k`
//! patches from one device to the other.
//!
//! Because every role of a level is stored in Morton order, the run of a device is a contiguous
//! index range per role ([`Partition::device_role_range`]): a kernel launch per device still
//! covers ranges.

use std::ops::Range;

use crate::error::MeshError;
use crate::key::{CHILDREN, Role, opposite_slot};
use crate::topology::{Counts, Topology};
use lbm_core::{NBR, NBR_SELF};

/// Most devices a partition can hold (owners are stored as `u8`).
pub const MAX_DEVICES: usize = 255;

/// Which device owns every patch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Partition {
    n_devices: usize,
    /// Per level: global patch indices of all roles in curve order.
    order: Vec<Vec<u32>>,
    /// Per level: `n_devices + 1` positions in `order`. Device `d` owns the positions
    /// `splits[d]..splits[d + 1]`.
    splits: Vec<Vec<u32>>,
    /// Owner of every patch, indexed by global patch index.
    owner: Vec<u8>,
}

/// Patches of one level that change owner, in curve order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Migration {
    pub level: usize,
    pub from: u8,
    pub to: u8,
    /// Global patch indices.
    pub patches: Vec<u32>,
}

/// Border patches of one level: the patches that have a same-level neighbour on another device.
///
/// The entries of device `d` are `device_start[d]..device_start[d + 1]`, in curve order. For
/// entry `i`, bit `n` of `slots[i]` is set when the neighbour in slot `n` of `patch[i]` exists
/// and belongs to another device. The relation is symmetric: when bit `n` of patch `p` points at
/// patch `q`, then `q` is a border patch of its device with bit `26 - n` set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Halo {
    pub level: usize,
    pub device_start: Vec<u32>,
    pub patch: Vec<u32>,
    pub slots: Vec<u32>,
}

/// One border relation: `patch` (owned by `owner`) has `neighbour` (owned by `neighbour_owner`)
/// in slot `slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HaloLink {
    pub patch: u32,
    pub owner: u8,
    pub slot: u8,
    pub neighbour: u32,
    pub neighbour_owner: u8,
}

impl Halo {
    /// Border patches of one device and their slot masks.
    pub fn of_device(&self, device: usize) -> (&[u32], &[u32]) {
        let r = self.device_start[device] as usize..self.device_start[device + 1] as usize;
        (&self.patch[r.clone()], &self.slots[r])
    }

    pub fn len(&self) -> usize {
        self.patch.len()
    }

    pub fn is_empty(&self) -> bool {
        self.patch.is_empty()
    }

    /// Every `(patch, slot)` pair that crosses a device boundary.
    pub fn links<'a>(
        &'a self,
        topo: &'a Topology,
        part: &'a Partition,
    ) -> impl Iterator<Item = HaloLink> + 'a {
        self.patch
            .iter()
            .zip(self.slots.iter())
            .flat_map(move |(&p, &mask)| {
                let row = topo.nbr_of(p);
                (0..NBR)
                    .filter(move |&s| (mask >> s) & 1 == 1)
                    .map(move |s| HaloLink {
                        patch: p,
                        owner: part.owner(p),
                        slot: s as u8,
                        neighbour: row[s] as u32,
                        neighbour_owner: part.owner(row[s] as u32),
                    })
            })
    }

    /// The patches of other devices that `device` reads or writes through its border patches:
    /// the copies it must hold. Sorted by patch index.
    pub fn copies_for(&self, topo: &Topology, device: usize) -> Vec<u32> {
        let (patches, slots) = self.of_device(device);
        let mut out = Vec::new();
        for (&p, &mask) in patches.iter().zip(slots) {
            let row = topo.nbr_of(p);
            for s in 0..NBR {
                if (mask >> s) & 1 == 1 {
                    out.push(row[s] as u32);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Cross-level relations of one level that cross a device boundary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CrossLevel {
    /// `[ghost patch, coarse patch]`: the coarse patch is the source of the ghost patch or one
    /// of the source's 26 neighbours (the interpolation stencil) and belongs to another device.
    pub ghost_needs: Vec<[u32; 2]>,
    /// `[covered patch, child]`: the child belongs to another device.
    pub covered_needs: Vec<[u32; 2]>,
}

/// Settings of [`Partition::rebalance`] and [`Partition::rebalance_level`].
#[derive(Clone, Debug, PartialEq)]
pub struct RebalanceOptions {
    /// Nothing moves while `(slowest - fastest) / mean` of the measured times stays below this.
    pub tolerance: f64,
    /// Fraction of the computed change in shares that is applied (1 = all of it).
    pub relaxation: f64,
    /// Most curve positions a split point may move in one call. `None`: no limit.
    pub max_shift: Option<u32>,
    /// Most patches each device may own over all levels (memory). `None`: no limit. The copies
    /// of border patches are not counted; leave room for them. Applied by
    /// [`Partition::rebalance`] through [`Partition::fit_capacity`].
    pub capacity_patches: Option<Vec<u64>>,
}

impl Default for RebalanceOptions {
    fn default() -> Self {
        RebalanceOptions {
            tolerance: 0.05,
            relaxation: 1.0,
            max_shift: None,
            capacity_patches: None,
        }
    }
}

/// Result of [`Partition::rebalance`] and [`Partition::rebalance_level`].
#[derive(Clone, Debug, PartialEq)]
pub struct Rebalance {
    /// Patches that changed owner. Empty when the times were within the tolerance.
    pub migrations: Vec<Migration>,
    /// `(slowest - fastest) / mean` of the measured times.
    pub imbalance: f64,
    /// The same measure predicted for the new split with the deduced speeds.
    pub predicted_imbalance: f64,
    /// Work per unit time of each device, deduced from the measurement.
    pub speeds: Vec<f64>,
    /// Share of the work each device holds after the move.
    pub shares: Vec<f64>,
    /// Patches that changed owner.
    pub moved: usize,
}

fn spread(times: &[f64]) -> f64 {
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    if !(mean > 0.0) {
        return 0.0;
    }
    let max = times.iter().copied().fold(f64::MIN, f64::max);
    let min = times.iter().copied().fold(f64::MAX, f64::min);
    (max - min) / mean
}

/// Work per unit time of each device. A device without work or without a time takes the mean
/// of the others.
fn deduce_speeds(work: &[f64], times: &[f64]) -> Vec<f64> {
    let known = |d: usize| work[d] > 0.0 && times[d] > 0.0;
    let n_known = (0..work.len()).filter(|&d| known(d)).count();
    let mean = if n_known == 0 {
        1.0
    } else {
        (0..work.len())
            .filter(|&d| known(d))
            .map(|d| work[d] / times[d])
            .sum::<f64>()
            / n_known as f64
    };
    (0..work.len())
        .map(|d| if known(d) { work[d] / times[d] } else { mean })
        .collect()
}

fn check_rebalance_input(
    times: &[f64],
    n: usize,
    opts: &RebalanceOptions,
) -> Result<(), MeshError> {
    if times.len() != n || times.iter().any(|t| !(t.is_finite() && *t >= 0.0)) {
        return Err(MeshError::InvalidInput(format!(
            "{} device times for {} devices, or a time that is negative or not finite",
            times.len(),
            n
        )));
    }
    if !(opts.relaxation > 0.0 && opts.relaxation <= 1.0) || !(opts.tolerance >= 0.0) {
        return Err(MeshError::InvalidInput("bad rebalance options".into()));
    }
    Ok(())
}

impl Partition {
    fn build(topo: &Topology, n_devices: usize, splits: Vec<Vec<u32>>) -> Partition {
        let order: Vec<Vec<u32>> = (0..topo.num_levels())
            .map(|l| topo.curve_order(l))
            .collect();
        let mut part = Partition {
            n_devices,
            order,
            splits,
            owner: vec![0u8; topo.num_patches()],
        };
        for l in 0..part.order.len() {
            part.paint(l, 0, part.order[l].len());
        }
        part
    }

    /// Rewrites the owners of curve positions `from..to` of a level from the split points.
    fn paint(&mut self, level: usize, from: usize, to: usize) {
        let splits = &self.splits[level];
        let mut d = splits[1..]
            .partition_point(|&s| s as usize <= from)
            .min(self.n_devices - 1);
        for pos in from..to {
            while d + 1 < self.n_devices && pos >= splits[d + 1] as usize {
                d += 1;
            }
            self.owner[self.order[level][pos] as usize] = d as u8;
        }
    }

    /// Everything on one device.
    pub fn single(topo: &Topology) -> Partition {
        let splits = (0..topo.num_levels())
            .map(|l| vec![0, topo.level_range(l).len() as u32])
            .collect();
        Partition::build(topo, 1, splits)
    }

    /// Cuts the curve of every level so that device `d` gets the fraction `shares[d]` of the
    /// level's weight (shares are normalised). `weights` holds one weight per patch (global
    /// index); `None` weighs every patch equally.
    pub fn by_shares(
        topo: &Topology,
        shares: &[f64],
        weights: Option<&[f32]>,
    ) -> Result<Partition, MeshError> {
        let n = shares.len();
        if n == 0 || n > MAX_DEVICES {
            return Err(MeshError::InvalidInput(format!(
                "{n} devices (1..={MAX_DEVICES} allowed)"
            )));
        }
        let total: f64 = shares.iter().sum();
        if shares.iter().any(|s| !(s.is_finite() && *s >= 0.0)) || !(total > 0.0) {
            return Err(MeshError::InvalidInput(format!(
                "bad device shares {shares:?}"
            )));
        }
        if let Some(w) = weights
            && (w.len() != topo.num_patches() || w.iter().any(|v| !(v.is_finite() && *v >= 0.0)))
        {
            return Err(MeshError::InvalidInput(
                "weights must hold one finite, non-negative value per patch".into(),
            ));
        }
        let mut cum = Vec::with_capacity(n + 1);
        let mut acc = 0.0;
        cum.push(0.0);
        for s in shares {
            acc += s / total;
            cum.push(acc);
        }
        let mut splits = Vec::with_capacity(topo.num_levels());
        for l in 0..topo.num_levels() {
            let order = topo.curve_order(l);
            let len = order.len();
            let mut sp = vec![0u32; n + 1];
            sp[n] = len as u32;
            match weights {
                None => {
                    for d in 1..n {
                        sp[d] = ((cum[d] * len as f64).round() as u32).min(len as u32);
                    }
                }
                Some(w) => {
                    let level_weight: f64 = order.iter().map(|&p| w[p as usize] as f64).sum();
                    let mut prefix = 0.0;
                    let mut pos = 0usize;
                    for d in 1..n {
                        let want = cum[d] * level_weight;
                        // Advance while taking the next patch brings the prefix closer.
                        while pos < len {
                            let next = prefix + w[order[pos] as usize] as f64;
                            if (next - want).abs() <= (prefix - want).abs() {
                                prefix = next;
                                pos += 1;
                            } else {
                                break;
                            }
                        }
                        sp[d] = pos as u32;
                    }
                }
            }
            for d in 1..=n {
                sp[d] = sp[d].max(sp[d - 1]);
            }
            splits.push(sp);
        }
        Ok(Partition::build(topo, n, splits))
    }

    /// Takes explicit split positions: per level `n_devices + 1` non-decreasing curve positions
    /// from 0 to the number of patches of the level.
    pub fn from_splits(
        topo: &Topology,
        n_devices: usize,
        splits: &[Vec<u32>],
    ) -> Result<Partition, MeshError> {
        if n_devices == 0 || n_devices > MAX_DEVICES || splits.len() != topo.num_levels() {
            return Err(MeshError::InvalidInput(format!(
                "{} split lists for {} levels and {} devices",
                splits.len(),
                topo.num_levels(),
                n_devices
            )));
        }
        for (l, sp) in splits.iter().enumerate() {
            let len = topo.level_range(l).len() as u32;
            let ok = sp.len() == n_devices + 1
                && sp[0] == 0
                && sp[n_devices] == len
                && sp.windows(2).all(|w| w[0] <= w[1]);
            if !ok {
                return Err(MeshError::InvalidInput(format!(
                    "level {l}: split positions {sp:?} do not cut 0..{len} into {n_devices} runs"
                )));
            }
        }
        Ok(Partition::build(topo, n_devices, splits.to_vec()))
    }

    /// The partition of a new topology that keeps the split points of this one at the same place
    /// on the curve, so that patches that survive a regrid keep their owner. Levels that did not
    /// exist before take the split points of the finest old level.
    pub fn carry_over(&self, old: &Topology, new: &Topology) -> Partition {
        let n = self.n_devices;
        let old_levels = self.order.len();
        let mut splits = Vec::with_capacity(new.num_levels());
        let mut order = Vec::with_capacity(new.num_levels());
        for l in 0..new.num_levels() {
            let src = l.min(old_levels - 1);
            let shift = 3 * (l - src) as u32;
            let curve = new.curve_order(l);
            let mut sp = vec![0u32; n + 1];
            sp[n] = curve.len() as u32;
            for d in 1..n {
                let at = self.splits[src][d] as usize;
                sp[d] = match self.order[src].get(at) {
                    Some(&p) => {
                        let key = old.morton()[p as usize] << shift;
                        curve.partition_point(|&q| new.morton()[q as usize] < key) as u32
                    }
                    None => curve.len() as u32,
                };
            }
            for d in 1..=n {
                sp[d] = sp[d].max(sp[d - 1]);
            }
            splits.push(sp);
            order.push(curve);
        }
        let mut part = Partition {
            n_devices: n,
            order,
            splits,
            owner: vec![0u8; new.num_patches()],
        };
        for l in 0..part.order.len() {
            part.paint(l, 0, part.order[l].len());
        }
        part
    }

    pub fn num_devices(&self) -> usize {
        self.n_devices
    }

    pub fn num_levels(&self) -> usize {
        self.order.len()
    }

    /// Patches of a level (all roles) in curve order, as global patch indices.
    pub fn curve(&self, level: usize) -> &[u32] {
        &self.order[level]
    }

    /// Split positions of a level: device `d` owns curve positions `splits[d]..splits[d + 1]`.
    pub fn splits(&self, level: usize) -> &[u32] {
        &self.splits[level]
    }

    /// The split point of a level between device 0 and device 1.
    pub fn split_point(&self, level: usize) -> u32 {
        self.splits[level][1.min(self.n_devices)]
    }

    /// Owner of a patch.
    #[inline]
    pub fn owner(&self, patch: u32) -> u8 {
        self.owner[patch as usize]
    }

    /// Owner of every patch, indexed by global patch index.
    pub fn owners(&self) -> &[u8] {
        &self.owner
    }

    /// Patches of a level owned by a device, in curve order.
    pub fn device_patches(&self, level: usize, device: usize) -> &[u32] {
        let sp = &self.splits[level];
        &self.order[level][sp[device] as usize..sp[device + 1] as usize]
    }

    /// The patches of one role that a device owns on a level: a contiguous index range.
    pub fn device_role_range(
        &self,
        topo: &Topology,
        level: usize,
        device: usize,
        role: Role,
    ) -> Range<u32> {
        let sp = &self.splits[level];
        let order = &self.order[level];
        let key_at = |pos: u32| -> u64 {
            order
                .get(pos as usize)
                .map_or(u64::MAX, |&p| topo.morton()[p as usize])
        };
        let rr = topo.role_range(level, role);
        let keys = &topo.morton()[rr.start as usize..rr.end as usize];
        let (lo, hi) = (key_at(sp[device]), key_at(sp[device + 1]));
        let start = rr.start + keys.partition_point(|&k| k < lo) as u32;
        let end = rr.start + keys.partition_point(|&k| k < hi) as u32;
        start..end.max(start)
    }

    /// Patch counts by role for every device, over all levels.
    pub fn device_counts(&self, topo: &Topology) -> Vec<Counts> {
        let mut out = vec![Counts::default(); self.n_devices];
        for l in 0..self.order.len() {
            for d in 0..self.n_devices {
                out[d].real += self.device_role_range(topo, l, d, Role::Real).len() as u64;
                out[d].ghost += self.device_role_range(topo, l, d, Role::Ghost).len() as u64;
                out[d].covered += self.device_role_range(topo, l, d, Role::Covered).len() as u64;
            }
        }
        out
    }

    /// Work of each device per step of level 0: a patch of level `l` is advanced `2^l` times.
    pub fn work(&self) -> Vec<f64> {
        let mut w = vec![0.0f64; self.n_devices];
        for (l, sp) in self.splits.iter().enumerate() {
            let per_patch = (1u64 << l.min(62)) as f64;
            for d in 0..self.n_devices {
                w[d] += per_patch * (sp[d + 1] - sp[d]) as f64;
            }
        }
        w
    }

    /// Border patches of a level and the neighbour slots that cross a device boundary.
    pub fn halo(&self, topo: &Topology, level: usize) -> Halo {
        let mut halo = Halo {
            level,
            device_start: Vec::with_capacity(self.n_devices + 1),
            patch: Vec::new(),
            slots: Vec::new(),
        };
        for d in 0..self.n_devices {
            halo.device_start.push(halo.patch.len() as u32);
            if self.n_devices == 1 {
                continue;
            }
            for &p in self.device_patches(level, d) {
                let mut mask = 0u32;
                for (s, &q) in topo.nbr_of(p).iter().enumerate() {
                    if q >= 0 && s != NBR_SELF && self.owner[q as usize] != d as u8 {
                        mask |= 1 << s;
                    }
                }
                if mask != 0 {
                    halo.patch.push(p);
                    halo.slots.push(mask);
                }
            }
        }
        halo.device_start.push(halo.patch.len() as u32);
        halo
    }

    /// Ghost reconstruction and restriction inputs of a level that live on another device than
    /// the patch they feed.
    pub fn cross_level(&self, topo: &Topology, level: usize) -> CrossLevel {
        let mut out = CrossLevel::default();
        if self.n_devices == 1 {
            return out;
        }
        let ghosts = topo.ghost_range(level);
        for (i, &src) in topo.ghost_src(level).iter().enumerate() {
            let g = ghosts.start + i as u32;
            let me = self.owner[g as usize];
            for &q in topo.nbr_of(src as u32) {
                if q >= 0 && self.owner[q as usize] != me {
                    out.ghost_needs.push([g, q as u32]);
                }
            }
        }
        let covered = topo.covered_range(level);
        let (groups, _) = topo.covered_children(level).as_chunks::<CHILDREN>();
        for (i, ch) in groups.iter().enumerate() {
            let c = covered.start + i as u32;
            let me = self.owner[c as usize];
            for &q in ch {
                // an absent child (-1, `Topology::covered_children`) is no input
                if q >= 0 && self.owner[q as usize] != me {
                    out.covered_needs.push([c, q as u32]);
                }
            }
        }
        out
    }

    /// Moves the split point between device `boundary - 1` and device `boundary` of one level by
    /// `k` curve positions and returns the patches that change owner. Positive `k` gives the
    /// next `k` patches of the curve to device `boundary - 1`, negative `k` gives the last `-k`
    /// patches of device `boundary - 1` to device `boundary`. The move stops at the
    /// neighbouring split points, so fewer than `|k|` patches may move.
    pub fn shift_split(&mut self, level: usize, boundary: usize, k: i64) -> Migration {
        assert!(
            boundary >= 1 && boundary < self.n_devices,
            "no such split point"
        );
        let sp = &mut self.splits[level];
        let old = sp[boundary] as i64;
        let new = (old + k).clamp(sp[boundary - 1] as i64, sp[boundary + 1] as i64);
        sp[boundary] = new as u32;
        let (from, to, range) = if new >= old {
            (
                boundary as u8,
                boundary as u8 - 1,
                old as usize..new as usize,
            )
        } else {
            (
                boundary as u8 - 1,
                boundary as u8,
                new as usize..old as usize,
            )
        };
        let patches = self.order[level][range].to_vec();
        for &p in &patches {
            self.owner[p as usize] = to;
        }
        Migration {
            level,
            from,
            to,
            patches,
        }
    }

    /// [`Partition::shift_split`] for the single split point of a two-device partition.
    pub fn move_split(&mut self, level: usize, k: i64) -> Migration {
        self.shift_split(level, 1, k)
    }

    /// Patches whose owner differs between this partition and `other` of the same topology,
    /// grouped into runs with one source and one destination device.
    pub fn diff(&self, other: &Partition) -> Vec<Migration> {
        assert_eq!(
            self.order, other.order,
            "partitions of different topologies"
        );
        let mut out = Vec::new();
        for (l, order) in self.order.iter().enumerate() {
            let mut start = 0usize;
            while start < order.len() {
                let from = self.owner[order[start] as usize];
                let to = other.owner[order[start] as usize];
                let mut end = start + 1;
                while end < order.len()
                    && self.owner[order[end] as usize] == from
                    && other.owner[order[end] as usize] == to
                {
                    end += 1;
                }
                if from != to {
                    out.push(Migration {
                        level: l,
                        from,
                        to,
                        patches: order[start..end].to_vec(),
                    });
                }
                start = end;
            }
        }
        out
    }

    /// Sets the split points of one level to the given shares of its patches, each split point
    /// moved by at most `max_shift` positions.
    fn retarget(&mut self, level: usize, shares: &[f64], max_shift: Option<u32>) {
        let n = self.n_devices;
        let len = self.order[level].len();
        let total: f64 = shares.iter().sum();
        let sp = &mut self.splits[level];
        let mut acc = 0.0;
        for d in 1..n {
            acc += shares[d - 1];
            let mut want = ((acc / total * len as f64).round() as u32).min(len as u32);
            if let Some(m) = max_shift {
                want = want.clamp(sp[d].saturating_sub(m), sp[d].saturating_add(m));
            }
            sp[d] = want;
        }
        for d in 1..=n {
            sp[d] = sp[d].max(sp[d - 1]);
        }
        self.paint(level, 0, len);
    }

    /// Runs of curve positions of one level whose owner differs between two split lists.
    fn moves_between(&self, level: usize, old: &[u32], new: &[u32]) -> Vec<Migration> {
        let mut cuts: Vec<u32> = old.iter().chain(new).copied().collect();
        cuts.sort_unstable();
        cuts.dedup();
        let owner_at = |sp: &[u32], pos: u32| sp[1..].partition_point(|&s| s <= pos) as u8;
        let mut out = Vec::new();
        for w in cuts.windows(2) {
            let (from, to) = (owner_at(old, w[0]), owner_at(new, w[0]));
            if from != to {
                let patches = self.order[level][w[0] as usize..w[1] as usize].to_vec();
                out.push(Migration {
                    level,
                    from,
                    to,
                    patches,
                });
            }
        }
        out
    }

    fn check_capacity(&self, capacity_patches: &[u64]) -> Result<(), MeshError> {
        let total: u64 = self.order.iter().map(|o| o.len() as u64).sum();
        let room = capacity_patches
            .iter()
            .fold(0u64, |a, &c| a.saturating_add(c));
        if capacity_patches.len() != self.n_devices || room < total {
            return Err(MeshError::InvalidInput(format!(
                "device capacities {capacity_patches:?} cannot hold {total} patches on {} devices",
                self.n_devices
            )));
        }
        Ok(())
    }

    /// Patches a device owns over all levels.
    fn held(&self, device: usize) -> u64 {
        self.splits
            .iter()
            .map(|sp| (sp[device + 1] - sp[device]) as u64)
            .sum()
    }

    /// Hands the patches a device owns beyond its capacity to a neighbouring device, coarsest
    /// level first. Only the split points move; the owners are repainted by the caller.
    fn push_excess(&mut self, device: usize, to: usize, capacity_patches: &[u64]) {
        let mut excess = self.held(device).saturating_sub(capacity_patches[device]);
        for sp in self.splits.iter_mut() {
            if excess == 0 {
                break;
            }
            let give = excess.min((sp[device + 1] - sp[device]) as u64) as u32;
            if to > device {
                sp[device + 1] -= give;
            } else {
                sp[device] += give;
            }
            excess -= give as u64;
        }
    }

    /// Moves patches off every device that owns more than `capacity_patches[d]` patches over
    /// all levels and returns the patches that changed owner. The coarsest levels give way
    /// first: they take the fewest steps, so running them on another device costs least.
    pub fn fit_capacity(&mut self, capacity_patches: &[u64]) -> Result<Vec<Migration>, MeshError> {
        self.check_capacity(capacity_patches)?;
        let n = self.n_devices;
        let old = self.splits.clone();
        // One sweep up and one sweep down the device list reach every device with room: after
        // the first, only the last device can be above its capacity.
        for d in 0..n - 1 {
            self.push_excess(d, d + 1, capacity_patches);
        }
        for d in (1..n).rev() {
            self.push_excess(d, d - 1, capacity_patches);
        }
        let mut out = Vec::new();
        for l in 0..old.len() {
            if self.splits[l] != old[l] {
                let new = self.splits[l].clone();
                out.extend(self.moves_between(l, &old[l], &new));
                self.paint(l, 0, self.order[l].len());
            }
        }
        Ok(out)
    }

    /// Moves the split points of every level so that devices finish together, given the time
    /// each device needed for the same stretch of simulation (`times[d]`, any unit).
    ///
    /// The speed of a device is its current work ([`Partition::work`]) divided by its time; a
    /// device without work or without a time takes the mean speed of the others. Every level is
    /// cut at the same shares, in proportion to the speeds, and then the capacities are
    /// enforced ([`Partition::fit_capacity`]). Use [`Partition::rebalance_level`] when times
    /// are measured per level.
    pub fn rebalance(
        &mut self,
        times: &[f64],
        opts: &RebalanceOptions,
    ) -> Result<Rebalance, MeshError> {
        let n = self.n_devices;
        check_rebalance_input(times, n, opts)?;
        if let Some(cap) = &opts.capacity_patches {
            self.check_capacity(cap)?;
        }
        let work = self.work();
        let total_work: f64 = work.iter().sum();
        let speeds = deduce_speeds(&work, times);
        let imbalance = spread(times);
        let old = self.splits.clone();
        if n > 1 && total_work > 0.0 && imbalance > opts.tolerance {
            let speed_sum: f64 = speeds.iter().sum();
            let shares: Vec<f64> = (0..n)
                .map(|d| {
                    let current = work[d] / total_work;
                    current + opts.relaxation * (speeds[d] / speed_sum - current)
                })
                .collect();
            for l in 0..self.order.len() {
                self.retarget(l, &shares, opts.max_shift);
            }
        }
        if let Some(cap) = &opts.capacity_patches {
            self.fit_capacity(cap)?;
        }
        let mut migrations = Vec::new();
        for l in 0..old.len() {
            if self.splits[l] != old[l] {
                migrations.extend(self.moves_between(l, &old[l], &self.splits[l]));
            }
        }
        let moved = migrations.iter().map(|m| m.patches.len()).sum();
        let new_work = self.work();
        let predicted: Vec<f64> = (0..n).map(|d| new_work[d] / speeds[d]).collect();
        Ok(Rebalance {
            migrations,
            imbalance,
            predicted_imbalance: spread(&predicted),
            speeds,
            shares: new_work
                .iter()
                .map(|w| w / total_work.max(f64::MIN_POSITIVE))
                .collect(),
            moved,
        })
    }

    /// Moves the split points of one level so that the devices need the same time for a step of
    /// that level, given the time each device needed for it (`times[d]`, any unit). This is the
    /// optimum of `sum over levels of 2^l * max over devices of time`, level by level.
    ///
    /// Speeds are patches of the level per unit time; `speeds` and `shares` of the result refer
    /// to this level. Capacities are not looked at: call [`Partition::fit_capacity`] after the
    /// levels have been rebalanced.
    pub fn rebalance_level(
        &mut self,
        level: usize,
        times: &[f64],
        opts: &RebalanceOptions,
    ) -> Result<Rebalance, MeshError> {
        let n = self.n_devices;
        check_rebalance_input(times, n, opts)?;
        if level >= self.order.len() {
            return Err(MeshError::InvalidInput(format!("no level {level}")));
        }
        let old = self.splits[level].clone();
        let held: Vec<f64> = (0..n).map(|d| (old[d + 1] - old[d]) as f64).collect();
        let total: f64 = held.iter().sum();
        let speeds = deduce_speeds(&held, times);
        let imbalance = spread(times);
        if n > 1 && total > 0.0 && imbalance > opts.tolerance {
            let speed_sum: f64 = speeds.iter().sum();
            let shares: Vec<f64> = (0..n)
                .map(|d| {
                    let current = held[d] / total;
                    current + opts.relaxation * (speeds[d] / speed_sum - current)
                })
                .collect();
            self.retarget(level, &shares, opts.max_shift);
        }
        let new = &self.splits[level];
        let migrations = self.moves_between(level, &old, new);
        let moved = migrations.iter().map(|m| m.patches.len()).sum();
        let now: Vec<f64> = (0..n).map(|d| (new[d + 1] - new[d]) as f64).collect();
        let predicted: Vec<f64> = (0..n).map(|d| now[d] / speeds[d]).collect();
        Ok(Rebalance {
            migrations,
            imbalance,
            predicted_imbalance: spread(&predicted),
            speeds,
            shares: now
                .iter()
                .map(|w| w / total.max(f64::MIN_POSITIVE))
                .collect(),
            moved,
        })
    }

    /// Checks the partition against its topology: the curve of every level lists each patch of
    /// the level once in strictly increasing Morton order, owners follow the split points, and
    /// the border lists are symmetric.
    pub fn check(&self, topo: &Topology) -> Result<(), MeshError> {
        let fail = |s: String| Err(MeshError::Invariant(s));
        if self.order.len() != topo.num_levels() || self.owner.len() != topo.num_patches() {
            return fail("partition belongs to another topology".into());
        }
        for l in 0..self.order.len() {
            let order = &self.order[l];
            let r = topo.level_range(l);
            if order.len() != r.len() {
                return fail(format!(
                    "level {l}: curve has {} of {} patches",
                    order.len(),
                    r.len()
                ));
            }
            if order.iter().any(|p| !r.contains(p))
                || !order
                    .windows(2)
                    .all(|w| topo.morton()[w[0] as usize] < topo.morton()[w[1] as usize])
            {
                return fail(format!(
                    "level {l}: curve is not the Morton order of the level"
                ));
            }
            let sp = &self.splits[l];
            if sp.len() != self.n_devices + 1
                || sp[0] != 0
                || sp[self.n_devices] as usize != order.len()
                || !sp.windows(2).all(|w| w[0] <= w[1])
            {
                return fail(format!("level {l}: bad split positions {sp:?}"));
            }
            for d in 0..self.n_devices {
                for pos in sp[d]..sp[d + 1] {
                    if self.owner[order[pos as usize] as usize] != d as u8 {
                        return fail(format!(
                            "level {l}: owner of curve position {pos} is not {d}"
                        ));
                    }
                }
                for role in Role::ALL {
                    let rr = self.device_role_range(topo, l, d, role);
                    let n_role = self
                        .device_patches(l, d)
                        .iter()
                        .filter(|&&p| topo.role_range(l, role).contains(&p))
                        .count();
                    if rr.len() != n_role || rr.clone().any(|p| self.owner[p as usize] != d as u8) {
                        return fail(format!(
                            "level {l}, device {d}: {role:?} patches are not the contiguous range {rr:?}"
                        ));
                    }
                }
            }
            let halo = self.halo(topo, l);
            let mut border = vec![0u32; r.len()];
            for (&p, &m) in halo.patch.iter().zip(&halo.slots) {
                border[(p - r.start) as usize] = m;
            }
            for link in halo.links(topo, self) {
                if link.owner == link.neighbour_owner {
                    return fail(format!(
                        "level {l}: border link inside one device: {link:?}"
                    ));
                }
                let back = border[(link.neighbour - r.start) as usize];
                if (back >> opposite_slot(link.slot as usize)) & 1 != 1 {
                    return fail(format!(
                        "level {l}: border link without its mirror: {link:?}"
                    ));
                }
            }
        }
        Ok(())
    }
}
