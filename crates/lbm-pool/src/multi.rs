//! Several devices (`docs/spec/amr_pool.md` section 8): every device holds the whole node tree
//! (8.1) and keeps data slots only for the patches it needs (8.3). Ownership is a Morton key
//! cut per level and device boundary ([`Cuts`], 8.2), so any device can tell, for any device,
//! which patches it owns and needs. The exchange lists between two devices are built by both
//! alike from the tree (8.4): the sender and the receiver each turn the same node list into
//! their own slots.
//!
//! What a device does besides the one-device passes:
//!
//! * a regrid (8.6): after the decision, [`prepare_moves`] (the old tree's move sources get
//!   slots and the old kernel rows point at them), then `save_rows`, the transfer of the move
//!   sources from their owners ([`peer_list`] with [`NEED_MSRC`], [`SlotRows`]), and the rest
//!   of the regrid as on one device; [`derive`](crate::tree::derive) keeps slots for the
//!   needs of this device, the data move fills only owned patches, the finish releases the
//!   rest;
//! * a recut (8.7): [`prepare_recut`], the transfer of the patches that change owner
//!   ([`NEED_MIG`]), then [`finish_recut`].

use std::ffi::c_void;

use lbm_kernels::pool_ffi as ffi;
use lbm_kernels::pool_multi_ffi as mffi;
use lbm_kernels::{KernelError, check};

use crate::Split;
use crate::devbuf::DeviceBuf;
use crate::tree::{self, Derived, List, MapArgs, Pool, TreeExec};

pub use ffi::{
    LBM_POOL_MAX_DEVICES as MAX_DEVICES, LBM_POOL_NEED_CKID as NEED_CKID,
    LBM_POOL_NEED_GSRC as NEED_GSRC, LBM_POOL_NEED_HALO as NEED_HALO, LBM_POOL_NEED_MIG as NEED_MIG,
    LBM_POOL_NEED_MSRC as NEED_MSRC, LBM_POOL_NEED_OWN as NEED_OWN, LBM_POOL_NEED_RFX as NEED_RFX,
    LBM_POOL_NEED_STEP as NEED_STEP,
};

// ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
/// The top bit of a key the cuts of the own level order by ([`OwnSet::cut_key`]); the Morton
/// keys of a tree stay below it.
pub const OWN_TOP: u64 = 1 << 63;

/// Keys of one level that the cuts of that level order apart from the others (C-D96): the
/// owner of a key of `level` is found from the key with [`OWN_TOP`] set for the keys of the set
/// (`top`) or for the others, so along the cuts of the level the set comes after (`top`) or
/// before the others, and the patch list of the level lists the two parts in that order
/// (`lbm_pool_tree_view::own_keys`). Every tree of a run gets the same set before its first
/// derive ([`crate::tree::TreeExec::set_own`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnSet {
    level: usize,
    top: bool,
    keys: std::sync::Arc<Vec<u64>>,
}

impl OwnSet {
    /// The set `keys` (increasing, below [`OWN_TOP`]) of level `level`.
    pub fn new(level: usize, top: bool, keys: Vec<u64>) -> Result<Self, KernelError> {
        if keys.windows(2).any(|w| w[0] >= w[1]) || keys.last().is_some_and(|&k| k >= OWN_TOP) {
            return Err(KernelError::invalid(format!(
                "OwnSet: the {} keys of level {level} do not increase below 2^63",
                keys.len()
            )));
        }
        Ok(OwnSet {
            level,
            top,
            keys: std::sync::Arc::new(keys),
        })
    }

    pub fn level(&self) -> usize {
        self.level
    }

    /// Whether the set comes after the other keys of its level.
    pub fn top(&self) -> bool {
        self.top
    }

    pub fn keys(&self) -> &[u64] {
        &self.keys
    }

    pub fn contains(&self, key: u64) -> bool {
        self.keys.binary_search(&key).is_ok()
    }

    /// The key the cuts of level `l` order the patch `key` by (`cut_key` of `lbm/pool_tree.h`).
    pub fn cut_key(&self, l: usize, key: u64) -> u64 {
        if l != self.level || self.contains(key) != self.top { key } else { key | OWN_TOP }
    }
}
// ==================== own set of a level: end

/// The cuts of several devices (`amr_pool.md` 8.2): per level, `n_devices - 1` non-decreasing
/// Morton keys. Device `d` owns the patches of the level whose key `k` has exactly `d` cuts at
/// or below it. `u64::MAX` is "the end". Levels past the last one take its cuts shifted by 3
/// bits a level. With an [`OwnSet`] the cuts of its level order the keys of
/// [`OwnSet::cut_key`] (C-D96).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cuts {
    n_devices: u32,
    keys: Vec<Vec<u64>>,
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    own: Option<OwnSet>,
    // ==================== own set of a level: end
}

impl Cuts {
    /// One device.
    pub fn single() -> Self {
        Cuts {
            n_devices: 1,
            keys: Vec::new(),
            own: None,
        }
    }

    /// `keys[l]` holds the `n_devices - 1` cuts of level `l`.
    pub fn new(n_devices: u32, keys: Vec<Vec<u64>>) -> Result<Self, KernelError> {
        if n_devices == 0 || n_devices > MAX_DEVICES {
            return Err(KernelError::invalid(format!(
                "Cuts: {n_devices} devices (1..={MAX_DEVICES})"
            )));
        }
        if n_devices == 1 {
            return Ok(Cuts::single());
        }
        if keys.is_empty() {
            return Err(KernelError::invalid("Cuts: several devices need cuts on level 0"));
        }
        for (l, k) in keys.iter().enumerate() {
            if k.len() != n_devices as usize - 1 || k.windows(2).any(|w| w[0] > w[1]) {
                return Err(KernelError::invalid(format!(
                    "Cuts: level {l} has cuts {k:?}, not {} non-decreasing keys",
                    n_devices - 1
                )));
            }
        }
        Ok(Cuts {
            n_devices,
            keys,
            own: None,
        })
    }

    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    /// These cuts with the own set `own`, whose level's cuts order the keys of
    /// [`OwnSet::cut_key`]. One device keeps none.
    pub fn with_own(mut self, own: Option<OwnSet>) -> Self {
        if self.n_devices > 1 {
            self.own = own;
        }
        self
    }

    pub fn own(&self) -> Option<&OwnSet> {
        self.own.as_ref()
    }
    // ==================== own set of a level: end

    /// The cuts at curve positions (`lbm_mesh::Partition::splits`): `curves[l]` holds the
    /// Morton keys of all patches of level `l` (every role) in increasing order, `splits[l]`
    /// the `n_devices + 1` positions. The cut of a boundary is the key at its position, the end
    /// when the position is past the curve. Levels from `curves.len()` up to `levels - 1`
    /// take the last level's cuts shifted by 3 bits a level.
    pub fn from_positions(curves: &[Vec<u64>], splits: &[Vec<u32>], levels: usize) -> Result<Self, KernelError> {
        if curves.is_empty() || splits.len() != curves.len() {
            return Err(KernelError::invalid(format!(
                "Cuts::from_positions: {} curves and {} split lists",
                curves.len(),
                splits.len()
            )));
        }
        let n = splits[0].len().saturating_sub(1);
        let mut keys: Vec<Vec<u64>> = Vec::new();
        for (curve, sp) in curves.iter().zip(splits) {
            if sp.len() != n + 1 {
                return Err(KernelError::invalid("Cuts::from_positions: split lists of different lengths"));
            }
            keys.push(
                (1..n)
                    .map(|d| curve.get(sp[d] as usize).copied().unwrap_or(u64::MAX))
                    .collect(),
            );
        }
        let last = keys.last().cloned().unwrap_or_default();
        for l in curves.len()..levels {
            let shift = 3 * (l + 1 - curves.len()) as u32;
            keys.push(last.iter().map(|&c| shifted(c, shift)).collect());
        }
        Cuts::new(n as u32, keys)
    }

    pub fn n_devices(&self) -> u32 {
        self.n_devices
    }

    /// Levels with cuts of their own.
    pub fn levels(&self) -> usize {
        self.keys.len()
    }

    pub fn level(&self, l: usize) -> &[u64] {
        &self.keys[l]
    }

    /// Replaces the cuts of level `l` (a recut, 8.7).
    pub fn set_level(&mut self, l: usize, keys: Vec<u64>) -> Result<(), KernelError> {
        let mut all = self.keys.clone();
        if l >= all.len() {
            return Err(KernelError::invalid(format!("Cuts::set_level: no level {l}")));
        }
        all[l] = keys;
        *self = Cuts::new(self.n_devices, all)?.with_own(self.own.clone());
        Ok(())
    }

    /// Cut `k` of level `l` (`cut_at` of `lbm/pool_tree.h`).
    pub fn cut(&self, l: usize, k: usize) -> u64 {
        let src = l.min(self.keys.len() - 1);
        shifted(self.keys[src][k], 3 * (l - src) as u32)
    }

    /// The owner of the patch of level `l` with Morton code `key` (`owner_by`).
    pub fn owner(&self, l: usize, key: u64) -> u32 {
        if self.n_devices <= 1 || self.keys.is_empty() {
            return 0;
        }
        let key = self.own.as_ref().map_or(key, |o| o.cut_key(l, key));
        (0..self.n_devices as usize - 1)
            .filter(|&k| self.cut(l, k) <= key)
            .count() as u32
    }

    /// All cuts, level after level (the layout of `lbm_pool_tree_view::cuts`).
    pub fn flat(&self) -> Vec<u64> {
        self.keys.iter().flatten().copied().collect()
    }
}

fn shifted(c: u64, shift: u32) -> u64 {
    if shift == 0 || c == u64::MAX {
        c
    } else if shift >= 64 || c > (u64::MAX >> shift) {
        u64::MAX
    } else {
        c << shift
    }
}

/// Which device a tree is and how the devices share the patches (8.2). `old` holds the cuts
/// before a recut while its patches move (8.7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub device: u32,
    pub cuts: Cuts,
    pub old: Option<Cuts>,
}

impl Placement {
    /// The only device.
    pub fn single() -> Self {
        Placement {
            device: 0,
            cuts: Cuts::single(),
            old: None,
        }
    }

    /// Device `device` of the cuts.
    pub fn new(device: u32, cuts: Cuts) -> Result<Self, KernelError> {
        let p = Placement {
            device,
            cuts,
            old: None,
        };
        p.check()?;
        Ok(p)
    }

    pub fn check(&self) -> Result<(), KernelError> {
        if self.device >= self.cuts.n_devices() {
            return Err(KernelError::invalid(format!(
                "Placement: device {} of {}",
                self.device,
                self.cuts.n_devices()
            )));
        }
        if let Some(o) = &self.old
            && (o.n_devices() != self.cuts.n_devices() || o.levels() != self.cuts.levels())
        {
            return Err(KernelError::invalid(
                "Placement: the old cuts have other devices or levels than the new ones",
            ));
        }
        // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
        // a tree has one own set (the order of its patch list): the old cuts use it too
        if let Some(o) = &self.old
            && o.own() != self.cuts.own()
        {
            return Err(KernelError::invalid("Placement: the old cuts have another own set than the new ones"));
        }
        // ==================== own set of a level: end
        Ok(())
    }

    /// The cuts and the old cuts in the layout of `lbm_pool_tree_view` (empty for one device).
    pub(crate) fn flat(&self) -> (Vec<u64>, Vec<u64>) {
        (self.cuts.flat(), self.old.as_ref().map(Cuts::flat).unwrap_or_default())
    }
}

// ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
/// Whether the placement `p` fits a tree whose own set is `own`: the cuts of several devices
/// order the patch list as the tree lists it, so they carry the tree's set.
pub fn check_own(p: &Placement, own: Option<&OwnSet>) -> Result<(), KernelError> {
    if p.cuts.n_devices() > 1 && p.cuts.own() != own {
        return Err(KernelError::invalid(format!(
            "Placement: cuts with {} own set on a tree with {}",
            if p.cuts.own().is_some() { "an" } else { "no" },
            if own.is_some() { "one" } else { "none" }
        )));
    }
    Ok(())
}
// ==================== own set of a level: end

/// The patches of each role that `device` owns, per level: `[[begin, end); 3]` in the patch
/// list (real, ghost, covered), contiguous because the roles are in the order of the cut keys:
/// Morton order (8.3), on the level of an own set its two parts in turn (14.64, C-D96).
pub fn owned_ranges<E: TreeExec>(
    ex: &mut E,
    derived: &Derived,
    device: u32,
) -> Result<Vec<[[u64; 2]; 3]>, KernelError> {
    let mut out = Vec::with_capacity(derived.ranges.len());
    for r in &derived.ranges {
        let mut lv = [[0u64; 2]; 3];
        for (j, span) in lv.iter_mut().enumerate() {
            let (b, n) = (r[j], r[j + 1] - r[j]);
            let below = |ex: &mut E, d: u32| {
                let args = MapArgs {
                    target: d,
                    ..MapArgs::default()
                };
                ex.map(ffi::LBM_POOL_MAP_OWNER_BELOW, List::Patches, b, n, &args)
            };
            *span = [b + below(ex, device)?, b + below(ex, device + 1)?];
        }
        out.push(lv);
    }
    Ok(out)
}

/// One exchange list (8.4): the patches whose (old) owner is `from` and that `to` needs for a
/// reason in `mask`, in patch-list order, which is the same on every device, and this
/// device's slot of each. The sender and the receiver call it alike, the receiver after the
/// slots of the reason were assigned ([`prepare_moves`], [`prepare_recut`]); one gathers from
/// its slots, the other scatters into its own. A patch of the list without a slot here is an
/// error.
pub fn peer_list<E: TreeExec>(
    ex: &mut E,
    n_patches: u64,
    from: u32,
    to: u32,
    mask: u8,
) -> Result<(Vec<u64>, Vec<u64>), KernelError> {
    let args = MapArgs {
        target: to,
        from,
        need_mask: mask,
        ..MapArgs::default()
    };
    ex.map(ffi::LBM_POOL_MAP_PEER, List::Patches, 0, n_patches, &args)?;
    let n = ex.select(ffi::LBM_POOL_SEL_PEER, List::Patches, 0, n_patches, List::Scratch, 0)?;
    let nodes = ex.get_list(List::Scratch, 0, n)?;
    let args = MapArgs {
        out: Some(List::Values),
        ..MapArgs::default()
    };
    let missing = ex.map(ffi::LBM_POOL_MAP_SLOT_OF, List::Scratch, 0, n, &args)?;
    if missing > 0 {
        return Err(KernelError::invalid(format!(
            "peer_list {from} -> {to}: {missing} patches of the list have no slot on this device"
        )));
    }
    let slots = ex.get_list(List::Values, 0, n)?;
    Ok((nodes, slots))
}

/// The need bits this device keeps for every patch of the patch list (host copy, aligned
/// with it): what [`derive`](crate::tree::derive) or the last of these passes set.
pub fn needs<E: TreeExec>(ex: &mut E, derived: &Derived) -> Result<Vec<u8>, KernelError> {
    let n = derived.n_patches();
    let patches = ex.get_list(List::Patches, 0, n)?;
    tree::needs_of(ex, &patches)
}

/// Step 4 of a regrid with several devices (8.6), after the decision and before `save_rows`:
/// the need bits of the old tree with the move sources ([`NEED_MSRC`]), slots for those this
/// device lacks, and the kernel tables rewritten so that the rows `save_rows` keeps point at
/// them.
pub fn prepare_moves<E: TreeExec>(ex: &mut E, derived: &Derived) -> Result<(), KernelError> {
    let n = derived.n_patches();
    tree::set_needs(ex, n, NEED_STEP | NEED_MSRC)?;
    tree::assign_slots(ex, n)?;
    tree::write_tables(ex, &derived.ranges, "prepare_moves")?;
    Ok(())
}

/// Step 2 of a recut (8.7): the placement holds the new cuts and the old ones. The need bits
/// under the new cuts with the patches that change owner to this device ([`NEED_MIG`]), and
/// slots for those it lacks.
pub fn prepare_recut<E: TreeExec>(ex: &mut E, derived: &Derived) -> Result<(), KernelError> {
    if ex.placement().old.is_none() {
        return Err(KernelError::invalid("prepare_recut: the placement holds no old cuts"));
    }
    let n = derived.n_patches();
    tree::set_needs(ex, n, NEED_STEP | NEED_MIG)?;
    tree::assign_slots(ex, n)?;
    Ok(())
}

/// Step 4 of a recut (8.7), after the transfer and with the old cuts dropped from the
/// placement: the need bits, the kernel tables, and the release of the slots no longer
/// needed. Returns the released slots.
pub fn finish_recut<E: TreeExec>(ex: &mut E, derived: &Derived) -> Result<u64, KernelError> {
    if ex.placement().old.is_some() {
        return Err(KernelError::invalid("finish_recut: drop the old cuts first"));
    }
    tree::set_needs(ex, derived.n_patches(), NEED_STEP)?;
    tree::write_tables(ex, &derived.ranges, "finish_recut")?;
    release_unheld(ex)
}

/// Releases the slots of nodes that no longer hold a patch this device keeps.
fn release_unheld<E: TreeExec>(ex: &mut E) -> Result<u64, KernelError> {
    let used = ex.hwm(Pool::Groups)? * tree::CHILDREN;
    let dropped = ex.select(ffi::LBM_POOL_SEL_SLOT_DROP, List::Nodes, 0, used, List::Scratch, 0)?;
    let args = MapArgs {
        out: Some(List::Values),
        ..MapArgs::default()
    };
    ex.map(ffi::LBM_POOL_MAP_DATA_DROP, List::Scratch, 0, dropped, &args)?;
    ex.release(Pool::Slots, List::Values, 0, dropped)?;
    Ok(dropped)
}

// ==================== rehearsal: begin (amr_pool.md 14.39, C-D52)

/// What a rehearsal found: the most data slots in use at once during its rounds, and the mark
/// of the group pool after them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rehearsal {
    pub peak: u64,
    pub groups: u64,
    /// `false` when a round did not fit a trial pool of fixed size: the rounds after it did
    /// not run and the peak is at least `peak` (the pool and what the round lacked).
    pub exact: bool,
}

/// The data slots in use on `ex`.
fn slots_in_use<E: TreeExec>(ex: &mut E) -> Result<u64, KernelError> {
    Ok(ex.live(Pool::Slots)?.iter().filter(|&&b| b != 0).count() as u64)
}

/// The result of the rounds `rounds` of a rehearsal on `trial`: their peak, or the least it
/// can be when a round found the fixed pool of `trial` full.
fn rehearsed<E: TreeExec>(trial: &mut E, rounds: Result<u64, KernelError>) -> Result<Rehearsal, KernelError> {
    let groups = trial.hwm(Pool::Groups)?;
    match rounds {
        Ok(peak) => Ok(Rehearsal { peak, groups, exact: true }),
        Err(e) => match tree::pool_full(&e) {
            Some(short) => Ok(Rehearsal {
                peak: trial.capacity(Pool::Slots)? + short,
                groups,
                exact: false,
            }),
            None => Err(e),
        },
    }
}

/// Rehearses on `trial` the slot rounds of the regrid that the marks on `main` ask for (the
/// decision is made, nothing else is): with `to`, first the recut from the placement's cuts to
/// `to` (8.7), then the move sources (8.6 step 4), the change and the derive. `trial` becomes
/// a copy of the nodes of `main` with the state of its slot allocator; `main` is only read. A
/// round takes the free slots there are or fails, and the slots in use do not depend on which
/// slots they are (section 5), so the regrid passes on a pool of fixed size exactly when the
/// peak is within its capacity. A `trial` that grows (a new tree does) gives the exact peak
/// whatever it is; one of fixed size ([`TreeExec::fix_slots`], with the capacity of the pool
/// of `main`) never takes more memory than the pool and stops at the first round that does not
/// fit ([`Rehearsal::exact`]). `derived` is the last derive of `main`.
pub fn rehearse<E: crate::plan::PlanExec>(
    main: &mut E,
    trial: &mut E,
    tbox: &tree::TreeBox,
    derived: &Derived,
    to: Option<&Cuts>,
) -> Result<Rehearsal, KernelError> {
    trial.copy_nodes_from(main)?;
    let mark = main.hwm(Pool::Slots)?;
    let live = main.live(Pool::Slots)?;
    trial.grow(Pool::Slots, mark)?;
    trial.restore(Pool::Slots, &live[..(mark as usize).min(live.len())])?;
    let place = main.placement().clone();
    trial.set_placement(place.clone())?;
    let n = derived.n_patches();
    let rounds = (|| {
        let mut peak = slots_in_use(trial)?;
        if let Some(new) = to {
            trial.set_placement(Placement {
                device: place.device,
                cuts: new.clone(),
                old: Some(place.cuts.clone()),
            })?;
            tree::set_needs(trial, n, NEED_STEP | NEED_MIG)?;
            tree::assign_slots(trial, n)?;
            peak = peak.max(slots_in_use(trial)?);
            trial.set_placement(Placement::new(place.device, new.clone())?)?;
            tree::set_needs(trial, n, NEED_STEP)?;
            release_unheld(trial)?;
        }
        tree::set_needs(trial, n, NEED_STEP | NEED_MSRC)?;
        tree::assign_slots(trial, n)?;
        peak = peak.max(slots_in_use(trial)?);
        tree::restructure(trial)?;
        tree::derive_dry(trial, tbox)?;
        Ok(peak.max(slots_in_use(trial)?))
    })();
    rehearsed(trial, rounds)
}

/// The slots the first derive of `main` (loaded, not derived yet) takes as device
/// `place.device` of `place`, found on `trial` (which grows or is of fixed size as for
/// [`rehearse`]); `main` is only read.
pub fn rehearse_first<E: crate::plan::PlanExec>(
    main: &mut E,
    trial: &mut E,
    tbox: &tree::TreeBox,
    place: Placement,
) -> Result<Rehearsal, KernelError> {
    trial.copy_nodes_from(main)?;
    trial.restore(Pool::Slots, &[])?;
    trial.set_placement(place)?;
    let rounds = (|| {
        tree::derive_dry(trial, tbox)?;
        slots_in_use(trial)
    })();
    rehearsed(trial, rounds)
}

// ==================== rehearsal: end

// ==================== slot rows between devices (8.4)

/// Slot-indexed fields whose rows go between devices: every buffer's rows of the listed
/// slots, buffer after buffer, in a packed byte buffer (the same layout on the CPU and the
/// GPU).
pub trait SlotRows {
    fn gather(&mut self, slots: &[u64]) -> Result<Vec<u8>, KernelError>;
    fn scatter(&mut self, slots: &[u64], packed: &[u8]) -> Result<(), KernelError>;
}

/// One host buffer of `n_rows` rows of `row_bytes`.
pub(crate) struct HostRows {
    pub base: *mut c_void,
    pub row_bytes: u64,
    pub n_rows: u64,
}

/// One device buffer of `n_rows` rows of `row_bytes`.
pub(crate) struct DevRows {
    pub base: *mut c_void,
    pub row_bytes: u64,
    pub n_rows: u64,
}

pub(crate) fn packed_len(bufs: &[u64], n: usize) -> usize {
    bufs.iter().map(|&b| b as usize * n).sum()
}

/// Bytes of packed rows one thread of an exchange copies at least: a message of a few
/// megabytes is copied sooner than threads for it are started.
pub(crate) const EXCHANGE_GRAIN_BYTES: u64 = 4 << 20;

/// The split of the copy of `n` rows of `row_bytes` between a buffer and packed rows: at most
/// the threads of `split`, ranges of at least [`EXCHANGE_GRAIN_BYTES`].
fn rows_split(split: Split, row_bytes: u64) -> Split {
    Split {
        threads: split.threads,
        grain: (EXCHANGE_GRAIN_BYTES / row_bytes.max(1)).max(1),
    }
}

/// A pointer the ranges of one copy share: each range reads, or writes, the rows of its own
/// entries of the list.
#[derive(Clone, Copy)]
struct RowsPtr(*mut c_void);
// SAFETY: see the type; the copy ends before the buffers are used otherwise.
unsafe impl Send for RowsPtr {}
unsafe impl Sync for RowsPtr {}

/// The rows of `slots` of every buffer, packed; on the threads of `split`.
pub(crate) fn host_gather(
    bufs: &[HostRows],
    slots: &[u64],
    split: Split,
) -> Result<Vec<u8>, KernelError> {
    let n = slots.len();
    let len = packed_len(&bufs.iter().map(|b| b.row_bytes).collect::<Vec<_>>(), n);
    // not filled with zeros first: the copies below write every byte (n rows of every buffer)
    let mut out: Vec<u8> = crate::stage::take_bytes(len);
    let mut at = 0usize;
    for b in bufs {
        let base = RowsPtr(b.base);
        // SAFETY: `at` + n rows of this buffer end inside the capacity.
        let packed = RowsPtr(unsafe { out.as_mut_ptr().add(at) } as *mut c_void);
        let (row_bytes, n_rows) = (b.row_bytes, b.n_rows);
        crate::split::run(n as u64, rows_split(split, row_bytes), |_, begin, end| {
            let (base, packed) = (base, packed);
            // SAFETY: the base holds n_rows rows (checked by the element function per slot), the
            // packed part holds n rows from `at`; the ranges write the rows of their own
            // entries.
            check(unsafe {
                mffi::lbm_pool_cpu_gather_rows(
                    base.0,
                    row_bytes,
                    n_rows,
                    slots.as_ptr(),
                    begin,
                    end,
                    packed.0,
                )
            })
        })?;
        at += b.row_bytes as usize * n;
    }
    // SAFETY: every range of every buffer returned without an error, so all `len` bytes are
    // written.
    unsafe { out.set_len(len) };
    Ok(out)
}

/// Writes rows packed by [`host_gather`] into the slots `slots`, on the threads of `split`.
/// The slots are distinct, as the GPU's scatter needs them too: every row is written once.
pub(crate) fn host_scatter(
    bufs: &[HostRows],
    slots: &[u64],
    packed: &[u8],
    split: Split,
) -> Result<(), KernelError> {
    let n = slots.len();
    if packed.len() != packed_len(&bufs.iter().map(|b| b.row_bytes).collect::<Vec<_>>(), n) {
        return Err(KernelError::invalid(format!(
            "scatter: {} packed bytes for {n} rows",
            packed.len()
        )));
    }
    let mut at = 0usize;
    for b in bufs {
        let base = RowsPtr(b.base);
        // SAFETY: the length was checked above.
        let rows = RowsPtr(unsafe { packed.as_ptr().add(at) } as *mut c_void);
        let (row_bytes, n_rows) = (b.row_bytes, b.n_rows);
        crate::split::run(n as u64, rows_split(split, row_bytes), |_, begin, end| {
            let (base, rows) = (base, rows);
            // SAFETY: as in `host_gather`; the packed rows are only read.
            check(unsafe {
                mffi::lbm_pool_cpu_scatter_rows(
                    base.0,
                    row_bytes,
                    n_rows,
                    slots.as_ptr(),
                    begin,
                    end,
                    rows.0 as *const c_void,
                )
            })
        })?;
        at += b.row_bytes as usize * n;
    }
    Ok(())
}

pub(crate) fn dev_gather(device: i32, bufs: &[DevRows], slots: &[u64]) -> Result<Vec<u8>, KernelError> {
    let n = slots.len();
    let mut out = vec![0u8; packed_len(&bufs.iter().map(|b| b.row_bytes).collect::<Vec<_>>(), n)];
    if n == 0 {
        return Ok(out);
    }
    let d_slots = DeviceBuf::with(device, slots)?;
    let d_out = DeviceBuf::new(device, out.len())?;
    let mut at = 0usize;
    for b in bufs {
        // SAFETY: device buffers of this device; the packed part from `at` holds n rows.
        check(unsafe {
            mffi::lbm_pool_gpu_gather_rows(
                device,
                b.base,
                b.row_bytes,
                b.n_rows,
                d_slots.ptr() as *const u64,
                n as u64,
                (d_out.ptr() as *mut u8).add(at) as *mut c_void,
            )
        })?;
        at += b.row_bytes as usize * n;
    }
    d_out.read(&mut out)?;
    Ok(out)
}

// ==================== load movement: begin (amr_pool.md 14.40.7)
/// The rows of the slots `from` of every buffer into the rows of the slots `to`, entry by
/// entry, on the device (through a packed device buffer of one buffer's rows).
pub(crate) fn dev_copy(device: i32, bufs: &[DevRows], from: &[u64], to: &[u64]) -> Result<(), KernelError> {
    let n = from.len();
    if to.len() != n {
        return Err(KernelError::invalid(format!("copy: {n} rows into {}", to.len())));
    }
    if n == 0 {
        return Ok(());
    }
    let d_from = DeviceBuf::with(device, from)?;
    let d_to = DeviceBuf::with(device, to)?;
    for b in bufs {
        let d_rows = DeviceBuf::new(device, b.row_bytes as usize * n)?;
        // SAFETY: device buffers of this device; the packed buffer holds n rows.
        check(unsafe {
            mffi::lbm_pool_gpu_gather_rows(device, b.base, b.row_bytes, b.n_rows, d_from.ptr() as *const u64, n as u64, d_rows.ptr() as *mut c_void)
        })?;
        // SAFETY: as above.
        check(unsafe {
            mffi::lbm_pool_gpu_scatter_rows(device, b.base, b.row_bytes, b.n_rows, d_to.ptr() as *const u64, n as u64, d_rows.ptr() as *const c_void)
        })?;
    }
    Ok(())
}
// ==================== load movement: end

pub(crate) fn dev_scatter(device: i32, bufs: &[DevRows], slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
    let n = slots.len();
    if packed.len() != packed_len(&bufs.iter().map(|b| b.row_bytes).collect::<Vec<_>>(), n) {
        return Err(KernelError::invalid(format!(
            "scatter: {} packed bytes for {n} rows",
            packed.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let d_slots = DeviceBuf::with(device, slots)?;
    let d_in = DeviceBuf::with(device, packed)?;
    let mut at = 0usize;
    for b in bufs {
        // SAFETY: as in `dev_gather`.
        check(unsafe {
            mffi::lbm_pool_gpu_scatter_rows(
                device,
                b.base,
                b.row_bytes,
                b.n_rows,
                d_slots.ptr() as *const u64,
                n as u64,
                (d_in.ptr() as *const u8).add(at) as *const c_void,
            )
        })?;
        at += b.row_bytes as usize * n;
    }
    Ok(())
}

// ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
#[cfg(test)]
mod own_tests {
    use super::*;

    #[test]
    fn own_sets_are_increasing_keys_below_the_top_bit() {
        assert!(OwnSet::new(2, true, vec![3, 5, 9]).is_ok());
        assert!(OwnSet::new(2, true, vec![]).is_ok());
        assert!(OwnSet::new(2, true, vec![5, 3]).is_err());
        assert!(OwnSet::new(2, true, vec![3, 3]).is_err());
        assert!(OwnSet::new(2, false, vec![OWN_TOP]).is_err());
    }

    /// The owner of a key of the own level is found from its cut key: the set after the rest
    /// (`top`) or before it; the other levels by their keys.
    #[test]
    fn the_cuts_of_the_own_level_order_the_set_apart() {
        let set = |top| OwnSet::new(1, top, vec![2, 3, 9]).unwrap();
        // level 0 cut at 1, level 1: with `top` the rest below key 6 on device 0, all of the
        // set on device 1
        let cuts = Cuts::new(2, vec![vec![1], vec![6]]).unwrap().with_own(Some(set(true)));
        assert_eq!(cuts.own().map(OwnSet::top), Some(true));
        let of = |l: usize, keys: &[u64]| keys.iter().map(|&k| cuts.owner(l, k)).collect::<Vec<_>>();
        assert_eq!(of(0, &[0, 1, 2]), [0, 1, 1]);
        assert_eq!(of(1, &[0, 1, 4, 5, 6, 7, 10]), [0, 0, 0, 0, 1, 1, 1]);
        assert_eq!(of(1, &[2, 3, 9]), [1, 1, 1]);
        // a cut in the set: its keys below 3 on device 0, the rest of the level all on device 0
        let cuts = Cuts::new(2, vec![vec![1], vec![OWN_TOP | 3]]).unwrap().with_own(Some(set(true)));
        assert_eq!((cuts.owner(1, 2), cuts.owner(1, 3), cuts.owner(1, 9), cuts.owner(1, 100)), (0, 1, 1, 0));
        // without `top` the set comes first and the rest has the top bit
        let cuts = Cuts::new(2, vec![vec![1], vec![OWN_TOP | 5]]).unwrap().with_own(Some(set(false)));
        assert_eq!((cuts.owner(1, 2), cuts.owner(1, 9), cuts.owner(1, 4), cuts.owner(1, 5), cuts.owner(1, 7)), (0, 0, 0, 1, 1));
        // the cuts of a level changed keep the set
        let mut c = cuts.clone();
        c.set_level(1, vec![0]).unwrap();
        assert_eq!(c.own(), cuts.own());
        assert_eq!((c.owner(1, 2), c.owner(1, 4)), (1, 1));
        // one device has no set
        assert!(Cuts::single().with_own(Some(set(true))).own().is_none());
    }

    #[test]
    fn a_placement_carries_the_set_of_its_tree() {
        let set = OwnSet::new(1, true, vec![2]).unwrap();
        let plain = Cuts::new(2, vec![vec![1], vec![6]]).unwrap();
        let with = plain.clone().with_own(Some(set.clone()));
        assert!(check_own(&Placement::new(0, with.clone()).unwrap(), Some(&set)).is_ok());
        assert!(check_own(&Placement::new(0, plain.clone()).unwrap(), Some(&set)).is_err());
        assert!(check_own(&Placement::new(0, with.clone()).unwrap(), None).is_err());
        assert!(check_own(&Placement::single(), Some(&set)).is_ok());
        let mixed = Placement {
            device: 0,
            cuts: with,
            old: Some(plain),
        };
        assert!(mixed.check().is_err());
    }
}
// ==================== own set of a level: end
