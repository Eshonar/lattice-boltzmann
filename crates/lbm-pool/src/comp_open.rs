//! The open boundaries and layers of the compressible kernels (`docs/spec/compressible.md` 14,
//! kernel form 16.2) on level 0 of the compressible step on the pool (`docs/spec/amr_pool.md`
//! 14.23, stage O). The stages are the compressible kernels' (`lbm_kernels::pool_open`); this
//! module places them in the step and keeps the patches they read as they need them.
//!
//! - [`CompOpenExec`]: a node pool that can run them ([`CpuTree`](crate::CpuTree),
//!   [`GpuTree`](crate::GpuTree)).
//! - [`CompOpen`]: the tables of `OpenTables::build` on the pool's level-0 slots, the face
//!   values, and the patches that must stay as they are. A [`CompHook`] of
//!   [`CompMultiStep::step_hooks`] on one device, a [`CompDeviceHook`] of
//!   [`crate::comp_devices::step`] on several.
//!
//! On several devices (14.29) each device runs the items of the patches it owns (the part of
//! the tables `PoolOpenTables::new_part` keeps) and the step exchanges what they read and
//! write: M again after the boundary cells' M, the pushed and merged post-collision values
//! after the boundary cells' and the layers' (and again after the symmetry faces' when there
//! are layers). The counters of the parts join into those of one device
//! ([`join_snapshots`]). The matched layer stays on one device; level 0 keeps its cuts.
//!
//! The decisions (14.23): level 0, one device, every slot type and arithmetic of the stages,
//! two buffers or AA (C-D27); the level-0 patch grid is that of a `PaddedBox`, its boundary
//! patches are real patches whose cells are all masked and [`FLAG_INACTIVE`](crate::comp_wall::FLAG_INACTIVE) (C-D28); the
//! boundary, edge and band patches and their 26 neighbours are real patches of level 0 and
//! keep their slots ([`CompOpen::lock_band`]) (C-D29); the stages after `Macro`, `Collide`,
//! `Flux` and `Energy` of level 0, before the walls' (C-D30).

use std::collections::BTreeMap;

use lbm_kernels::KernelError;
pub use lbm_kernels::comp_open::{Counters, FACES, Face, Layer, OpenParams, OpenSnapshot, OpenTables, PaddedBox, Tally};
pub use lbm_kernels::pool_open::{PoolOpenTables, join_snapshots};

use crate::comp_devices::{CompDeviceHook, HookExchange, HookPoint};
use crate::comp_step::{CompHook, CompMultiStep, CompStepExec};
use crate::step::{Exchange, StepOp};
use crate::tree::{self, Derived, List, Pool, TreeBox, TreeExec};

const CELLS: u64 = 64;
const PATCH_N: i64 = 4;

/// A node pool that can run the open-boundary stages on its step fields.
pub trait CompOpenExec: CompStepExec {
    type CompOpen;

    /// The open boundaries of tables `t` on this pool's device for the fields `f` (which
    /// carry the boundary patches' mask), with zero integrals and counters.
    fn comp_open_new(&mut self, f: &mut Self::CompStepFields, t: PoolOpenTables) -> Result<Self::CompOpen, KernelError>;

    /// Stages `stages` (`(stage, arg)`) on level 0 at `parity` (queued after the passes).
    #[allow(clippy::too_many_arguments)]
    fn comp_open_stages(
        &mut self,
        o: &mut Self::CompOpen,
        f: &mut Self::CompStepFields,
        parity: u8,
        params: &lbm_kernels::comp::CompParams,
        op: &OpenParams,
        stages: &[(i32, i32)],
    ) -> Result<(), KernelError>;

    /// The matched layer's integrals and the counters (after the queued work).
    fn comp_open_snapshot(&mut self, o: &mut Self::CompOpen, f: &mut Self::CompStepFields) -> Result<OpenSnapshot, KernelError>;
    /// Takes the integrals and counters of a snapshot of the same tables.
    fn comp_open_restore(&mut self, o: &mut Self::CompOpen, f: &mut Self::CompStepFields, s: &OpenSnapshot) -> Result<(), KernelError>;
}

/// The open boundaries of the box of a compressible step on the pool.
pub struct CompOpen<O> {
    open: O,
    bx: PaddedBox,
    op: OpenParams,
    /// The tables on the box's patches (face kinds, stage lists).
    tables: OpenTables,
    /// The part this device runs (the whole tables on one device).
    part: PoolOpenTables,
    /// This device's slots of the boundary patches it holds (all cells masked).
    boundary: Vec<u64>,
    /// The boundary, edge and band patches (box patch numbers).
    seeds: Vec<usize>,
    mask: Vec<u64>,
    /// The seeds and their neighbours, real patches of level 0 on every device: node key ->
    /// node (C-D29).
    guard: BTreeMap<u64, u64>,
    /// The patches the part reads (this device's seeds and their neighbours): node key ->
    /// slot.
    used: BTreeMap<u64, u64>,
    /// Whether this device owns each box patch.
    mine: Vec<bool>,
    /// The level structure the boundaries were checked against.
    derived: Derived,
    in_regrid: bool,
}

/// The real patches of level 0: node key -> (slot, node); the slot is `u64::MAX` for a patch
/// this device holds no slot for.
fn level0<E: TreeExec>(ex: &mut E, d: &Derived) -> Result<BTreeMap<u64, (u64, u64)>, KernelError> {
    let r = d.ranges[0];
    let nodes = ex.get_list(List::Patches, r[0], r[1] - r[0])?;
    let slots = ex.get_list(List::PatchSlots, r[0], r[1] - r[0])?;
    let keys = tree::keys_of(ex, &nodes)?;
    Ok(slots.iter().zip(&nodes).zip(&keys).map(|((&s, &n), &key)| (key, (s, n))).collect())
}

/// The node key of box patch `p` (the boundary patches are the outer layers of level 0).
fn key_of(bx: &PaddedBox, periodic: [bool; 3], p: usize) -> u64 {
    let x = bx.position(p, 0);
    let c = [0, 1, 2].map(|a| ((x[a] + PATCH_N * i64::from(!periodic[a])) / PATCH_N) as u32);
    tree::morton_encode(c)
}

/// The seeds and their 26 neighbours (box patches, the same on every device): node key ->
/// node, each checked to be a real patch of level 0 (C-D29); a boundary patch lacks the
/// neighbours outside the level. With `mine`, also the slots of this device's seeds and their
/// neighbours, which it must hold: node key -> slot.
fn guard_of<E: TreeExec>(
    ex: &mut E,
    d: &Derived,
    bx: &PaddedBox,
    periodic: [bool; 3],
    seeds: &[usize],
    mine: &[bool],
    who: &str,
) -> Result<(BTreeMap<u64, u64>, BTreeMap<u64, u64>), KernelError> {
    // ==================== regrid times: begin (amr_pool.md 14.44)
    let clock = std::time::Instant::now();
    // ==================== regrid times: end
    let real = level0(ex, d)?;
    // ==================== regrid times: begin (amr_pool.md 14.44)
    let t_real = clock.elapsed().as_secs_f64();
    // ==================== regrid times: end
    let nbr = bx.nbr();
    // ==================== regrid times: begin (amr_pool.md 14.44)
    if std::env::var_os("LBM_WALL_SPLIT_TIMES").is_some() {
        eprintln!("comp_open::guard_of: level 0 {t_real:.2}, box neighbours {:.2}", clock.elapsed().as_secs_f64() - t_real);
    }
    // ==================== regrid times: end
    let per = nbr.len() / bx.n_patches().max(1);
    // ==================== fast split: begin (amr_pool.md 14.44, C-D73)
    // every box patch is looked up once (the seeds share their neighbours), and the maps are
    // made once from the box patches found
    let n_box = bx.n_patches();
    let mut look: Vec<Option<(u64, Option<(u64, u64)>)>> = vec![None; n_box];
    let (mut in_guard, mut in_used) = (vec![false; n_box], vec![false; n_box]);
    for &p in seeds {
        for q in 0..per {
            let n = nbr[p * per + q];
            if n < 0 {
                continue;
            }
            let n = n as usize;
            let (_, found) = *look[n].get_or_insert_with(|| {
                let key = key_of(bx, periodic, n);
                (key, real.get(&key).copied())
            });
            let Some((slot, _)) = found else {
                return Err(KernelError::invalid(format!(
                    "{who}: the open boundaries need box patch {p} and its neighbours as real patches of level 0;                      neighbour {q} is not (amr_pool.md 14.23, C-D29)"
                )));
            };
            in_guard[n] = true;
            if mine[p] {
                if slot == u64::MAX {
                    return Err(KernelError::invalid(format!(
                        "{who}: this device holds no slot for a neighbour of its box patch {p} (amr_pool.md 14.29)"
                    )));
                }
                in_used[n] = true;
            }
        }
    }
    let of = |n: usize| look[n].and_then(|(key, f)| f.map(|v| (key, v))).expect("a real patch");
    let guard = (0..n_box).filter(|&n| in_guard[n]).map(of).map(|(key, (_, node))| (key, node)).collect();
    let used = (0..n_box).filter(|&n| in_used[n]).map(of).map(|(key, (slot, _))| (key, slot)).collect();
    // ==================== fast split: end
    Ok((guard, used))
}

/// Which box patches device `device` owns under the placement's cuts of level 0.
fn owned(ex: &impl TreeExec, bx: &PaddedBox, periodic: [bool; 3]) -> Vec<bool> {
    let pl = ex.placement();
    (0..bx.n_patches()).map(|p| pl.cuts.owner(0, key_of(bx, periodic, p)) == pl.device).collect()
}

impl<O> CompOpen<O> {
    /// The open boundaries of the box of `tbox` (level-0 patches; on every axis that is not
    /// periodic the outer layers are the boundary patches) with faces `faces` (`x-, x+, y-,
    /// y+, z-, z+`), the absorbing and matched layers, and the face values `op`. Call it after
    /// `derive` and before `CompMultiStep::new` (whose prepare accepts the boundary patches
    /// once they are masked): the fields are raised to the slot capacity and take the
    /// boundary patches' mask and flags (C-D28). On several devices (14.29) each device makes
    /// its own with the part of the tables it owns; the boundary patches it holds take the
    /// mask. Refuses what 14.23 and 14.29 leave out: the matched layer on several devices, a
    /// box without open faces, a boundary, edge or band patch with a neighbour that is not a
    /// real patch of level 0 (C-D29).
    #[allow(clippy::too_many_arguments)]
    pub fn new<E: CompOpenExec<CompOpen = O>>(
        ex: &mut E,
        f: &mut E::CompStepFields,
        tbox: &TreeBox,
        derived: &Derived,
        faces: &[Face; FACES],
        absorbing: &[Layer],
        matched: &[Layer],
        op: &OpenParams,
    ) -> Result<Self, KernelError> {
        let who = "CompOpen::new";
        if ex.placement().cuts.n_devices() > 1 && !matched.is_empty() {
            return Err(KernelError::invalid(format!(
                "{who}: the matched layer runs on one device (amr_pool.md 14.29, C-D27)"
            )));
        }
        if derived.n_levels() == 0 {
            return Err(KernelError::invalid(format!("{who}: no levels")));
        }
        let periodic = tbox.periodic;
        if periodic.iter().all(|&p| p) {
            return Err(KernelError::invalid(format!("{who}: a box periodic on every axis has no open faces")));
        }
        let mut n = [0usize; 3];
        for a in 0..3 {
            let pad = if periodic[a] { 0 } else { 2 };
            if tbox.n0[a] <= pad {
                return Err(KernelError::invalid(format!(
                    "{who}: {} level-0 patches along axis {a}, the boundary patches take {pad}",
                    tbox.n0[a]
                )));
            }
            n[a] = (tbox.n0[a] - pad) as usize * PATCH_N as usize;
        }
        let bx = PaddedBox::new(n, periodic, false)?;
        let tables = OpenTables::build(&bx, faces, absorbing, matched)?;
        tables.check_open_params(op)?;

        ex.comp_fit(f)?;
        let cap = ex.capacity(Pool::Slots)?;
        let mine = owned(ex, &bx, periodic);
        let (part, boundary) = Self::part_of(ex, derived, &bx, periodic, &tables, &mine, cap, who)?;
        let mut seeds: Vec<usize> = tables.ghosts().iter().map(|g| g.patch as usize).collect();
        seeds.extend(tables.edge_patches().iter().map(|&p| p as usize));
        seeds.extend(tables.band_patches().iter().map(|&p| p as usize));
        seeds.extend((0..bx.n_patches()).filter(|&p| !bx.in_box(p)));
        seeds.sort_unstable();
        seeds.dedup();
        let (guard, used) = guard_of(ex, derived, &bx, periodic, &seeds, &mine, who)?;

        let mut mask = vec![0u64; cap as usize];
        let mut inactive = Vec::with_capacity(boundary.len() * CELLS as usize);
        for &s in &boundary {
            mask[s as usize] = u64::MAX;
            inactive.extend((0..CELLS).map(|c| s * CELLS + c));
        }
        ex.comp_mask_or(f, &mask, &inactive)?;
        let open = ex.comp_open_new(f, part.clone())?;
        Ok(CompOpen {
            open,
            bx,
            op: *op,
            tables,
            part,
            boundary,
            seeds,
            mask,
            guard,
            used,
            mine,
            derived: derived.clone(),
            in_regrid: false,
        })
    }

    /// The part of `tables` of the box patches this device owns (`mine`) on its slots, and
    /// the sorted slots of the boundary patches it holds (every one on one device).
    #[allow(clippy::too_many_arguments)]
    fn part_of<E: TreeExec>(
        ex: &mut E,
        derived: &Derived,
        bx: &PaddedBox,
        periodic: [bool; 3],
        tables: &OpenTables,
        mine: &[bool],
        cap: u64,
        who: &str,
    ) -> Result<(PoolOpenTables, Vec<u64>), KernelError> {
        let by_key = level0(ex, derived)?;
        let slot_of = |p: usize| -> Option<u64> {
            by_key.get(&key_of(bx, periodic, p)).map(|&(s, _)| s).filter(|&s| s != u64::MAX)
        };
        let part = PoolOpenTables::new_part(tables, slot_of, cap, |p| mine[p])?;
        let mut boundary = Vec::new();
        for p in 0..bx.n_patches() {
            if bx.in_box(p) {
                continue;
            }
            match slot_of(p) {
                Some(s) => boundary.push(s),
                None if !by_key.contains_key(&key_of(bx, periodic, p)) || mine[p] => {
                    return Err(KernelError::invalid(format!(
                        "{who}: boundary patch {p} of the box is no real patch of level 0"
                    )));
                }
                None => {}
            }
        }
        boundary.sort_unstable();
        Ok((part, boundary))
    }

    /// The part of the tables this device runs (the whole tables on one device): its edge and
    /// band patches' positions in the tables' lists place its counters ([`join_snapshots`]).
    pub fn part(&self) -> &PoolOpenTables {
        &self.part
    }

    /// The tables on the box's patches.
    pub fn tables(&self) -> &OpenTables {
        &self.tables
    }

    /// The box of the tables (cells, periodic axes).
    pub fn padded_box(&self) -> &PaddedBox {
        &self.bx
    }

    /// This device's slots of the boundary patches it holds (every one on one device).
    pub fn boundary_slots(&self) -> &[u64] {
        &self.boundary
    }

    /// The boundary patches' mask, one word per slot.
    pub fn mask(&self) -> &[u64] {
        &self.mask
    }

    /// This device's slots of its boundary, edge and band patches and their neighbours, the
    /// patches its part reads (C-D29; every one on one device), sorted.
    pub fn guarded_slots(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.used.values().copied().collect();
        v.sort_unstable();
        v
    }

    /// The face values of the coming steps.
    pub fn params(&self) -> &OpenParams {
        &self.op
    }

    /// New face values (the kinds of the tables; `compressible.md` 14.6: the mean of the values
    /// at both ends of a step).
    pub fn set_params(&mut self, op: &OpenParams) -> Result<(), KernelError> {
        self.tables.check_open_params(op)?;
        self.op = *op;
        Ok(())
    }

    /// The counters since the start: per face what crossed it into the box, and what the layers
    /// put in (mass and momentum per level-0 cell volume, energy in units of `2^-60` of a
    /// level-0 cell's E). On several devices those of this device's part: join the parts'
    /// snapshots ([`join_snapshots`]) for the box's.
    pub fn counters<E: CompOpenExec<CompOpen = O>>(&mut self, ex: &mut E, f: &mut E::CompStepFields) -> Result<Counters, KernelError> {
        let s = ex.comp_open_snapshot(&mut self.open, f)?;
        Ok(lbm_kernels::comp_open::counters_of(&s))
    }

    /// The matched layer's integrals and the counters (of this device's part).
    pub fn snapshot<E: CompOpenExec<CompOpen = O>>(&mut self, ex: &mut E, f: &mut E::CompStepFields) -> Result<OpenSnapshot, KernelError> {
        ex.comp_open_snapshot(&mut self.open, f)
    }

    /// Takes the integrals and counters of a snapshot of this device's part.
    pub fn restore<E: CompOpenExec<CompOpen = O>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, s: &OpenSnapshot) -> Result<(), KernelError> {
        ex.comp_open_restore(&mut self.open, f, s)
    }

    /// Takes this device's rows of a snapshot of the whole tables (one device's, or the
    /// parts' joined).
    pub fn restore_whole<E: CompOpenExec<CompOpen = O>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, whole: &OpenSnapshot) -> Result<(), KernelError> {
        let s = self.part.part_of(whole)?;
        ex.comp_open_restore(&mut self.open, f, &s)
    }

    /// Whether `ms` is the step the boundaries were made for.
    fn check(&self, ms: &CompMultiStep, who: &str) -> Result<(), KernelError> {
        if self.in_regrid {
            return Err(KernelError::invalid(format!("{who}: a regrid is open (CompOpen::regrid_end)")));
        }
        if ms.derived() != &self.derived {
            return Err(KernelError::invalid(format!(
                "{who}: the level structure changed without CompOpen::regrid_begin and regrid_end"
            )));
        }
        Ok(())
    }

    /// Sets [`tree::LOCK_BAND`] on the nodes of the boundary, edge and band patches and their
    /// neighbours (the other lock bytes are left as they are): call it after the requests and
    /// before `decide` with `DecideOptions::locked` (C-D29).
    pub fn lock_band<E: TreeExec>(&self, ex: &mut E) -> Result<(), KernelError> {
        let nodes: Vec<u64> = self.guard.values().copied().collect();
        tree::lock_nodes(ex, &nodes, tree::LOCK_BAND)
    }

    /// The start of a regrid, before [`CompMultiStep::regrid_begin`]. The open boundaries keep
    /// no populations, so any parity will do.
    pub fn regrid_begin(&mut self, ms: &CompMultiStep) -> Result<(), KernelError> {
        self.check(ms, "CompOpen::regrid_begin")?;
        self.in_regrid = true;
        Ok(())
    }

    /// The end of a regrid, after [`CompMultiStep::regrid_end`]: the guarded patches are the
    /// same nodes, still real patches of level 0, and those this device reads are in the same
    /// slots (C-D29); level 0 kept its cuts (14.29).
    pub fn regrid_end<E: TreeExec>(&mut self, ex: &mut E, ms: &CompMultiStep) -> Result<(), KernelError> {
        let who = "CompOpen::regrid_end";
        if !self.in_regrid {
            return Err(KernelError::invalid(format!("{who}: no regrid is open")));
        }
        let periodic = self.bx.periodic();
        // ==================== regrid times: begin (amr_pool.md 14.44)
        let clock = std::time::Instant::now();
        // ==================== regrid times: end
        if owned(ex, &self.bx, periodic) != self.mine {
            return Err(KernelError::invalid(format!(
                "{who}: the cuts of level 0 changed; the open boundaries keep them (amr_pool.md 14.29)"
            )));
        }
        // ==================== regrid times: begin (amr_pool.md 14.44)
        let t_owned = clock.elapsed().as_secs_f64();
        // ==================== regrid times: end
        let d = ms.derived();
        let (guard, used) = match guard_of(ex, d, &self.bx, periodic, &self.seeds, &self.mine, who) {
            Ok(g) => g,
            Err(e) => {
                return Err(KernelError::invalid(format!(
                    "{e}; lock the boundary patches (CompOpen::lock_band, C-D29)"
                )));
            }
        };
        if guard != self.guard || used != self.used {
            return Err(KernelError::invalid(format!(
                "{who}: a boundary, edge or band patch or a neighbour moved; lock them (CompOpen::lock_band, C-D29)"
            )));
        }
        // ==================== regrid times: begin (amr_pool.md 14.44)
        if std::env::var_os("LBM_WALL_SPLIT_TIMES").is_some() {
            eprintln!(
                "CompOpen::regrid_end: owners {t_owned:.2}, guard {:.2} ({} seeds of {} box patches)",
                clock.elapsed().as_secs_f64() - t_owned,
                self.seeds.len(),
                self.bx.n_patches()
            );
        }
        // ==================== regrid times: end
        self.derived = d.clone();
        self.in_regrid = false;
        Ok(())
    }
}

impl<E: CompOpenExec> CompHook<E> for CompOpen<E::CompOpen> {
    fn check_step(&self, ms: &CompMultiStep, who: &str) -> Result<(), KernelError> {
        self.check(ms, who)
    }

    /// The stages that follow pass `op` of level 0 (C-D30): MACRO after the macroscopic pass,
    /// the boundary cells' populations and the layers after the collision, FLUX after the face
    /// fluxes, the layers' E and A and the counters after the energy pass.
    fn after(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, op: StepOp) -> Result<(), KernelError> {
        let o = &self.op;
        let t = &self.tables;
        let stages = match op {
            StepOp::Macro(0) => t.macro_stages(),
            StepOp::Collide(0) => t.collide_stages(o),
            StepOp::Flux(0) => t.flux_stages(),
            StepOp::Energy(0) => t.energy_stages(),
            _ => return Ok(()),
        };
        ex.comp_open_stages(&mut self.open, f, ms.parity(0), ms.params(0), o, &stages)
    }
}

/// The open boundaries on several devices (14.29): the boundary cells' M after the exchange of
/// level 0's M, then M again; the collision's stages in rounds after the exchange of the merged
/// post-collision values, each followed by the push and the merge again; the faces after the
/// flux pass (before their exchange); the layers' E and A and the counters after the energy
/// pass. One device through [`crate::comp_devices::step`] gives the bits of
/// [`CompMultiStep::step_hooks`].
impl<E: CompOpenExec> CompDeviceHook<E> for CompOpen<E::CompOpen> {
    fn check_step(&self, ms: &CompMultiStep, who: &str) -> Result<(), KernelError> {
        self.check(ms, who)
    }

    fn rounds(&self, _ms: &CompMultiStep, at: HookPoint) -> u32 {
        match at {
            HookPoint::Exchanged(Exchange::Macro(0)) => 1,
            HookPoint::Exchanged(Exchange::Post(0)) => self.tables.collide_rounds(&self.op).len() as u32,
            HookPoint::Pass(StepOp::Flux(0)) | HookPoint::Pass(StepOp::Energy(0)) => 1,
            _ => 0,
        }
    }

    fn round(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, at: HookPoint, round: u32) -> Result<Vec<HookExchange>, KernelError> {
        let o = &self.op;
        let t = &self.tables;
        let (stages, after) = match at {
            HookPoint::Exchanged(Exchange::Macro(0)) => (t.macro_stages(), vec![HookExchange::Pool(Exchange::Macro(0))]),
            HookPoint::Exchanged(Exchange::Post(0)) => {
                let rounds = t.collide_rounds(o);
                let Some(s) = rounds.into_iter().nth(round as usize) else {
                    return Err(KernelError::invalid(format!("CompOpen: no round {round} after the collision")));
                };
                (s, vec![HookExchange::Pool(Exchange::Push(0)), HookExchange::Pool(Exchange::Post(0))])
            }
            HookPoint::Pass(StepOp::Flux(0)) => (t.flux_stages(), Vec::new()),
            HookPoint::Pass(StepOp::Energy(0)) => (t.energy_stages(), Vec::new()),
            _ => return Err(KernelError::invalid(format!("CompOpen: no stages at {at:?}"))),
        };
        ex.comp_open_stages(&mut self.open, f, ms.parity(0), ms.params(0), o, &stages)?;
        Ok(after)
    }

    /// The boundary, edge and band patches: the stages change the populations, E and A of the
    /// layers' cells inside the box, which carry no bit of the wall mask.
    fn touched(&self, l: usize) -> Vec<u64> {
        if l != 0 {
            return Vec::new();
        }
        let periodic = self.bx.periodic();
        self.seeds.iter().filter_map(|&p| self.used.get(&key_of(&self.bx, periodic, p)).copied()).collect()
    }
}
