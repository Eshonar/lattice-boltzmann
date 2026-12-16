//! The multi-level time step on the slots of a node pool (`docs/spec/amr_pool.md` section 13):
//! the step of `lbm-amr`'s `MultiLevel` (two buffers, ghosts rebuilt from the coarser level,
//! covered patches from the finer one, refluxing) on fields that every level shares, each
//! level with its own buffer parity, and with the tables that [`tree::derive`] leaves on the
//! device. No table is built on the host.
//!
//! - [`StepFields`] (CPU) and [`GpuStepFields`] hold `F1` beside the regrid's fields
//!   ([`SlotFields`], [`GpuSlotFields`]: `F0`, M, flags), the wall table, the slot roles and the
//!   reflux accumulators.
//! - [`MultiStep`] keeps the level structure ([`Derived`]), the parameters, the parities and
//!   the interface offsets, and drives a [`StepExec`] ([`CpuTree`](crate::CpuTree),
//!   [`GpuTree`](crate::GpuTree)) through the passes.
//!
//! Level `l` reads `F_src = F[p_l]` and writes `F_dst = F[1 - p_l]`; after a level-0 step every
//! finer level has `p_l = 0` (13.2). A regrid sees one F: [`MultiStep::align`] copies `F1` into
//! `F0` for the levels with `p_l = 1` first (13.7).

use lbm_kernels::ffi::{LbmLevelView, LbmParams, NbrIx};
use lbm_kernels::force::{Force, ForceStep};
use lbm_kernels::pool_step_ffi as ffi;
use lbm_kernels::{KernelError, Params, Storage};

use crate::data_move::{GpuSlotFields, MoveExec, Moved, SlotFields, move_params};
use crate::devbuf::DeviceBuf;
use crate::tree::{Derived, List};

const CELLS: usize = 64;
const Q: usize = 27;
/// Accumulators per interface cell (`REFLUX_K` of `lbm/reflux.h`).
pub const REFLUX_K: usize = 8;

/// What the refluxing (`coupling.md` 7) corrects at the end of each coarse step; the same
/// choices as `lbm_amr::Reflux`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reflux {
    /// No correction: the coupling is not conservative.
    Off,
    /// The mass of the real cells of all levels is conserved.
    Mass,
    /// Mass and momentum are conserved.
    #[default]
    MassMomentum,
}

// ==================== fields

/// The fields of the step in host memory. `slots` are the regrid's fields (`F0`, M, flags);
/// `f1` is the second F, `[slots][27][64]`.
#[derive(Clone, Debug, PartialEq)]
pub struct StepFields {
    pub slots: SlotFields,
    pub f1: Vec<u64>,
    /// The wall velocity table of every level.
    pub wall_u: Vec<[f64; 3]>,
    /// `lbm_kernels` of the CPU phases (all give the same bits).
    pub kernels: i32,
    pub(crate) role: Vec<u8>,
    /// The device that owns each slot's patch (several devices, 13.9).
    pub(crate) owner: Vec<u8>,
    pub(crate) interior: Vec<u8>,
    pub(crate) acc: Vec<Vec<f64>>,
    pub(crate) count: u64,
}

impl StepFields {
    /// The owner table of the last [`StepExec::step_prepare`]: the device that owns each
    /// slot's patch.
    pub fn owners(&self) -> &[u8] {
        &self.owner
    }

    /// `slots` with a second F of zeros.
    pub fn new(slots: SlotFields, wall_u: Vec<[f64; 3]>) -> Self {
        let n = slots.slots() as usize;
        StepFields {
            slots,
            f1: vec![0; n * Q * CELLS],
            wall_u,
            kernels: lbm_kernels::ffi::LBM_KERNELS_SPECIALISED,
            role: vec![0; n],
            owner: vec![0; n],
            interior: vec![0; n],
            acc: Vec::new(),
            count: 0,
        }
    }

    pub fn n_slots(&self) -> u64 {
        self.slots.slots()
    }

    /// F of `parity` (0: `slots.f`, 1: `f1`).
    pub fn f(&self, parity: u8) -> &[u64] {
        if parity == 0 { &self.slots.f } else { &self.f1 }
    }

    /// Raises every buffer to `slots` slots (new slots hold zeros, fluid).
    pub fn grow(&mut self, slots: u64) {
        self.slots.grow(slots);
        let n = self.slots.slots() as usize;
        self.f1.resize(n * Q * CELLS, 0);
        self.role.resize(n, 0);
        self.owner.resize(n, 0);
        self.interior.resize(n, 0);
    }

    /// The kernels' view of the fields with the tree's kernel rows `nbr` and slot origins
    /// `origin` ([`Table::Origin`](crate::tree::Table::Origin) entries).
    pub(crate) fn raw(&mut self, nbr: &[NbrIx], origin: &[i64], who: &str) -> Result<ffi::LbmPoolStepFields, KernelError> {
        let n = self.slots.slots();
        if self.f1.len() != self.slots.f.len()
            || self.slots.m.len() != n as usize * 4 * CELLS
            || self.role.len() != n as usize
            || self.interior.len() != n as usize
        {
            return Err(KernelError::invalid(format!("{who}: the step fields do not match {n} slots")));
        }
        if (nbr.len() as u64) < n * Q as u64 {
            return Err(KernelError::invalid(format!(
                "{who}: {n} slots of fields, {} table rows",
                nbr.len() / Q
            )));
        }
        if (origin.len() as u64) * 2 < n * 3 {
            return Err(KernelError::invalid(format!(
                "{who}: {n} slots of fields, origins for {}",
                origin.len() * 2 / 3
            )));
        }
        Ok(ffi::LbmPoolStepFields {
            f: [self.slots.f.as_mut_ptr() as *mut _, self.f1.as_mut_ptr() as *mut _],
            m: self.slots.m.as_mut_ptr(),
            flags: self.slots.flags.as_ptr(),
            nbr: nbr.as_ptr(),
            slot_role: self.role.as_ptr(),
            interior: self.interior.as_ptr(),
            wall_u: self.wall_u.as_ptr() as *const f64,
            n_wall: self.wall_u.len() as u32,
            kernels: self.kernels,
            n_slots: n,
            origin: origin.as_ptr() as *const i32,
        })
    }
}

/// The level view of phase (a) and (b) on `f` with `F_src = F[parity]`.
pub(crate) fn level_view(f: &ffi::LbmPoolStepFields, parity: u8) -> LbmLevelView {
    let p = parity as usize;
    LbmLevelView {
        f_src: f.f[p] as *const _,
        f_dst: f.f[1 - p],
        m: f.m,
        flags: f.flags,
        nbr: f.nbr,
        wall_u: f.wall_u,
        n_patches: f.n_slots,
        n_wall: f.n_wall,
        interior: f.interior,
        nu_t: std::ptr::null_mut(),
        kernels: f.kernels,
        reserved: 0,
        wall_mask: std::ptr::null(),
        // the slot origins (docs/spec/force.md 2.4): a force that reads cell positions is
        // refused by the kernels' check while they are null
        origin: f.origin,
    }
}

/// [`StepFields`] in the memory of one CUDA device.
pub struct GpuStepFields {
    pub slots: GpuSlotFields,
    pub(crate) f1: DeviceBuf,
    pub(crate) f1_slots: u64,
    pub(crate) wall_u: DeviceBuf,
    pub(crate) n_wall: u32,
    pub(crate) role: DeviceBuf,
    pub(crate) role_slots: u64,
    /// The device that owns each slot's patch (several devices, 13.9), `role_slots` entries.
    pub(crate) owner: DeviceBuf,
    pub(crate) acc: Vec<DeviceBuf>,
    pub(crate) counter: DeviceBuf,
    /// Fallback cells a sync inside a pass found, for the next [`StepExec::step_sync`].
    pub(crate) carry: u64,
}

impl GpuStepFields {
    /// The host fields copied to `device` (roles and accumulators are made by the prepare).
    pub fn upload(device: i32, host: &StepFields) -> Result<Self, KernelError> {
        let slots = GpuSlotFields::upload(device, &host.slots)?;
        let n = slots.slots();
        let wall: Vec<f64> = host.wall_u.iter().flatten().copied().collect();
        let wall = if wall.is_empty() { vec![0.0] } else { wall };
        Ok(GpuStepFields {
            f1: DeviceBuf::with(device, &host.f1)?,
            f1_slots: n,
            wall_u: DeviceBuf::with(device, &wall)?,
            n_wall: host.wall_u.len() as u32,
            role: DeviceBuf::with(device, &vec![0u8; n.max(1) as usize])?,
            role_slots: n,
            owner: DeviceBuf::with(device, &vec![0u8; n.max(1) as usize])?,
            acc: Vec::new(),
            counter: DeviceBuf::with(device, &[0u64])?,
            carry: 0,
            slots,
        })
    }

    pub fn device(&self) -> i32 {
        self.slots.device()
    }

    pub fn n_slots(&self) -> u64 {
        self.slots.slots()
    }

    /// The owner table of the last [`StepExec::step_prepare`]: the device that owns each
    /// slot's patch (the caller syncs the tree first).
    pub fn owners(&self) -> Result<Vec<u8>, KernelError> {
        let mut o = vec![0u8; self.role_slots as usize];
        self.owner.read(&mut o)?;
        Ok(o)
    }

    /// F0, F1, M and flags copied back (the caller syncs the tree first, as
    /// [`MultiStep::step`] does at its end).
    pub fn download(&self) -> Result<StepFields, KernelError> {
        let slots = self.slots.download()?;
        let mut f1 = vec![0u64; slots.f.len()];
        self.f1.read(&mut f1)?;
        let mut h = StepFields::new(slots, Vec::new());
        h.f1 = f1;
        let mut wall = vec![0.0f64; 3 * self.n_wall as usize];
        self.wall_u.read(&mut wall)?;
        h.wall_u = wall.chunks(3).map(|w| [w[0], w[1], w[2]]).collect();
        Ok(h)
    }

    /// Raises `F1` and the roles to the slots of `self.slots` (after the regrid grew them).
    pub(crate) fn fit(&mut self) -> Result<(), KernelError> {
        let n = self.slots.slots();
        let dev = self.device();
        if self.f1_slots < n {
            let mut f1 = vec![0u64; self.f1_slots as usize * Q * CELLS];
            self.f1.read(&mut f1)?;
            f1.resize(n as usize * Q * CELLS, 0);
            self.f1 = DeviceBuf::with(dev, &f1)?;
            self.f1_slots = n;
        }
        if self.role_slots < n {
            self.role = DeviceBuf::with(dev, &vec![0u8; n as usize])?;
            self.owner = DeviceBuf::with(dev, &vec![0u8; n as usize])?;
            self.role_slots = n;
        }
        Ok(())
    }

    pub(crate) fn raw(&self) -> ffi::LbmPoolStepFields {
        let s = self.slots.raw();
        ffi::LbmPoolStepFields {
            f: [s.f, self.f1.ptr()],
            m: s.m as *mut f64,
            flags: s.flags,
            nbr: std::ptr::null(),
            slot_role: self.role.ptr() as *const u8,
            interior: std::ptr::null(),
            wall_u: self.wall_u.ptr() as *const f64,
            n_wall: self.n_wall,
            kernels: lbm_kernels::ffi::LBM_KERNELS_GENERIC,
            n_slots: s.n_slots,
            // the GPU entries take the tree's slot origins
            origin: std::ptr::null(),
        }
    }
}

// ==================== passes

/// Rows of the step fields that go between devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// M, `[4][64]` values.
    M,
    /// `F[parity]`, `[27][64]` values.
    F(u8),
}

impl Rows {
    pub fn bytes(self) -> usize {
        match self {
            Rows::M => 4 * CELLS * 8,
            Rows::F(_) => Q * CELLS * 8,
        }
    }
}

/// One pass of a level-0 step, in the order [`MultiStep::schedule`] gives (13.5). A device
/// runs every pass on the patches it owns; between the passes, devices exchange (13.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepOp {
    /// Phase (a) of level `l`.
    Macro(usize),
    /// The ghosts of level `l` from the M of level `l - 1`.
    Prolong(usize),
    /// Phase (b) of level `l`.
    Collide(usize),
    /// The face fluxes of the total energy of level `l` (compressible step only, section 14).
    Flux(usize),
    /// The total energy of the real cells of level `l` (compressible step only).
    Energy(usize),
    /// Level `l` swaps its buffers.
    Flip(usize),
    /// Fine refluxing pass of the pair `(l - 1, l)` after sub step `sub` of level `l`.
    Fine(usize, i32),
    /// Coarse refluxing pass of the pair `(l, l + 1)`.
    Coarse(usize),
    /// The covered patches of level `l` from level `l + 1`.
    Restrict(usize),
    /// The refluxing correction of the pair `(l, l + 1)`.
    Apply(usize),
    /// Devices exchange; nothing on one device.
    Exchange(Exchange),
}

/// What devices exchange between two passes (13.9). The lists are those of
/// [`crate::multi::peer_list`] over the patches of one level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Exchange {
    /// M of level `l`, owner to the devices that need it for a reason in HALO | GSRC.
    Macro(usize),
    /// `F_dst` of level `l` that the devices pushed into their HALO copies, to the owner,
    /// which takes the entries the sender wrote (before the buffers swap).
    Push(usize),
    /// `F` of level `l` after the swap, owner to RFX (the fine refluxing pass).
    Reflux(usize),
    /// `F` of level `l`, owner to CKID (the covered patches of level `l - 1`).
    Children(usize),
    /// Compressible step only (14.14): the merged `F_dst` of level `l`, owner to HALO (the
    /// face fluxes read the post-collision values next to a face).
    Post(usize),
    /// Compressible step only (14.14): the face fluxes of level `l`, owner to HALO (the
    /// energy pass reads the faces stored at its - neighbours).
    Faces(usize),
}

impl Exchange {
    pub fn level(self) -> usize {
        match self {
            Exchange::Macro(l)
            | Exchange::Push(l)
            | Exchange::Reflux(l)
            | Exchange::Children(l)
            | Exchange::Post(l)
            | Exchange::Faces(l) => l,
        }
    }

    /// The need bits of the list (sender = owner, receiver = the device that needs it; the
    /// pushed rows go the other way).
    pub fn mask(self) -> u8 {
        use crate::multi::{NEED_CKID, NEED_GSRC, NEED_HALO, NEED_RFX};
        match self {
            Exchange::Macro(_) => NEED_HALO | NEED_GSRC,
            Exchange::Push(_) | Exchange::Post(_) | Exchange::Faces(_) => NEED_HALO,
            Exchange::Reflux(_) => NEED_RFX,
            Exchange::Children(_) => NEED_CKID,
        }
    }

    /// The rows of the isothermal step sent when level `l` holds its state in `F[parity]`;
    /// None for the exchanges of the compressible step alone (their rows:
    /// [`crate::comp_devices`]).
    pub fn rows(self, parity: u8) -> Option<Rows> {
        match self {
            Exchange::Macro(_) => Some(Rows::M),
            Exchange::Push(_) => Some(Rows::F(1 - parity)),
            Exchange::Reflux(_) | Exchange::Children(_) => Some(Rows::F(parity)),
            Exchange::Post(_) | Exchange::Faces(_) => None,
        }
    }
}

/// The passes of one level-0 step of `n_levels` levels in order (13.5), with the exchanges
/// between devices (13.9); `comp`: the compressible step, whose levels add the face fluxes and
/// the energy after phase (b) (14.3).
pub(crate) fn schedule_ops(n_levels: usize, reflux: bool, comp: bool) -> Vec<StepOp> {
    let mut out = Vec::new();
    if n_levels > 0 {
        schedule_level(&mut out, n_levels, reflux, comp, 0, 0);
    }
    out
}

fn schedule_level(out: &mut Vec<StepOp>, n_levels: usize, reflux: bool, comp: bool, l: usize, sub: i32) {
    let finer = l + 1 < n_levels;
    // 1, 2: macro, then the ghosts of the level below
    out.push(StepOp::Macro(l));
    out.push(StepOp::Exchange(Exchange::Macro(l)));
    if finer && !comp {
        out.push(StepOp::Prolong(l + 1));
    }
    // 3: phase (b), the pushed values to their owners, (the energy,) the buffers swap
    out.push(StepOp::Collide(l));
    out.push(StepOp::Exchange(Exchange::Push(l)));
    if comp {
        out.push(StepOp::Exchange(Exchange::Post(l)));
        out.push(StepOp::Flux(l));
        out.push(StepOp::Exchange(Exchange::Faces(l)));
        out.push(StepOp::Energy(l));
        // the ghosts of the level below read M of this level alone, which the passes since
        // Macro(l) leave as it is: after them a window of load movement of this level is closed
        // (docs/spec/load_queue.md Q-D7), and before the flip the force is still the step's
        if finer {
            out.push(StepOp::Prolong(l + 1));
        }
    }
    out.push(StepOp::Flip(l));
    // 4: fine pass of the pair with the level above
    if reflux && l > 0 {
        out.push(StepOp::Exchange(Exchange::Reflux(l)));
        out.push(StepOp::Fine(l, sub));
    }
    if finer {
        // 5: coarse pass of the pair with the level below
        if reflux {
            out.push(StepOp::Coarse(l));
        }
        // 6: two steps of the level below
        schedule_level(out, n_levels, reflux, comp, l + 1, 0);
        schedule_level(out, n_levels, reflux, comp, l + 1, 1);
        // 7, 8: covered patches, then the correction
        out.push(StepOp::Exchange(Exchange::Children(l + 1)));
        out.push(StepOp::Restrict(l));
        if reflux {
            out.push(StepOp::Apply(l));
        }
    }
}

/// A node pool that can step its levels: [`CpuTree`](crate::CpuTree) with [`StepFields`],
/// [`GpuTree`](crate::GpuTree) with [`GpuStepFields`]. Lists are positions in the tree's lists
/// (`List::PatchSlots`, `List::Patches`, `List::Reflux`); GPU calls may only queue the work
/// until [`StepExec::step_sync`].
pub trait StepExec: MoveExec {
    type StepFields;

    /// After a derive: the fields raised to the slot capacity, the slot roles of the patch list
    /// (`derived.ranges`), the interior mask (CPU), and accumulators for `interfaces[k]`
    /// interface patches of pair `k`.
    fn step_prepare(
        &mut self,
        f: &mut Self::StepFields,
        derived: &Derived,
        interfaces: &[u64],
    ) -> Result<(), KernelError>;
    /// Phase (a) on the slots `PatchSlots[begin, begin + n)`, `F_src = F[parity]`.
    fn step_macro(&mut self, f: &mut Self::StepFields, begin: u64, n: u64, parity: u8, prm: &LbmParams) -> Result<(), KernelError>;
    /// Phase (b) on the same kind of list.
    fn step_collide(&mut self, f: &mut Self::StepFields, begin: u64, n: u64, parity: u8, prm: &LbmParams) -> Result<(), KernelError>;
    /// The ghosts at patch positions `[begin, begin + n)`, sources `Table::Ghost[table ..]`;
    /// `fine` and `coarse` carry the forces of the two levels (`docs/spec/force.md` 4).
    #[allow(clippy::too_many_arguments)]
    fn step_prolong(
        &mut self,
        f: &mut Self::StepFields,
        begin: u64,
        n: u64,
        table: u64,
        fine_parity: u8,
        fine: &LbmParams,
        coarse: &LbmParams,
    ) -> Result<(), KernelError>;
    /// The covered patches at patch positions `[begin, begin + n)`, children
    /// `Table::Covered[8 table ..]`.
    #[allow(clippy::too_many_arguments)]
    fn step_restrict(
        &mut self,
        f: &mut Self::StepFields,
        begin: u64,
        n: u64,
        table: u64,
        fine_parity: u8,
        coarse_parity: u8,
        fine: &LbmParams,
        coarse: &LbmParams,
    ) -> Result<(), KernelError>;
    /// Refluxing pass `pass` (`LBM_POOL_REFLUX_*`) of pair `pair` over `List::Reflux[begin,
    /// begin + n)`.
    #[allow(clippy::too_many_arguments)]
    fn step_reflux(
        &mut self,
        f: &mut Self::StepFields,
        pair: usize,
        begin: u64,
        n: u64,
        pass: i32,
        arg: i32,
        coarse_parity: u8,
        fine_parity: u8,
        prm: &LbmParams,
    ) -> Result<(), KernelError>;
    /// The conservation after refinement (13.8) over `List::Moves[0, n)`, the moves of one
    /// level that the data move just took, on `F0`; `fine` the parameters of that level,
    /// `coarse` those of the level above.
    fn step_conserve(&mut self, f: &mut Self::StepFields, n: u64, fine: &LbmParams, coarse: &LbmParams) -> Result<(), KernelError>;
    /// `F[from]` -> `F[to]` on the slots `PatchSlots[begin, begin + n)`.
    fn step_copy(&mut self, f: &mut Self::StepFields, begin: u64, n: u64, from: u8, to: u8) -> Result<(), KernelError>;
    /// Waits for the queued passes; returns the fallback cells of the ghosts since the last call.
    fn step_sync(&mut self, f: &mut Self::StepFields) -> Result<u64, KernelError>;
    /// Several devices (13.9): the rows `rows` of `slots`, packed one after the other (the
    /// layout of [`crate::multi::SlotRows`]). The queued passes are done first.
    fn step_gather(&mut self, f: &mut Self::StepFields, rows: Rows, slots: &[u64]) -> Result<Vec<u8>, KernelError>;
    /// The packed rows written into `slots`. The queued passes are done first.
    fn step_scatter(&mut self, f: &mut Self::StepFields, rows: Rows, slots: &[u64], packed: &[u8]) -> Result<(), KernelError>;
    /// The `F[parity]` rows device `sender` pushed into its copies of `slots`: each entry the
    /// sender wrote goes into this device's slot (`lbm/pool_step.h` `merge_takes`).
    fn step_merge(
        &mut self,
        f: &mut Self::StepFields,
        parity: u8,
        sender: u32,
        slots: &[u64],
        packed: &[u8],
    ) -> Result<(), KernelError>;
    /// The fields `move_data` works on (`F0`, M, flags).
    fn move_fields(f: &mut Self::StepFields) -> &mut <Self as MoveExec>::Fields;
}

// ==================== driver

/// The step state of the levels of a node pool.
#[derive(Clone, Debug)]
pub struct MultiStep {
    derived: Derived,
    params: Vec<Params>,
    /// The force state of each level (`docs/spec/force.md` 4): `now` of its next step, `prev`
    /// the half step its stored distributions carry. A level past the end takes level 0's made
    /// at its level when it first appears.
    force: Vec<ForceStep>,
    prm: Vec<LbmParams>,
    storage: Storage,
    reflux: Reflux,
    /// `List::Reflux[iface[k] .. iface[k + 1])` are the interface patches of pair `(k, k + 1)`
    /// that this device owns.
    iface: Vec<u64>,
    /// This device's number in the cuts, and the patches of each role it owns per level.
    device: u32,
    own: Vec<[[u64; 2]; 3]>,
    parity: Vec<u8>,
    steps: u64,
    fallback: u64,
}

impl MultiStep {
    /// The step of the levels `derived` describes (the last derive of `ex`). `params[l]` are
    /// the parameters of level `l` (`lbm_amr::level_params`); levels past the end take the last
    /// entry. Every parity starts at 0. Refluxing: [`Reflux::MassMomentum`].
    pub fn new<E: StepExec>(
        ex: &mut E,
        f: &mut E::StepFields,
        derived: &Derived,
        params: &[Params],
        storage: Storage,
    ) -> Result<Self, KernelError> {
        if params.is_empty() {
            return Err(KernelError::invalid("MultiStep::new: no parameters"));
        }
        let mut ms = MultiStep {
            derived: Derived::default(),
            params: params.to_vec(),
            force: params.iter().map(|p| p.force).collect(),
            prm: Vec::new(),
            storage,
            reflux: Reflux::default(),
            iface: Vec::new(),
            device: 0,
            own: Vec::new(),
            parity: Vec::new(),
            steps: 0,
            fallback: 0,
        };
        ms.prepare(ex, f, derived)?;
        Ok(ms)
    }

    /// Takes the level structure of a new derive (after a regrid, [`MultiStep::align`] first):
    /// parities of new levels are 0, the interface lists, roles and accumulators are rebuilt.
    pub fn prepare<E: StepExec>(&mut self, ex: &mut E, f: &mut E::StepFields, derived: &Derived) -> Result<(), KernelError> {
        let nl = derived.n_levels();
        if self.parity.iter().any(|&p| p != 0) && self.derived.n_levels() > 0 && derived != &self.derived {
            return Err(KernelError::invalid(
                "MultiStep::prepare: a level has parity 1; align before a regrid",
            ));
        }
        self.parity.resize(nl, 0);
        while self.force.len() < nl.max(1) + 1 {
            let f = self.force[0].at_level(self.force.len())?;
            self.force.push(f);
        }
        self.prm = (0..nl.max(1) + 1).map(|l| self.level_prm(l)).collect::<Result<_, _>>()?;
        let mut iface = vec![0u64];
        let mut counts = Vec::new();
        for l in 0..nl.saturating_sub(1) {
            let r = derived.ranges[l];
            let at = *iface.last().unwrap();
            let n = ex.select(
                lbm_kernels::pool_ffi::LBM_POOL_SEL_INTERFACE,
                List::Patches,
                r[0],
                r[1] - r[0],
                List::Reflux,
                at,
            )?;
            counts.push(n);
            iface.push(at + n);
        }
        ex.step_prepare(f, derived, &counts)?;
        let (device, several) = {
            let p = ex.placement();
            (p.device, p.cuts.n_devices() > 1)
        };
        self.own = if several {
            crate::multi::owned_ranges(ex, derived, device)?
        } else {
            derived.ranges.iter().map(|r| [[r[0], r[1]], [r[1], r[2]], [r[2], r[3]]]).collect()
        };
        self.device = device;
        self.iface = iface;
        self.derived = derived.clone();
        Ok(())
    }

    pub fn set_reflux(&mut self, reflux: Reflux) {
        self.reflux = reflux;
    }

    pub fn reflux(&self) -> Reflux {
        self.reflux
    }

    pub fn derived(&self) -> &Derived {
        &self.derived
    }

    /// The buffer of level `l` that holds its current F.
    pub fn parity(&self, l: usize) -> u8 {
        self.parity[l]
    }

    /// Level-0 steps done.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Interface patches of every level pair.
    pub fn interfaces(&self) -> Vec<u64> {
        self.iface.windows(2).map(|w| w[1] - w[0]).collect()
    }

    /// Ghost cells rebuilt so far whose coarse stencil was not complete (`coupling.md` 3.3).
    pub fn fallback_cells(&self) -> u64 {
        self.fallback
    }

    /// This device's number in the cuts (0 on one device).
    pub fn device(&self) -> u32 {
        self.device
    }

    /// The patches of each role this device owns, per level: `[[begin, end); 3]` in the patch
    /// list (real, ghost, covered); every patch on one device.
    pub fn owned(&self) -> &[[[u64; 2]; 3]] {
        &self.own
    }

    /// The patches of level `l` this device owns as `(begin, n)` spans of the patch list,
    /// adjacent roles joined (one span on one device).
    fn spans(&self, l: usize) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for [b, e] in self.own[l] {
            if e <= b {
                continue;
            }
            match out.last_mut() {
                Some(last) if last.0 + last.1 == b => last.1 += e - b,
                _ => out.push((b, e - b)),
            }
        }
        out
    }

    /// `List::Reflux` span of the interface patches of pair `(k, k + 1)`.
    fn iface_span(&self, k: usize) -> (u64, u64) {
        (self.iface[k], self.iface[k + 1] - self.iface[k])
    }

    /// The passes of one level-0 step in order (13.5), with the exchanges between devices
    /// (13.9).
    pub fn schedule(&self) -> Vec<StepOp> {
        schedule_ops(self.derived.n_levels(), self.reflux != Reflux::Off, false)
    }

    /// Queues one pass of the schedule on the patches this device owns (an exchange does
    /// nothing here).
    pub fn run<E: StepExec>(&mut self, ex: &mut E, f: &mut E::StepFields, op: StepOp) -> Result<(), KernelError> {
        match op {
            StepOp::Macro(l) => {
                for (b, n) in self.spans(l) {
                    ex.step_macro(f, b, n, self.parity[l], &self.prm[l])?;
                }
            }
            StepOp::Collide(l) => {
                for (b, n) in self.spans(l) {
                    ex.step_collide(f, b, n, self.parity[l], &self.prm[l])?;
                }
            }
            StepOp::Prolong(l) => {
                let rf = self.derived.ranges[l];
                let [b, e] = self.own[l][1];
                if e > b {
                    let table = self.derived.ghost_off[l] + (b - rf[1]);
                    ex.step_prolong(f, b, e - b, table, self.parity[l], &self.prm[l], &self.prm[l - 1])?;
                }
            }
            StepOp::Flip(l) => {
                self.parity[l] ^= 1;
                self.force_done(l)?;
            }
            StepOp::Fine(l, sub) => {
                let (b, n) = self.iface_span(l - 1);
                let (cp, fp) = (self.parity[l - 1], self.parity[l]);
                ex.step_reflux(f, l - 1, b, n, ffi::LBM_POOL_REFLUX_FINE, sub, cp, fp, &self.prm[l])?;
            }
            StepOp::Coarse(l) => {
                let (b, n) = self.iface_span(l);
                let (cp, fp) = (self.parity[l], self.parity[l + 1]);
                ex.step_reflux(f, l, b, n, ffi::LBM_POOL_REFLUX_COARSE, 0, cp, fp, &self.prm[l])?;
            }
            StepOp::Restrict(l) => self.restrict_level(ex, f, l)?,
            StepOp::Apply(l) => {
                let (b, n) = self.iface_span(l);
                let (cp, fp) = (self.parity[l], self.parity[l + 1]);
                let momentum = (self.reflux == Reflux::MassMomentum) as i32;
                ex.step_reflux(f, l, b, n, ffi::LBM_POOL_REFLUX_APPLY, momentum, cp, fp, &self.prm[l])?;
            }
            // not in the schedule of this step (section 14 only)
            StepOp::Flux(_) | StepOp::Energy(_) | StepOp::Exchange(_) => {}
        }
        Ok(())
    }

    /// Queues the owned covered patches of level `l` from their children.
    pub fn restrict_level<E: StepExec>(&mut self, ex: &mut E, f: &mut E::StepFields, l: usize) -> Result<(), KernelError> {
        let r = self.derived.ranges[l];
        let [b, e] = self.own[l][2];
        if e > b {
            let (cp, fp) = (self.parity[l], self.parity[l + 1]);
            let table = self.derived.cov_off[l] + (b - r[2]);
            ex.step_restrict(f, b, e - b, table, fp, cp, &self.prm[l + 1], &self.prm[l])?;
        }
        Ok(())
    }

    /// Waits for the queued passes (the fallback cells are counted).
    pub fn sync<E: StepExec>(&mut self, ex: &mut E, f: &mut E::StepFields) -> Result<(), KernelError> {
        self.fallback += ex.step_sync(f)?;
        Ok(())
    }

    /// Ends a level-0 step whose passes were run one by one ([`MultiStep::run`]). Levels below
    /// the finest keep the force in step with the others (`docs/spec/force.md` 4).
    pub fn end_step<E: StepExec>(&mut self, ex: &mut E, f: &mut E::StepFields) -> Result<(), KernelError> {
        self.sync(ex, f)?;
        for l in self.derived.n_levels()..self.force.len() {
            self.force_done(l)?;
        }
        self.steps += 1;
        Ok(())
    }

    // ==================== body force: begin (docs/spec/force.md 4)
    /// The parameters of level `l` for the kernels: the given ones (levels past the end take the
    /// last entry) with the level's force state.
    fn level_prm(&self, l: usize) -> Result<LbmParams, KernelError> {
        let mut p = self.params[l.min(self.params.len() - 1)];
        if let Some(f) = self.force.get(l) {
            p.force = *f;
        }
        move_params(&p, self.storage)
    }

    fn refresh_prm(&mut self) -> Result<(), KernelError> {
        for l in 0..self.prm.len() {
            self.prm[l] = self.level_prm(l)?;
        }
        Ok(())
    }

    /// The body force of the coming level-0 steps: level `l` takes `now0` made at its level
    /// ([`Force::at_level`]) after the force its stored distributions carry, which each step of
    /// the level then moves on (`prev <- now` at the end of every step of the level).
    pub fn set_force(&mut self, now0: &Force) -> Result<(), KernelError> {
        for (l, f) in self.force.iter_mut().enumerate() {
            *f = ForceStep::new(&now0.at_level(l), &f.prev, l)?;
        }
        self.refresh_prm()
    }

    /// The force the stored distributions of each level carry (a resumed run, `force.md` 3):
    /// `prev[l]` in the units of level `l`; levels past the end take `prev[0]` made at their
    /// level. The coming step's force stays.
    pub fn set_force_prev(&mut self, prev: &[Force]) -> Result<(), KernelError> {
        let Some(p0) = prev.first() else {
            return Err(KernelError::invalid("MultiStep::set_force_prev: no force"));
        };
        for (l, f) in self.force.iter_mut().enumerate() {
            let at = prev.get(l).copied().unwrap_or_else(|| p0.at_level(l));
            *f = ForceStep::new(&f.now, &at, l)?;
        }
        self.refresh_prm()
    }

    /// The force state of level `l`.
    pub fn force(&self, l: usize) -> ForceStep {
        match self.force.get(l) {
            Some(f) => *f,
            None => self.force[0].at_level(l).unwrap_or(self.force[0]),
        }
    }

    /// The end of a step of level `l`: its stored distributions now carry the step's force.
    fn force_done(&mut self, l: usize) -> Result<(), KernelError> {
        if let Some(f) = self.force.get_mut(l) {
            *f = ForceStep::new(&f.now, &f.now, l)?;
        }
        if l < self.prm.len() {
            self.prm[l] = self.level_prm(l)?;
        }
        Ok(())
    }
    // ==================== body force: end

    /// One step of level 0 with two steps of level 1 inside it, and so on, on the patches this
    /// device owns; complete (synced) when it returns. On several devices the exchanges of the
    /// schedule are needed between the passes: [`crate::devices::step`].
    pub fn step<E: StepExec>(&mut self, ex: &mut E, f: &mut E::StepFields) -> Result<(), KernelError> {
        for op in self.schedule() {
            self.run(ex, f, op)?;
        }
        self.end_step(ex, f)
    }

    /// Before a regrid (13.7, decision S-D2): every level whose current F is `F1` copies it to
    /// `F0`, so that every level holds its state in `F0`. Only level 0 after an odd number of
    /// steps has one. Complete when it returns.
    pub fn align<E: StepExec>(&mut self, ex: &mut E, f: &mut E::StepFields) -> Result<(), KernelError> {
        for l in 0..self.derived.n_levels() {
            if self.parity[l] == 1 {
                for (b, n) in self.spans(l) {
                    ex.step_copy(f, b, n, 1, 0)?;
                }
                self.parity[l] = 0;
            }
        }
        self.sync(ex, f)
    }

    /// Phase (a) on every level (M of the current F), as the data move needs it.
    pub fn macro_all<E: StepExec>(&mut self, ex: &mut E, f: &mut E::StepFields) -> Result<(), KernelError> {
        for l in 0..self.derived.n_levels() {
            for (b, n) in self.spans(l) {
                ex.step_macro(f, b, n, self.parity[l], &self.prm[l])?;
            }
        }
        self.sync(ex, f)
    }

    /// The covered patches of every level from their children, finest pair first (13.7 step 5).
    pub fn restrict_all<E: StepExec>(&mut self, ex: &mut E, f: &mut E::StepFields) -> Result<(), KernelError> {
        let nl = self.derived.n_levels();
        for l in (0..nl.saturating_sub(1)).rev() {
            self.restrict_level(ex, f, l)?;
        }
        self.sync(ex, f)
    }

    /// The data move of a regrid between steps (13.7 steps 3 and 4). Call it after
    /// [`MultiStep::align`], [`MultiStep::macro_all`], the decision, `save_rows`, `restructure`
    /// and `derive` (whose result is `derived`), with the fields raised to the slot capacity and
    /// the flags of the new slots set: the moves of every level as `move_data` makes them, and
    /// after each level's moves, when `conserve`, the conservation of its new children
    /// (13.8). Then `finish`, then [`MultiStep::regrid_end`].
    pub fn regrid_move<E: StepExec>(
        &mut self,
        ex: &mut E,
        f: &mut E::StepFields,
        derived: &Derived,
        conserve: bool,
    ) -> Result<Moved, KernelError> {
        if self.parity.iter().any(|&p| p != 0) {
            return Err(KernelError::invalid("MultiStep::regrid_move: a level has parity 1; align first"));
        }
        let nl = derived.n_levels();
        while self.force.len() < nl + 1 {
            let f = self.force[0].at_level(self.force.len())?;
            self.force.push(f);
        }
        // at a regrid every level's prev is its now (force.md 4)
        let prm: Vec<LbmParams> = (0..=nl).map(|l| self.level_prm(l)).collect::<Result<_, _>>()?;
        let mut out = Moved::default();
        for l in 0..nl {
            let r = derived.ranges[l];
            let n = ex.select(
                lbm_kernels::pool_ffi::LBM_POOL_SEL_MOVED,
                List::Patches,
                r[0],
                r[1] - r[0],
                List::Moves,
                0,
            )?;
            if n == 0 {
                continue;
            }
            out.fallback_cells +=
                ex.move_list(E::move_fields(f), n, &prm[l], &prm[l.saturating_sub(1)], &prm[l + 1])?;
            out.patches += n;
            if conserve && l > 0 {
                ex.step_conserve(f, n, &prm[l], &prm[l - 1])?;
            }
        }
        ex.step_sync(f)?;
        Ok(out)
    }

    /// Ends a regrid after `finish` (13.7 steps 5 and 6): the level structure of `derived`
    /// ([`MultiStep::prepare`]), then every covered patch from its children.
    pub fn regrid_end<E: StepExec>(&mut self, ex: &mut E, f: &mut E::StepFields, derived: &Derived) -> Result<(), KernelError> {
        self.prepare(ex, f, derived)?;
        self.restrict_all(ex, f)
    }

    /// The parameters of every level, as given.
    pub fn params(&self) -> &[Params] {
        &self.params
    }

    pub fn storage(&self) -> Storage {
        self.storage
    }
}
