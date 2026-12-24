//! Several devices stepping one mesh with the compressible step (`docs/spec/amr_pool.md` 14.14).
//! As in [`crate::devices`], every device holds the whole tree and the slots of the patches it
//! needs, runs each pass of the level-0 step ([`CompMultiStep::schedule`]) on the patches it
//! owns, and between the passes the devices exchange what the next pass reads from patches
//! another device owns:
//!
//! * [`Exchange::Macro`]: M (seven rows) of the level, owner to HALO and GSRC;
//! * [`Exchange::Push`]: the `F_dst` a device pushed into its copies, back to the owner, which
//!   takes each entry from the device that computed it (the isothermal merge, C-D14);
//! * [`Exchange::Post`]: the merged `F_dst`, owner to HALO (the face fluxes read the
//!   post-collision values next to a face);
//! * [`Exchange::Faces`]: the face fluxes, owner to HALO (the energy pass and the coarse
//!   refluxing pass read faces stored at a - neighbour);
//! * [`Exchange::Reflux`]: F and the face fluxes of the fine level, owner to RFX;
//! * [`Exchange::Children`]: F, E, A and r of the finer level, owner to CKID.
//!
//! With the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.8) M has an eighth row, `nu~`
//! before the step, which is all a pass reads of another patch's `nu~`; the covered cells take
//! the mean of their children's `nu~`, so [`Exchange::Children`] carries that row too
//! ([`rows_of`]), and so do the move sources of a regrid ([`move_rows`]) and a patch that
//! changes its owner ([`recut_rows_of`], with its wall distance).
//!
//! With the AA layout (14.16) every exchange moves rows of the one buffer `F0`, and a step at
//! parity 0 has no [`Exchange::Push`]: its collision writes only the device's own cells.
//!
//! The lists ([`CompLinks`]) are made once per tree from [`crate::devices::peer_slots`] by the
//! sender and the receiver alike, so slot numbers never leave a device. A regrid adds
//! [`regrid_begin`] (the M of every level and the ghosts rebuilt across devices) and
//! [`move_sources`] (the old rows the moves read, 8.4).
//!
//! Hooks (14.29): the stages of the open boundaries and the walls run at points of the step
//! ([`HookPoint`]: after a pass, after an exchange, at the end) in rounds, each round followed
//! by the exchanges it asks for ([`HookExchange`]): exchanges of the step's lists, or of the
//! hook's own rows. Every device asks the same rounds and exchanges.
//!
//! [`step`] runs every device in its own thread (14.38): at an exchange a device sends its rows
//! and waits only for the rows it receives, so it runs ahead as far as its inputs allow. The
//! drivers between steps ([`restrict_all`], [`regrid_begin`], [`current`], [`move_sources`])
//! exchange with every device stopped ([`exchange`]).

use lbm_kernels::KernelError;

use crate::comp_step::{CompMultiStep, CompRows, CompStepExec, FillWith, WindowAt};
use crate::devices::{Link, peer_slots};
use crate::multi::{NEED_CKID, NEED_GSRC, NEED_HALO, NEED_MSRC, NEED_RFX};
use crate::step::{Exchange, StepOp};

// ==================== device timers: begin (amr_pool.md 14.33)
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

/// Host seconds of the parts of [`step`] since the last [`take_times`] (`amr_pool.md` 14.33):
/// per device the passes it was given (`run`: the CPU computes in it, a GPU only queues its
/// kernels), the waits for its queued work (`sync`: a GPU's own time beyond what ran beside
/// the other devices' passes), its hooks (the wall and open-boundary stages, queued or
/// computed like the passes), the packing of what it sends (`gather`) and the unpacking of
/// what it receives (`scatter`), and the time it waited for the rows of other devices (`wait`,
/// 14.38: each device steps in its own thread); per level the whole time of its passes,
/// exchanges and hooks, as device 0's thread sees it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepTimes {
    /// Level-0 steps counted.
    pub steps: u64,
    /// Seconds in all of [`step`].
    pub total: f64,
    pub run: Vec<f64>,
    pub sync: Vec<f64>,
    pub hooks: Vec<f64>,
    pub gather: Vec<f64>,
    pub scatter: Vec<f64>,
    pub wait: Vec<f64>,
    /// Seconds of the passes, exchanges and hooks of each level.
    pub level: Vec<f64>,
    /// Exchanges (one sender to one receiver) and the bytes they moved.
    pub messages: u64,
    pub bytes: u64,
    /// The windows of load movement (14.40).
    pub transit: crate::transit::TransitTimes,
    /// Seconds of every kind of operation of the schedule, `(device, level, kind)`, while
    /// [`OP_TIMES`] is set (a diagnosis): with its exchange, hooks and waits.
    pub ops: Vec<((usize, usize, &'static str), f64)>,
}

/// Environment variable: the host seconds of every operation of the schedule are kept by
/// device, level and kind ([`StepTimes::ops`]). The passes of a device that queues its work
/// are waited for, so that each has its own time: such a step is slower than others.
pub const OP_TIMES: &str = "LBM_STEP_OPS";

impl StepTimes {
    fn op(&mut self, key: (usize, usize, &'static str), s: f64) {
        match self.ops.iter_mut().find(|(k, _)| *k == key) {
            Some((_, t)) => *t += s,
            None => self.ops.push((key, s)),
        }
    }

    fn at(v: &mut Vec<f64>, i: usize) -> &mut f64 {
        if v.len() <= i {
            v.resize(i + 1, 0.0);
        }
        &mut v[i]
    }
}

static TIMES: Mutex<StepTimes> = Mutex::new(StepTimes {
    steps: 0,
    total: 0.0,
    run: Vec::new(),
    sync: Vec::new(),
    hooks: Vec::new(),
    gather: Vec::new(),
    scatter: Vec::new(),
    wait: Vec::new(),
    level: Vec::new(),
    messages: 0,
    bytes: 0,
    transit: crate::transit::TransitTimes::ZERO,
    ops: Vec::new(),
});

fn timed<T>(f: impl FnOnce() -> T, add: impl FnOnce(&mut StepTimes, f64)) -> T {
    let t0 = Instant::now();
    let r = f();
    let dt = t0.elapsed().as_secs_f64();
    if let Ok(mut t) = TIMES.lock() {
        add(&mut t, dt);
    }
    r
}

/// The times since the last call, and a fresh start.
pub fn take_times() -> StepTimes {
    TIMES.lock().map(|mut t| std::mem::take(&mut *t)).unwrap_or_default()
}

fn op_level(op: StepOp) -> usize {
    match op {
        StepOp::Macro(l)
        | StepOp::Prolong(l)
        | StepOp::Collide(l)
        | StepOp::Flux(l)
        | StepOp::Energy(l)
        | StepOp::Flip(l)
        | StepOp::Fine(l, _)
        | StepOp::Coarse(l)
        | StepOp::Restrict(l)
        | StepOp::Apply(l) => l,
        StepOp::Exchange(x) => x.level(),
    }
}

fn op_kind(op: StepOp) -> &'static str {
    match op {
        StepOp::Macro(_) => "macro",
        StepOp::Prolong(_) => "prolong",
        StepOp::Collide(_) => "collide",
        StepOp::Flux(_) => "flux",
        StepOp::Energy(_) => "energy",
        StepOp::Flip(_) => "flip",
        StepOp::Fine(..) => "reflux fine",
        StepOp::Coarse(_) => "reflux coarse",
        StepOp::Restrict(_) => "restrict",
        StepOp::Apply(_) => "reflux apply",
        StepOp::Exchange(Exchange::Macro(_)) => "x macro",
        StepOp::Exchange(Exchange::Push(_)) => "x push",
        StepOp::Exchange(Exchange::Post(_)) => "x post",
        StepOp::Exchange(Exchange::Faces(_)) => "x faces",
        StepOp::Exchange(Exchange::Reflux(_)) => "x reflux",
        StepOp::Exchange(Exchange::Children(_)) => "x children",
    }
}
// ==================== device timers: end

/// What the drivers of this module need of one device; [`CompDevice`] gives it for a tree
/// and its fields.
pub trait CompStepDevice: Send {
    /// The step state (parities, level structure, the patches this device owns).
    fn state(&self) -> &CompMultiStep;
    /// The NUMA node of this device, if it has one: its step runs on a thread bound there, and
    /// the threads of its passes inherit the binding (amr_pool.md 14.53).
    fn numa_node(&self) -> Option<u32> {
        None
    }
    /// Whether the fields have one F buffer, the AA layout (14.16).
    fn aa(&self) -> bool;
    /// Queues one pass of the schedule on the patches this device owns.
    fn run(&mut self, op: StepOp) -> Result<(), KernelError>;
    /// The part of [`StepOp::Prolong`] of level `l` that the home's passes read, and what the
    /// other parts take ([`CompStepExec::comp_prolong_part`]); None, and nothing done: this
    /// device fills all ghosts of the level at once.
    fn fill_home(&mut self, l: usize) -> Result<Option<FillWith>, KernelError>;
    /// The other ghosts of level `l`, in the order the chunks of a window load them; `done(k)`
    /// when those of chunk `k` are filled.
    fn fill_rest(&mut self, l: usize, with: &FillWith, done: &mut (dyn FnMut(usize) + Send)) -> Result<(), KernelError>;
    /// Ends a level-0 step (waits, counts the step).
    fn end_step(&mut self) -> Result<(), KernelError>;
    /// Queues the owned covered patches of level `l`.
    fn restrict_level(&mut self, l: usize) -> Result<(), KernelError>;
    /// Waits for the queued passes.
    fn sync(&mut self) -> Result<(), KernelError>;
    /// This device's slots of the patches of the patch list `[begin, begin + n)` whose owner
    /// is `from` and that `to` needs for a reason in `mask`.
    fn peer_slots(&mut self, begin: u64, n: u64, from: u32, to: u32, mask: u8) -> Result<Vec<u64>, KernelError>;
    fn gather(&mut self, rows: &[CompRows], slots: &[u64]) -> Result<Vec<u8>, KernelError>;
    fn scatter(&mut self, rows: &[CompRows], slots: &[u64], packed: &[u8]) -> Result<(), KernelError>;
    fn merge(&mut self, parity: u8, sender: u32, slots: &[u64], packed: &[u8]) -> Result<(), KernelError>;
    /// The start of a regrid on this device: `align`, then M of every owned patch. Complete.
    fn align_macro(&mut self) -> Result<(), KernelError>;
    /// Queues M of every owned real and covered patch ([`CompMultiStep::macro_all`]).
    fn macro_all(&mut self) -> Result<(), KernelError>;
    /// Queues the owned ghosts of level `l` rebuilt, then their M ([`CompMultiStep::refresh_level`]).
    fn refresh_level(&mut self, l: usize) -> Result<(), KernelError>;
    /// The fields raised to the slot capacity (after `prepare_moves`).
    fn fit(&mut self) -> Result<(), KernelError>;
    /// The range record of the integer path after the queued passes (14.18).
    fn range_record(&mut self) -> Result<u32, KernelError>;
    /// Clears the range record.
    fn clear_range_record(&mut self) -> Result<(), KernelError>;
    /// This device's slots of the move sources whose (old) owner is `from` and that `to`
    /// needs ([`crate::multi::peer_list`] with [`NEED_MSRC`] over the old patch list).
    fn move_list(&mut self, n_patches: u64, from: u32, to: u32) -> Result<Vec<u64>, KernelError>;
    // ==================== recut: begin (amr_pool.md 14.39)
    /// This device's slots of the patches that change their owner from `from` (the placement's
    /// old cuts) to `to` (its new ones) ([`crate::multi::peer_list`] with [`NEED_MIG`]).
    fn recut_list(&mut self, n_patches: u64, from: u32, to: u32) -> Result<Vec<u64>, KernelError>;
    // ==================== recut: end
    // ==================== load movement: begin (amr_pool.md 14.40)
    /// What [`crate::transit::plan`] needs of the real patches of level `l` this device owns
    /// (after the queued passes).
    fn transit_inputs(&mut self, l: usize) -> Result<crate::transit::TransitInputs, KernelError>;
    /// The roles of the windows of one level, or none of any level
    /// ([`CompStepExec::comp_window_roles`]).
    fn window_roles(&mut self, roles: Option<&crate::transit::WindowRoles>) -> Result<(), KernelError>;
    /// Opens or closes a window ([`CompStepExec::comp_window`]).
    fn window(&mut self, at: WindowAt) -> Result<(), KernelError>;
    /// The buffers of `rows` for the transit thread, after the queued passes.
    fn rows_access(&mut self, rows: &[CompRows]) -> Result<crate::transit::RowsAccess, KernelError>;
    /// The accumulators of the refluxing passes of pair `pair` for the transit thread,
    /// after the queued passes ([`CompStepExec::comp_iface_access`]).
    fn iface_access(&mut self, pair: usize) -> Result<crate::transit::RowsAccess, KernelError>;
    /// The fields for the covered cells of level `l` the buffer restricts in the windows of the
    /// level below, after the queued passes ([`CompStepExec::comp_cover_access`]).
    fn cover_access(&mut self, l: usize) -> Result<Option<crate::transit::CoverAccess>, KernelError>;
    /// `more` more data slots and the fields raised to them, when the pool is one that grows
    /// (the new slots hold no patch). Returns whether it grew.
    fn grow_slots(&mut self, more: u64) -> Result<bool, KernelError>;
    /// `bits` OR-ed into the range record.
    fn range_or(&mut self, bits: u32) -> Result<(), KernelError>;
    // ==================== load movement: end
    /// Refuses a step that does not fit the hooks' state.
    fn check_hooks(&self, _who: &str) -> Result<(), KernelError> {
        Ok(())
    }
    /// Rounds of hook stages at `at`.
    fn hook_rounds(&self, _at: HookPoint) -> u32 {
        0
    }
    /// Queues round `round` of the hook stages at `at`; what the devices exchange after it.
    fn hook(&mut self, at: HookPoint, round: u32) -> Result<Vec<HookExchange>, KernelError> {
        Err(KernelError::invalid(format!("hook {at:?} round {round}: no hooks")))
    }
    /// The packed rows of the hooks' own exchange `tag` from this device to device `to`
    /// (after the queued work; empty: nothing).
    fn hook_send(&mut self, _tag: u32, _to: u32) -> Result<Vec<u8>, KernelError> {
        Ok(Vec::new())
    }
    /// Takes the rows device `from` sent for own exchange `tag`.
    fn hook_receive(&mut self, tag: u32, from: u32, _packed: &[u8]) -> Result<(), KernelError> {
        Err(KernelError::invalid(format!("hook exchange {tag} from device {from}: no hooks")))
    }
    // ==================== own exchange peers: begin (amr_pool.md 14.45, C-D75)
    /// Whether the hooks of this device have rows of their own exchanges for device `to` at
    /// all ([`CompDeviceHook::sends_to`]).
    fn hook_sends(&self, _to: u32) -> bool {
        false
    }
    // ==================== own exchange peers: end
}

/// A point of the step on several devices where hooks run stages (14.29).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookPoint {
    /// After pass `op` on every device, before what follows it in the schedule.
    Pass(StepOp),
    /// After exchange `x` between the devices.
    Exchanged(Exchange),
    /// After the last pass and exchange of the step, before its end.
    End,
}

/// What the devices exchange after a round of hook stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookExchange {
    /// An exchange of the step's lists ([`exchange`]).
    Pool(Exchange),
    /// The hooks' own exchange `tag`: from every device to every other, the rows
    /// [`CompStepDevice::hook_send`] gives.
    Own(u32),
}

/// Stages a device runs at points of a step on several devices (the open boundaries, the
/// walls), on its tree and fields.
pub trait CompDeviceHook<E: CompStepExec> {
    /// Refuses a step that does not fit the hook's state (`who` names the caller).
    fn check_step(&self, ms: &CompMultiStep, who: &str) -> Result<(), KernelError>;
    /// Rounds of stages at `at` (the same on every device).
    fn rounds(&self, ms: &CompMultiStep, at: HookPoint) -> u32;
    /// Queues round `round` at `at`; returns what the devices exchange after it (the same on
    /// every device).
    fn round(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, at: HookPoint, round: u32) -> Result<Vec<HookExchange>, KernelError>;
    /// The packed rows of own exchange `tag` for device `to` (empty: nothing).
    fn send(&mut self, _ex: &mut E, _f: &mut E::CompStepFields, _tag: u32, _to: u32) -> Result<Vec<u8>, KernelError> {
        Ok(Vec::new())
    }
    /// Takes the rows device `from` sent for own exchange `tag`.
    fn receive(&mut self, _ex: &mut E, _f: &mut E::CompStepFields, tag: u32, from: u32, _packed: &[u8]) -> Result<(), KernelError> {
        Err(KernelError::invalid(format!("own exchange {tag} from device {from}: the hook has none")))
    }
    // ==================== own exchange peers: begin (amr_pool.md 14.45, C-D75)
    /// Whether the hook has rows of an own exchange for device `to` at all: the same answer
    /// through a step (it may change at a regrid). `false` promises that [`send`](Self::send)
    /// gives nothing for `to` whatever the tag, so neither device waits for the other at the
    /// hook's own exchanges; a hook with own exchanges says `true` for the devices it sends to.
    fn sends_to(&self, _to: u32) -> bool {
        false
    }
    // ==================== own exchange peers: end

    // ==================== load movement: begin (docs/spec/load_queue.md Q-D7)
    /// Slots of this device's patches of level `l` whose cells the stages read or change without
    /// a bit of the wall mask: a transit buffer runs no stages, so a window computes neither
    /// them nor their neighbours there.
    fn touched(&self, _l: usize) -> Vec<u64> {
        Vec::new()
    }
    // ==================== load movement: end
}

/// No hooks.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoHook;

impl<E: CompStepExec> CompDeviceHook<E> for NoHook {
    fn check_step(&self, _ms: &CompMultiStep, _who: &str) -> Result<(), KernelError> {
        Ok(())
    }

    fn rounds(&self, _ms: &CompMultiStep, _at: HookPoint) -> u32 {
        0
    }

    fn round(&mut self, _ex: &mut E, _f: &mut E::CompStepFields, _ms: &CompMultiStep, at: HookPoint, round: u32) -> Result<Vec<HookExchange>, KernelError> {
        Err(KernelError::invalid(format!("NoHook: round {round} at {at:?}")))
    }
}

/// A hook that may be absent.
impl<E: CompStepExec, H: CompDeviceHook<E>> CompDeviceHook<E> for Option<H> {
    fn check_step(&self, ms: &CompMultiStep, who: &str) -> Result<(), KernelError> {
        self.as_ref().map_or(Ok(()), |h| h.check_step(ms, who))
    }

    fn rounds(&self, ms: &CompMultiStep, at: HookPoint) -> u32 {
        self.as_ref().map_or(0, |h| h.rounds(ms, at))
    }

    fn round(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, at: HookPoint, round: u32) -> Result<Vec<HookExchange>, KernelError> {
        match self {
            Some(h) => h.round(ex, f, ms, at, round),
            None => Err(KernelError::invalid(format!("no hook: round {round} at {at:?}"))),
        }
    }

    fn send(&mut self, ex: &mut E, f: &mut E::CompStepFields, tag: u32, to: u32) -> Result<Vec<u8>, KernelError> {
        self.as_mut().map_or(Ok(Vec::new()), |h| h.send(ex, f, tag, to))
    }

    fn receive(&mut self, ex: &mut E, f: &mut E::CompStepFields, tag: u32, from: u32, packed: &[u8]) -> Result<(), KernelError> {
        match self {
            Some(h) => h.receive(ex, f, tag, from, packed),
            None => Err(KernelError::invalid(format!("no hook: own exchange {tag} from device {from}"))),
        }
    }

    fn sends_to(&self, to: u32) -> bool {
        self.as_ref().is_some_and(|h| h.sends_to(to))
    }

    fn touched(&self, l: usize) -> Vec<u64> {
        self.as_ref().map_or_else(Vec::new, |h| h.touched(l))
    }
}

/// Two hooks: at every point the rounds of the first, then those of the second (the open
/// boundaries before the walls, as on one device). Own exchange `tag` of the first is `2 tag`,
/// of the second `2 tag + 1`.
impl<E: CompStepExec, A: CompDeviceHook<E>, B: CompDeviceHook<E>> CompDeviceHook<E> for (A, B) {
    fn check_step(&self, ms: &CompMultiStep, who: &str) -> Result<(), KernelError> {
        self.0.check_step(ms, who)?;
        self.1.check_step(ms, who)
    }

    fn rounds(&self, ms: &CompMultiStep, at: HookPoint) -> u32 {
        self.0.rounds(ms, at) + self.1.rounds(ms, at)
    }

    fn round(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, at: HookPoint, round: u32) -> Result<Vec<HookExchange>, KernelError> {
        let first = self.0.rounds(ms, at);
        let tagged = |x: Vec<HookExchange>, k: u32| -> Vec<HookExchange> {
            x.into_iter()
                .map(|e| match e {
                    HookExchange::Own(t) => HookExchange::Own(2 * t + k),
                    other => other,
                })
                .collect()
        };
        if round < first {
            Ok(tagged(self.0.round(ex, f, ms, at, round)?, 0))
        } else {
            Ok(tagged(self.1.round(ex, f, ms, at, round - first)?, 1))
        }
    }

    fn send(&mut self, ex: &mut E, f: &mut E::CompStepFields, tag: u32, to: u32) -> Result<Vec<u8>, KernelError> {
        if tag % 2 == 0 { self.0.send(ex, f, tag / 2, to) } else { self.1.send(ex, f, tag / 2, to) }
    }

    fn receive(&mut self, ex: &mut E, f: &mut E::CompStepFields, tag: u32, from: u32, packed: &[u8]) -> Result<(), KernelError> {
        if tag % 2 == 0 {
            self.0.receive(ex, f, tag / 2, from, packed)
        } else {
            self.1.receive(ex, f, tag / 2, from, packed)
        }
    }

    fn sends_to(&self, to: u32) -> bool {
        self.0.sends_to(to) || self.1.sends_to(to)
    }

    fn touched(&self, l: usize) -> Vec<u64> {
        let mut v = self.0.touched(l);
        v.extend(self.1.touched(l));
        v
    }
}

/// A tree, its compressible step fields, its step state and its hooks.
pub struct CompDevice<E: CompStepExec, H: CompDeviceHook<E> = NoHook> {
    pub ex: E,
    pub f: E::CompStepFields,
    pub ms: CompMultiStep,
    pub hook: H,
}

impl<E: CompStepExec + Send, H: CompDeviceHook<E> + Send> CompStepDevice for CompDevice<E, H>
where
    E::CompStepFields: Send,
{
    fn numa_node(&self) -> Option<u32> {
        self.ex.numa_node()
    }

    fn state(&self) -> &CompMultiStep {
        &self.ms
    }

    fn aa(&self) -> bool {
        E::comp_aa(&self.f)
    }

    fn run(&mut self, op: StepOp) -> Result<(), KernelError> {
        self.ms.run(&mut self.ex, &mut self.f, op)
    }

    fn fill_home(&mut self, l: usize) -> Result<Option<FillWith>, KernelError> {
        let with = self.ms.fill_with(l);
        Ok(self.ex.comp_prolong_part(&mut self.f, l, &with, None)?.then_some(with))
    }

    fn fill_rest(&mut self, l: usize, with: &FillWith, done: &mut (dyn FnMut(usize) + Send)) -> Result<(), KernelError> {
        if self.ex.comp_prolong_part(&mut self.f, l, with, Some(done))? {
            return Ok(());
        }
        Err(KernelError::invalid(format!("comp_devices: the ghosts of level {l} have no parts any more")))
    }

    fn end_step(&mut self) -> Result<(), KernelError> {
        self.ms.end_step(&mut self.ex, &mut self.f)
    }

    fn restrict_level(&mut self, l: usize) -> Result<(), KernelError> {
        self.ms.restrict_level(&mut self.ex, &mut self.f, l)
    }

    fn sync(&mut self) -> Result<(), KernelError> {
        self.ms.sync(&mut self.ex, &mut self.f)
    }

    fn peer_slots(&mut self, begin: u64, n: u64, from: u32, to: u32, mask: u8) -> Result<Vec<u64>, KernelError> {
        peer_slots(&mut self.ex, begin, n, from, to, mask)
    }

    fn gather(&mut self, rows: &[CompRows], slots: &[u64]) -> Result<Vec<u8>, KernelError> {
        self.ex.comp_gather(&mut self.f, rows, slots)
    }

    fn scatter(&mut self, rows: &[CompRows], slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
        self.ex.comp_scatter(&mut self.f, rows, slots, packed)
    }

    fn merge(&mut self, parity: u8, sender: u32, slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
        self.ex.comp_merge(&mut self.f, parity, sender, slots, packed)
    }

    fn align_macro(&mut self) -> Result<(), KernelError> {
        self.ms.align(&mut self.ex, &mut self.f)?;
        self.ms.macro_all(&mut self.ex, &mut self.f)
    }

    fn macro_all(&mut self) -> Result<(), KernelError> {
        self.ms.macro_all(&mut self.ex, &mut self.f)
    }

    fn refresh_level(&mut self, l: usize) -> Result<(), KernelError> {
        self.ms.refresh_level(&mut self.ex, &mut self.f, l)
    }

    fn fit(&mut self) -> Result<(), KernelError> {
        self.ex.comp_fit(&mut self.f)
    }

    fn range_record(&mut self) -> Result<u32, KernelError> {
        self.ex.comp_range(&mut self.f)
    }

    fn clear_range_record(&mut self) -> Result<(), KernelError> {
        self.ex.comp_clear_range(&mut self.f)
    }

    fn move_list(&mut self, n_patches: u64, from: u32, to: u32) -> Result<Vec<u64>, KernelError> {
        Ok(crate::multi::peer_list(&mut self.ex, n_patches, from, to, NEED_MSRC)?.1)
    }

    fn recut_list(&mut self, n_patches: u64, from: u32, to: u32) -> Result<Vec<u64>, KernelError> {
        Ok(crate::multi::peer_list(&mut self.ex, n_patches, from, to, crate::multi::NEED_MIG)?.1)
    }

    fn transit_inputs(&mut self, l: usize) -> Result<crate::transit::TransitInputs, KernelError> {
        self.ms.sync(&mut self.ex, &mut self.f)?;
        let mut inp = crate::transit::inputs(&mut self.ex, &mut self.f, &self.ms, l)?;
        inp.not_plain(&self.hook.touched(l));
        Ok(inp)
    }

    fn window_roles(&mut self, roles: Option<&crate::transit::WindowRoles>) -> Result<(), KernelError> {
        self.ex.comp_window_roles(&mut self.f, roles)
    }

    fn window(&mut self, at: WindowAt) -> Result<(), KernelError> {
        self.ex.comp_window(&mut self.f, at)
    }

    fn rows_access(&mut self, rows: &[CompRows]) -> Result<crate::transit::RowsAccess, KernelError> {
        self.ex.comp_rows_access(&mut self.f, rows)
    }

    fn iface_access(&mut self, pair: usize) -> Result<crate::transit::RowsAccess, KernelError> {
        self.ex.comp_iface_access(&mut self.f, pair)
    }

    fn cover_access(&mut self, l: usize) -> Result<Option<crate::transit::CoverAccess>, KernelError> {
        let (parity, prm) = (self.ms.parity(l), *self.ms.params(l));
        self.ex.comp_cover_access(&mut self.f, parity, &prm)
    }

    fn grow_slots(&mut self, more: u64) -> Result<bool, KernelError> {
        if more == 0 || self.ex.slots_fixed() {
            return Ok(false);
        }
        let cap = self.ex.capacity(crate::tree::Pool::Slots)?;
        self.ex.grow(crate::tree::Pool::Slots, cap + more)?;
        self.ex.comp_fit(&mut self.f)?;
        Ok(true)
    }

    fn range_or(&mut self, bits: u32) -> Result<(), KernelError> {
        self.ex.comp_range_or(&mut self.f, bits)
    }

    fn check_hooks(&self, who: &str) -> Result<(), KernelError> {
        self.hook.check_step(&self.ms, who)
    }

    fn hook_rounds(&self, at: HookPoint) -> u32 {
        self.hook.rounds(&self.ms, at)
    }

    fn hook(&mut self, at: HookPoint, round: u32) -> Result<Vec<HookExchange>, KernelError> {
        self.hook.round(&mut self.ex, &mut self.f, &self.ms, at, round)
    }

    fn hook_send(&mut self, tag: u32, to: u32) -> Result<Vec<u8>, KernelError> {
        self.hook.send(&mut self.ex, &mut self.f, tag, to)
    }

    fn hook_receive(&mut self, tag: u32, from: u32, packed: &[u8]) -> Result<(), KernelError> {
        self.hook.receive(&mut self.ex, &mut self.f, tag, from, packed)
    }

    fn hook_sends(&self, to: u32) -> bool {
        self.hook.sends_to(to)
    }
}

/// Exchanges of the compressible step, in list order.
const KINDS: usize = 6;

fn kind(x: Exchange) -> usize {
    match x {
        Exchange::Macro(_) => 0,
        Exchange::Push(_) => 1,
        Exchange::Post(_) => 2,
        Exchange::Faces(_) => 3,
        Exchange::Reflux(_) => 4,
        Exchange::Children(_) => 5,
    }
}

/// The rows of exchange `x` when its level holds its state in `F[parity]` (14.14); with the
/// AA layout (`aa`) the same rows of `F0`, which holds every parity (14.16). With the
/// Spalart-Allmaras model (`sa`) the children also bring their `nu~` (turbulence.md 9.5: the
/// covered cell's mean); the other passes read `nu~` of the step in M. With the k-omega SST model
/// (`sst`, which has the rows of `sa` too; 14.8) the copies of `omega` and of the eddy
/// viscosity go with M, and so do `omega` and `S F2` themselves: a device gives the copies
/// under its wall columns their eddy viscosity of the step, which takes the owner's `S F2`
/// (`put_cell` of the wall stages). The children bring `omega` and `S F2` as well.
pub fn rows_of(x: Exchange, parity: u8, aa: bool, sa: bool, sst: bool) -> Vec<CompRows> {
    if aa {
        return rows_of(x, 0, false, sa, sst)
            .into_iter()
            .map(|r| if let CompRows::F(_) = r { CompRows::F(0) } else { r })
            .collect();
    }
    let mut rows = match x {
        Exchange::Macro(_) => vec![CompRows::M],
        Exchange::Push(_) | Exchange::Post(_) => vec![CompRows::F(1 - parity)],
        Exchange::Faces(_) => vec![CompRows::Flux],
        Exchange::Reflux(_) => vec![CompRows::F(parity), CompRows::Flux],
        Exchange::Children(_) if sa => vec![CompRows::F(parity), CompRows::State, CompRows::Nt],
        Exchange::Children(_) => vec![CompRows::F(parity), CompRows::State],
    };
    if sst {
        match x {
            Exchange::Macro(_) => rows.extend([CompRows::Mt, CompRows::Sst]),
            Exchange::Children(_) => rows.push(CompRows::Sst),
            _ => {}
        }
    }
    rows
}

/// The rows a move reads in the old slots of its sources (14.14, regrid step 3): F0, M, E, A
/// and r.
pub const MOVE_ROWS: [CompRows; 3] = [CompRows::F(0), CompRows::M, CompRows::State];

/// [`MOVE_ROWS`], and with the Spalart-Allmaras model (`sa`) `nu~`: a merged cell takes the
/// mean of its old children's (a new child reads its parent's neighbourhood in M). With the
/// k-omega SST model (`sst`) `omega` and `S F2` for the merged cells and the copies of the
/// macroscopic pass for the new children too.
pub fn move_rows(sa: bool, sst: bool) -> Vec<CompRows> {
    let mut rows = MOVE_ROWS.to_vec();
    if sa {
        rows.push(CompRows::Nt);
    }
    if sst {
        rows.extend([CompRows::Sst, CompRows::Mt]);
    }
    rows
}

/// The exchange lists of one tree (made after every derive): per level and exchange, the
/// non-empty lists between pairs of devices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompLinks {
    levels: Vec<[Vec<Link>; KINDS]>,
}

impl CompLinks {
    /// The lists of exchange `x`.
    pub fn of(&self, x: Exchange) -> &[Link] {
        &self.levels[x.level()][kind(x)]
    }

    /// The rows of every list once (a size for logs).
    pub fn rows(&self) -> u64 {
        self.levels.iter().flatten().flatten().map(|k| k.send.len() as u64).sum()
    }
}

fn check_devices(devs: &[&mut dyn CompStepDevice], who: &str) -> Result<(), KernelError> {
    let Some(first) = devs.first() else {
        return Err(KernelError::invalid(format!("{who}: no device")));
    };
    for (d, dev) in devs.iter().enumerate() {
        if dev.state().device() != d as u32 {
            return Err(KernelError::invalid(format!(
                "{who}: entry {d} is device {}",
                dev.state().device()
            )));
        }
        if dev.state().derived() != first.state().derived() || dev.state().reflux() != first.state().reflux() {
            return Err(KernelError::invalid(format!(
                "{who}: device {d} has another level structure or refluxing"
            )));
        }
        if dev.aa() != first.aa() {
            return Err(KernelError::invalid(format!("{who}: device {d} has another F layout")));
        }
        if dev.state().sa() != first.state().sa() || dev.state().sst() != first.state().sst() {
            return Err(KernelError::invalid(format!(
                "{who}: device {d} differs from device 0 in the Spalart-Allmaras model"
            )));
        }
    }
    Ok(())
}

/// The exchange lists of the devices' current tree; `devs[d]` must be device `d`, each
/// prepared ([`CompMultiStep::prepare`]) for the same derive.
pub fn links(devs: &mut [&mut dyn CompStepDevice]) -> Result<CompLinks, KernelError> {
    check_devices(devs, "comp_devices::links")?;
    // the messages of the new tree have other sizes
    crate::stage::drop_bytes();
    let derived = devs[0].state().derived().clone();
    let nd = devs.len();
    let mut out = CompLinks::default();
    for l in 0..derived.n_levels() {
        let r = derived.ranges[l];
        let (b, n) = (r[0], r[3] - r[0]);
        let mut lv: [Vec<Link>; KINDS] = Default::default();
        for owner in 0..nd {
            for other in 0..nd {
                if owner == other {
                    continue;
                }
                let (o, h) = (owner as u32, other as u32);
                // one pair of lists per need mask; Push, Post and Faces share the HALO lists
                for (mask, kinds) in [
                    (NEED_HALO | NEED_GSRC, &[Exchange::Macro(l)][..]),
                    (NEED_HALO, &[Exchange::Push(l), Exchange::Post(l), Exchange::Faces(l)][..]),
                    (NEED_RFX, &[Exchange::Reflux(l)][..]),
                    (NEED_CKID, &[Exchange::Children(l)][..]),
                ] {
                    let at_owner = devs[owner].peer_slots(b, n, o, h, mask)?;
                    let at_other = devs[other].peer_slots(b, n, o, h, mask)?;
                    if at_owner.len() != at_other.len() {
                        return Err(KernelError::invalid(format!(
                            "comp_devices::links: level {l} mask {mask:#x}: device {owner} lists {} patches for {other}, which lists {}",
                            at_owner.len(),
                            at_other.len()
                        )));
                    }
                    if at_owner.is_empty() {
                        continue;
                    }
                    for &x in kinds {
                        // the pushed rows go from the holder of the copies to the owner
                        lv[kind(x)].push(match x {
                            Exchange::Push(_) => Link {
                                from: h,
                                to: o,
                                send: at_other.clone(),
                                recv: at_owner.clone(),
                            },
                            _ => Link {
                                from: o,
                                to: h,
                                send: at_owner.clone(),
                                recv: at_other.clone(),
                            },
                        });
                    }
                }
            }
        }
        out.levels.push(lv);
    }
    Ok(out)
}

/// Exchange `x` between the devices (every device's queued passes done first). With the AA
/// layout a push at parity 0 is nothing: the collision wrote no copy (14.16).
pub fn exchange(devs: &mut [&mut dyn CompStepDevice], links: &CompLinks, x: Exchange) -> Result<(), KernelError> {
    let list = links.of(x);
    if list.is_empty() {
        return Ok(());
    }
    let parity = devs[0].state().parity(x.level());
    let aa = devs[0].aa();
    if aa && parity == 0 && matches!(x, Exchange::Push(_)) {
        return Ok(());
    }
    for (i, d) in devs.iter_mut().enumerate() {
        timed(|| d.sync(), |t, s| *StepTimes::at(&mut t.sync, i) += s)?;
    }
    let rows = rows_of(x, parity, aa, devs[0].state().sa(), devs[0].state().sst());
    let merge_into = if aa { 0 } else { 1 - parity };
    for k in list {
        let (from, to_i) = (k.from as usize, k.to as usize);
        let packed = timed(|| devs[from].gather(&rows, &k.send), |t, s| *StepTimes::at(&mut t.gather, from) += s)?;
        let to = &mut devs[to_i];
        timed(
            || match x {
                Exchange::Push(_) => to.merge(merge_into, k.from, &k.recv, &packed),
                _ => to.scatter(&rows, &k.recv, &packed),
            },
            |t, s| {
                *StepTimes::at(&mut t.scatter, to_i) += s;
                t.messages += 1;
                t.bytes += packed.len() as u64;
            },
        )?;
    }
    Ok(())
}

/// One level-0 step on every device (14.38): each device in its own thread runs the passes of
/// the schedule in order on the patches it owns, its hooks after every pass, every exchange and
/// at the end (14.29), and at an exchange sends its rows and waits only for the rows it
/// receives, so a device runs ahead as far as the rows it needs allow (a GPU with the finer
/// levels steps them while the CPU steps level 0). Every device computes what [`exchange`]
/// between the passes gives. `devs[d]` is device `d`; `links` the lists of the current tree
/// ([`links`]). One device steps in the calling thread.
pub fn step(devs: &mut [&mut dyn CompStepDevice], links: &CompLinks) -> Result<(), KernelError> {
    step_transit(devs, links, &mut [])
}

// ==================== load movement: begin (amr_pool.md 14.40)
/// One lane of load movement: in every window, patches of device `home` are computed in a
/// transit buffer (on any device) by a thread of its own and come back.
pub struct Lane {
    /// The device whose patches move.
    pub home: usize,
    /// The buffers: each takes the next chunk of a window when it has room for one
    /// (docs/spec/load_queue.md Q-D26). One at least.
    pub execs: Vec<Box<dyn crate::transit::TransitExec>>,
    /// Threads of the row copies of the home's thread (before and after its passes).
    pub threads: usize,
    // ==================== async load movement: begin (amr_pool.md 14.42, C-D69)
    /// Threads of the row copies of the buffers' threads, all together, which run beside the
    /// passes of the devices: `threads` unless set otherwise.
    pub buffer_threads: usize,
    // ==================== async load movement: end
    /// The plan of the windows of every level (one empty plan while there is none): never empty.
    plans: Vec<crate::transit::TransitPlan>,
    // ==================== side rows: begin (amr_pool.md 14.50, C-D81)
    /// Host memory for the rows of the plans that wait outside the home's fields: one window is
    /// open at a time, so the plans share it.
    side: Option<crate::transit::SideRows>,
    /// Bytes of side rows the host did not give the last plan, which was then made anew
    /// without side rows.
    side_refused: u64,
    // ==================== side rows: end
}

impl Lane {
    /// A lane without a plan: nothing moves until [`plan_lane`].
    pub fn new(home: usize, exec: Box<dyn crate::transit::TransitExec>, threads: usize) -> Self {
        Lane {
            home,
            execs: vec![exec],
            threads,
            buffer_threads: threads,
            plans: vec![Default::default()],
            side: None,
            side_refused: 0,
        }
    }

    /// Slots of the smallest of the buffers: the most patches a chunk loads.
    pub fn capacity(&self) -> u64 {
        self.execs.iter().map(|e| e.capacity()).min().unwrap_or(0)
    }

    /// The rows the buffers carry.
    pub fn rows(&self) -> crate::transit::TransitRows {
        self.execs.first().map_or_else(Default::default, |e| e.rows())
    }

    /// The plan of the finest level of the current patch list.
    pub fn plan(&self) -> &crate::transit::TransitPlan {
        self.plans.last().expect("a lane has a plan")
    }

    /// The plans of every level of the current patch list (one empty plan before the first
    /// [`plan_lane`]).
    pub fn plans(&self) -> &[crate::transit::TransitPlan] {
        &self.plans
    }

    /// Drops the plans (before a regrid, which takes the free slots their rows wait in) and
    /// gives back the memory of their side rows: nothing moves until the next [`plan_lane`].
    pub fn release(&mut self) {
        self.plans = vec![Default::default()];
        self.side = None;
    }

    // ==================== side rows: begin (amr_pool.md 14.50, C-D81)
    /// Bytes of host memory the lane holds for the rows that wait outside the home's fields.
    pub fn side_bytes(&self) -> u64 {
        self.side.as_ref().map_or(0, |s| s.bytes())
    }

    /// Bytes of side rows the host did not give the last plan (0: it gave them, or none were
    /// asked for).
    pub fn side_refused(&self) -> u64 {
        self.side_refused
    }
    // ==================== side rows: end
}

/// [`plan_lane_levels`] for the windows of the finest level alone: at most `max_moved` of its
/// patches move. Nothing moves on a tree of one level.
pub fn plan_lane(devs: &mut [&mut dyn CompStepDevice], links: &CompLinks, lane: &mut Lane, max_moved: u64, side_bytes: u64) -> Result<(), KernelError> {
    let nl = devs.first().map_or(0, |d| d.state().derived().n_levels());
    let mut most = vec![0; nl];
    if nl > 1 {
        most[nl - 1] = max_moved;
    }
    plan_lane_levels(devs, links, lane, &most, side_bytes)
}

/// Plans the lane for the current tree (after every derive, with its [`links`]): at most
/// `max_moved[l]` patches of level `l` that the home owns, in chunks that fit the lane's
/// buffer, and their roles in the windows of the level on the home. Nothing moves without the AA
/// layout, or when no patch may move ([`crate::transit::plan`]). The rows that wait during a
/// window lie in the slots of the home's fields that hold no patch now (one window is open at a
/// time, so every level uses the same slots): the plans are good until the next derive. Those
/// that find no slot lie in at most `side_bytes` bytes of host memory that the lane takes for
/// them until [`Lane::release`] (14.50), when the home's rows are in host memory.
pub fn plan_lane_levels(devs: &mut [&mut dyn CompStepDevice], links: &CompLinks, lane: &mut Lane, max_moved: &[u64], side_bytes: u64) -> Result<(), KernelError> {
    let who = "comp_devices::plan_lane";
    check_devices(devs, who)?;
    if lane.home >= devs.len() {
        return Err(KernelError::invalid(format!("{who}: home {} of {} devices", lane.home, devs.len())));
    }
    let dev = &mut *devs[lane.home];
    let nl = dev.state().derived().n_levels();
    if links.levels.len() != nl || max_moved.len() != nl {
        return Err(KernelError::invalid(format!("{who}: the lists are of another tree")));
    }
    lane.release();
    lane.side_refused = 0;
    dev.window_roles(None)?;
    if max_moved.iter().all(|&m| m == 0) || !dev.aa() {
        return Ok(());
    }
    // with the Spalart-Allmaras model nu~ and the wall distance move with the patches
    // (turbulence.md 9.6): the buffer is made for the rows of the run
    let rows = crate::transit::TransitRows {
        sa: dev.state().sa(),
        sst: dev.state().sst(),
    };
    if let Some(e) = lane.execs.iter().find(|e| e.rows() != rows) {
        return Err(KernelError::invalid(format!("{who}: a buffer carries the rows {:?}, the home steps with {rows:?}", e.rows())));
    }
    // side rows are host memory beside rows in host memory (14.50)
    let in_host = dev.rows_access(rows.down_rows())?.in_host();
    let side_bytes = if in_host { side_bytes } else { 0 };
    let (me, cap) = (lane.home as u32, lane.capacity());
    let buffers = lane.execs.len();
    let mut plans: Vec<crate::transit::TransitPlan> = vec![Default::default(); nl];
    // the rows the side memory has for the plans so far: in all, and held results
    let need = |plans: &[crate::transit::TransitPlan]| {
        let held = plans.iter().map(|p| p.side_held).max().unwrap_or(0);
        (plans.iter().map(|p| p.side_rows()).max().unwrap_or(0) - held, held)
    };
    // the finest level first: it has the most windows
    for l in (0..nl).rev().filter(|&l| max_moved[l] > 0) {
        plans[l] = plan_level(dev, links, me, l, cap, max_moved[l], side_bytes, buffers)?;
        let (kept, held) = need(&plans);
        if crate::transit::SideRows::bytes_of(rows, kept, held) > side_bytes {
            // the memory for the rows of both plans is more than either asks for
            plans[l] = plan_level(dev, links, me, l, cap, max_moved[l], 0, buffers)?;
        }
    }
    // ==================== side rows: begin (amr_pool.md 14.50, C-D81)
    let (kept, held) = need(&plans);
    if kept + held > 0 {
        match crate::transit::SideRows::new(rows, kept, held) {
            Ok(side) => lane.side = Some(side),
            Err(_) => {
                // the host does not give the memory: the plans the free slots alone allow
                lane.side_refused = crate::transit::SideRows::bytes_of(rows, kept, held);
                for l in (0..nl).filter(|&l| plans[l].side_rows() > 0).collect::<Vec<_>>() {
                    plans[l] = plan_level(dev, links, me, l, cap, max_moved[l], 0, buffers)?;
                }
            }
        }
    }
    // ==================== side rows: end
    for p in plans.iter().filter(|p| !p.is_empty()) {
        dev.window_roles(Some(&p.roles()))?;
    }
    lane.plans = plans;
    Ok(())
}

/// The plan of the windows of level `l` of device `me` ([`crate::transit::plan`]). A pool that
/// grows does so for the rows that wait as it does for a regrid.
#[allow(clippy::too_many_arguments)]
fn plan_level(
    dev: &mut dyn CompStepDevice,
    links: &CompLinks,
    me: u32,
    l: usize,
    capacity: u64,
    max_moved: u64,
    side_bytes: u64,
    buffers: usize,
) -> Result<crate::transit::TransitPlan, KernelError> {
    let inp = dev.transit_inputs(l)?;
    // the slots of the home in the exchanges inside a window: that of the refluxing lies in the
    // windows of two steps alone (load_queue.md Q-D7), that of the children too when the home
    // restricts before the window ends (Q-D21)
    let mut barred = Vec::new();
    let all = [
        Exchange::Macro(l),
        Exchange::Push(l),
        Exchange::Post(l),
        Exchange::Faces(l),
        Exchange::Reflux(l),
        Exchange::Children(l),
    ];
    for x in all {
        if matches!(x, Exchange::Reflux(_)) && inp.steps != 2 || matches!(x, Exchange::Children(_)) && (inp.steps != 2 || inp.covers.is_empty()) {
            continue;
        }
        for k in links.of(x) {
            if k.from == me {
                barred.extend_from_slice(&k.send);
            }
            if k.to == me {
                barred.extend_from_slice(&k.recv);
            }
        }
    }
    let plan = crate::transit::plan(l, &inp, &barred, capacity, max_moved, side_bytes, buffers)?;
    if plan.short && dev.grow_slots(plan.wanted - plan.free)? {
        let inp = dev.transit_inputs(l)?;
        return crate::transit::plan(l, &inp, &barred, capacity, max_moved, side_bytes, buffers);
    }
    Ok(plan)
}

/// The home's end of a lane during a step.
struct HomeEnd<'a> {
    /// The plans by level.
    plans: &'a [crate::transit::TransitPlan],
    /// The side rows of the plans (14.50).
    side: Option<&'a crate::transit::SideRows>,
    threads: usize,
    /// One end a buffer: the jobs, the level of the window and its rows, and the answers.
    buffers: Vec<BufferEnd>,
    /// The level whose window is open, and its job: a home that stops takes the buffers with it.
    open: Option<(usize, crate::transit::Holder)>,
    /// When the open window began.
    since: Instant,
    /// The level whose ghosts are filled for the home alone, until its window opens (Q-D22).
    fill: Option<(usize, FillWith)>,
    /// The passes of the open window are done; the window ends after the restriction of the
    /// level above (Q-D21).
    stepped: bool,
}

/// The home's ends of the channels of one buffer.
struct BufferEnd {
    tx: Sender<(usize, std::sync::Arc<crate::transit::WindowJob>)>,
    rx: Receiver<Result<WindowDone, KernelError>>,
}

/// What the buffer's thread hands back at the end of a window.
struct WindowDone {
    range: u32,
}

/// The thread of a buffer of a lane: one window after the other until the home's thread ends.
fn transit_thread(
    exec: &mut dyn crate::transit::TransitExec,
    plans: &[crate::transit::TransitPlan],
    threads: usize,
    rx: Receiver<(usize, std::sync::Arc<crate::transit::WindowJob>)>,
    tx: Sender<Result<WindowDone, KernelError>>,
) {
    while let Ok((l, job)) = rx.recv() {
        // (the home does not wait for a buffer that failed)
        let hold = crate::transit::Holder(job.clone());
        let mut tt = crate::transit::TransitTimes::default();
        // SAFETY: until it has this thread's answer, the home's thread runs only the passes
        // and exchanges of the window with the plan's roles (window_begin, window_end).
        let r = unsafe { crate::transit::window_work(exec, &plans[l], &job, threads, &mut tt) };
        if let Ok(mut t) = TIMES.lock() {
            t.transit.add(&tt);
        }
        let failed = r.is_err();
        if !failed {
            hold.done();
        }
        let out = r.map(|range| WindowDone { range });
        if tx.send(out).is_err() || failed {
            break;
        }
    }
}

/// The start of a window of level `l` on the home's thread: the rows the home's passes will
/// change are kept, the buffer's thread starts, the home's passes take the window's roles. Then
/// the ghosts that wait for the window are filled, chunk after chunk (Q-D22); the seconds of that.
fn window_begin(dev: &mut dyn CompStepDevice, h: &mut HomeEnd, me: usize, l: usize) -> Result<f64, KernelError> {
    let who = "comp_devices::step_transit";
    let plan = &h.plans[l];
    let parity = dev.state().parity(l);
    if !dev.aa() || (plan.steps == 2 && parity != 0) {
        return Err(KernelError::invalid(format!(
            "{who}: device {me}: a window of {} steps of level {l} at parity {parity} (load movement needs the AA layout, and parity 0 at the start of two steps)",
            plan.steps
        )));
    }
    h.since = Instant::now();
    // the roles first: without them (a prepare since the plan) nothing may start
    dev.window(WindowAt::Open(l))?;
    let access = dev.rows_access(plan.rows.down_rows())?.with_side(h.side, plan.side_kept, plan.side_held)?;
    // SAFETY: the fields of this device, whose passes are done (rows_access waited); no other
    // thread uses them now, and the plan is of their patch list (a prepare drops the roles).
    timed(
        || unsafe { crate::transit::snapshot(&access, plan, h.threads) },
        |t, s| t.transit.snapshot += s,
    )?;
    // the level above is past its step: what its restriction takes is final (Q-D13)
    let ms = dev.state();
    let win = crate::transit::WindowSteps {
        parity,
        n: plan.steps,
        prm: ms.window_params(l)?,
        above: if plan.covers.is_empty() { None } else { Some((*ms.params(l - 1), ms.subunits(l))) },
    };
    let covers = if plan.covers.is_empty() { None } else { dev.cover_access(l - 1)? };
    let fine = if plan.ifaces.is_empty() { None } else { Some(dev.iface_access(l - 1)?) };
    let coarse = if plan.coarse.is_empty() { None } else { Some(dev.iface_access(l)?) };
    let fill = h.fill.take().filter(|(of, _)| *of == l);
    let job = std::sync::Arc::new(crate::transit::WindowJob {
        access,
        fine,
        coarse,
        covers,
        win,
        queue: crate::transit::ChunkQueue::new(plan, fill.is_none()),
    });
    h.open = Some((l, crate::transit::Holder(job.clone())));
    for b in &h.buffers {
        b.tx.send((l, job.clone()))
            .map_err(|_| KernelError::invalid(format!("{who}: the transit thread of device {me} stopped {PEER_STOPPED}")))?;
    }
    h.stepped = false;
    let t0 = Instant::now();
    if let Some((_, with)) = fill {
        let mut done = |_| job.queue.fill();
        timed(
            || dev.fill_rest(l, &with, &mut done),
            |t, s| {
                *StepTimes::at(&mut t.run, me) += s;
                t.transit.ghosts += s;
            },
        )?;
    }
    Ok(t0.elapsed().as_secs_f64())
}

/// Whether the window of level `l` ends before `op`. One of two steps (the finest level) ends
/// at the exchange of the children, or after the restriction of the level above when the home's
/// part of it needs nothing of the buffer (Q-D21); one of a single step after the last pass of the
/// step that reads the patches' neighbours: the ghosts of the level below are filled from the
/// results (docs/spec/load_queue.md Q-D7).
fn window_ends(op: StepOp, l: usize, plan: &crate::transit::TransitPlan, stepped: &mut bool) -> bool {
    if plan.steps != 2 {
        return op == StepOp::Prolong(l + 1) || op == StepOp::Flip(l);
    }
    if op == StepOp::Exchange(Exchange::Children(l)) {
        *stepped = true;
        return !plan.restricts_open();
    }
    *stepped && op != StepOp::Restrict(l - 1)
}

/// The end of the window of level `l` on the home's thread, whose passes are done: it waits for
/// the buffers, and meanwhile puts back the results that waited for its passes.
fn window_end(dev: &mut dyn CompStepDevice, h: &mut HomeEnd, me: usize, l: usize) -> Result<(), KernelError> {
    let who = "comp_devices::step_transit";
    let plan = &h.plans[l];
    let stopped = || KernelError::invalid(format!("{who}: the transit thread of device {me} stopped {PEER_STOPPED}"));
    let Some((_, hold)) = h.open.take() else {
        return Err(KernelError::invalid(format!("{who}: device {me} ends a window that is not open")));
    };
    // the home's own passes of the window are queued: they are done when the rows are asked
    // for, which the time of the open window counts
    let access = dev.rows_access(plan.rows.down_rows())?.with_side(h.side, plan.side_kept, plan.side_held)?;
    let open = h.since.elapsed().as_secs_f64();
    let mut range = 0;
    let mut failed: Option<KernelError> = None;
    let (mut wait, mut commit, mut seen) = (0.0, 0.0, 0);
    loop {
        let t0 = Instant::now();
        let mut chunks = hold.0.queue.arrivals(seen);
        let t1 = Instant::now();
        wait += (t1 - t0).as_secs_f64();
        if chunks.is_empty() {
            break;
        }
        seen += chunks.len();
        // SAFETY: the fields of this device, whose passes are done; every chunk has read its
        // rows, and the results of these chunks are home.
        unsafe { crate::transit::commit(&access, plan, &mut chunks, h.threads) }?;
        commit += t1.elapsed().as_secs_f64();
    }
    let t0 = Instant::now();
    for b in &h.buffers {
        match b.rx.recv().map_err(|_| stopped()).and_then(|r| r) {
            Ok(done) => range |= done.range,
            // the error of the buffer that failed, not of those that stopped after it
            Err(e) if failed.as_ref().is_none_or(|f| f.message.contains(PEER_STOPPED)) => failed = Some(e),
            Err(_) => {}
        }
    }
    if let Some(e) = failed {
        return Err(e);
    }
    wait += t0.elapsed().as_secs_f64();
    drop(hold);
    if let Ok(mut t) = TIMES.lock() {
        t.transit.open += open;
        t.transit.wait += wait;
        t.transit.commit += commit;
        t.transit.level(l, &crate::transit::LevelTimes {
            windows: 1,
            moved: plan.moved(),
            loaded: plan.loaded(),
            open,
            wait,
        });
    }
    dev.window(WindowAt::Shut)?;
    dev.range_or(range)?;
    h.stepped = false;
    Ok(())
}

/// [`step`] with load movement (14.40): in every window (the two sub-steps of the finest level
/// between two steps of the level above, one step of any other level) the patches of each lane's
/// plan of the level are computed in the lane's buffer instead of on their home, with the same
/// bits. A lane without a plan moves nothing; a lane's plans are those of the current tree
/// ([`plan_lane_levels`] after every derive).
pub fn step_transit(devs: &mut [&mut dyn CompStepDevice], links: &CompLinks, lanes: &mut [Lane]) -> Result<(), KernelError> {
    let who = "comp_devices::step";
    check_devices(devs, who)?;
    let nl = devs[0].state().derived().n_levels();
    if links.levels.len() != nl {
        return Err(KernelError::invalid("comp_devices::step: the lists are of another tree"));
    }
    for d in devs.iter() {
        d.check_hooks(who)?;
    }
    let start = Instant::now();
    let ops = devs[0].state().schedule();
    // ==================== own exchange peers: begin (amr_pool.md 14.45, C-D75)
    let nd = devs.len();
    // LBM_OWN_EXCHANGE_ALL: every device passes every other a message at every own exchange,
    // as before C-D75 (a measurement)
    let all = std::env::var_os("LBM_OWN_EXCHANGE_ALL").is_some();
    let own: Vec<Vec<bool>> = devs.iter().map(|d| (0..nd).map(|to| all || d.hook_sends(to as u32)).collect()).collect();
    let mut wires = wires(&own);
    // ==================== own exchange peers: end
    let mut ends: Vec<Option<HomeEnd>> = (0..devs.len()).map(|_| None).collect();
    let mut workers = Vec::new();
    for lane in lanes.iter_mut().filter(|l| l.plans.iter().any(|p| !p.is_empty())) {
        if lane.home >= devs.len() || ends[lane.home].is_some() || lane.plans.len() != nl {
            return Err(KernelError::invalid(format!(
                "{who}: a lane of device {} with plans of {} levels ({} devices, {nl} levels, one lane per device)",
                lane.home,
                lane.plans.len(),
                devs.len()
            )));
        }
        let Lane {
            home,
            execs,
            threads,
            buffer_threads,
            plans,
            side,
            ..
        } = lane;
        let plans = &**plans;
        // (the buffers share the threads of the copies)
        let each = (*buffer_threads / execs.len().max(1)).max(1);
        let mut buffers = Vec::new();
        for exec in execs.iter_mut() {
            let (tx, job_rx) = channel();
            let (done_tx, rx) = channel();
            buffers.push(BufferEnd { tx, rx });
            workers.push((&mut **exec, plans, each, job_rx, done_tx));
        }
        ends[*home] = Some(HomeEnd {
            plans,
            side: side.as_ref(),
            threads: *threads,
            buffers,
            open: None,
            since: Instant::now(),
            fill: None,
            stepped: false,
        });
    }
    let results: Vec<Result<(), KernelError>> = if devs.len() == 1 && workers.is_empty() {
        // on the calling thread, bound to the device's node for the step and given back after
        let _bound = devs[0]
            .numa_node()
            .and_then(|n| crate::numa::bind_thread(n).ok());
        vec![device_step(&mut *devs[0], links, &ops, &mut wires[0], None)]
    } else {
        std::thread::scope(|s| {
            let transit: Vec<_> = workers
                .into_iter()
                .map(|(exec, plans, threads, rx, tx)| s.spawn(move || transit_thread(exec, plans, threads, rx, tx)))
                .collect();
            let handles: Vec<_> = devs
                .iter_mut()
                .zip(wires)
                .zip(ends)
                .map(|((dev, mut wire), mut end)| {
                    let ops = &ops;
                    // the wire goes with the thread: a device that stops drops its ends, and
                    // a peer waiting for it stops too (the lane's end likewise)
                    s.spawn(move || {
                        // the threads of the device's passes inherit the binding (14.53)
                        let _bound = dev
                            .numa_node()
                            .and_then(|n| crate::numa::bind_thread(n).ok());
                        device_step(&mut **dev, links, ops, &mut wire, end.as_mut())
                    })
                })
                .collect();
            let mut out: Vec<Result<(), KernelError>> = handles
                .into_iter()
                .enumerate()
                .map(|(d, h)| {
                    h.join().unwrap_or_else(|_| Err(KernelError::invalid(format!("comp_devices::step: the thread of device {d} panicked"))))
                })
                .collect();
            for h in transit {
                if h.join().is_err() {
                    out.push(Err(KernelError::invalid("comp_devices::step: a transit thread panicked")));
                }
            }
            out
        })
    };
    // the error of the device that stopped first, not of the peers that stopped after it
    let mut first = None;
    for r in results {
        if let Err(e) = r {
            if !e.message.contains(PEER_STOPPED) {
                return Err(e);
            }
            first.get_or_insert(e);
        }
    }
    if let Some(e) = first {
        return Err(e);
    }
    if let Ok(mut t) = TIMES.lock() {
        t.steps += 1;
        t.total += start.elapsed().as_secs_f64();
    }
    Ok(())
}
// ==================== load movement: end

// ==================== device threads: begin (amr_pool.md 14.38)
/// A message between two device threads: the exchange it belongs to (its number in the
/// step and what it is) and the packed rows.
struct Msg {
    seq: u64,
    what: HookExchange,
    packed: Vec<u8>,
}

/// One device's ends of the channels of a step: `tx[p]` to device `p`, `rx[p]` from it, and
/// the number of the exchange the device is at (every device counts the same exchanges).
struct Wire {
    me: usize,
    tx: Vec<Option<Sender<Msg>>>,
    rx: Vec<Option<Receiver<Msg>>>,
    seq: u64,
    // ==================== own exchange peers: begin (amr_pool.md 14.45, C-D75)
    /// `own_out[p]`: the hooks of this device have rows of their own exchanges for device `p`;
    /// `own_in[p]`: those of device `p` have rows for this one
    /// ([`CompStepDevice::hook_sends`], asked of every device before the step).
    own_out: Vec<bool>,
    own_in: Vec<bool>,
    // ==================== own exchange peers: end
}

/// The mark of the error of a device whose peer stopped first.
pub(crate) const PEER_STOPPED: &str = "(the peer stopped first)";

/// The least wait [`Wire::recv`] reports (`LBM_STEP_WAITS`, seconds), if any.
static WAIT_TRACE: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();

/// The channels of the devices, one wire per device; `own[from][to]`: the hooks of device
/// `from` have rows of their own exchanges for device `to`.
fn wires(own: &[Vec<bool>]) -> Vec<Wire> {
    let n = own.len();
    let mut out: Vec<Wire> = (0..n)
        .map(|me| Wire {
            me,
            tx: (0..n).map(|_| None).collect(),
            rx: (0..n).map(|_| None).collect(),
            seq: 0,
            own_out: own[me].clone(),
            own_in: (0..n).map(|from| own[from][me]).collect(),
        })
        .collect();
    for from in 0..n {
        for to in 0..n {
            if from != to {
                let (tx, rx) = channel();
                out[from].tx[to] = Some(tx);
                out[to].rx[from] = Some(rx);
            }
        }
    }
    out
}

impl Wire {
    fn send(&self, to: usize, what: HookExchange, packed: Vec<u8>) -> Result<(), KernelError> {
        let me = self.me;
        self.tx[to].as_ref().expect("a peer").send(Msg { seq: self.seq, what, packed }).map_err(|_| {
            KernelError::invalid(format!("comp_devices: device {to} stopped before device {me} sent it {what:?} {PEER_STOPPED}"))
        })
    }

    /// The rows device `from` sent for `what` (the time spent waiting for them counted).
    fn recv(&self, from: usize, what: HookExchange) -> Result<Vec<u8>, KernelError> {
        let me = self.me;
        // LBM_STEP_WAITS=<seconds>: every wait at least that long, on stderr (a measurement)
        let since = Instant::now();
        let m = timed(
            || self.rx[from].as_ref().expect("a peer").recv(),
            |t, s| *StepTimes::at(&mut t.wait, me) += s,
        );
        if let Some(least) = *WAIT_TRACE.get_or_init(|| std::env::var("LBM_STEP_WAITS").ok().and_then(|v| v.parse::<f64>().ok())) {
            let s = since.elapsed().as_secs_f64();
            if s >= least {
                eprintln!("comp_devices: device {me} waited {s:.3} s for {what:?} of device {from} (exchange {})", self.seq);
            }
        }
        let m = m
        .map_err(|_| KernelError::invalid(format!("comp_devices: device {from} stopped before sending {what:?} to device {me} {PEER_STOPPED}")))?;
        if m.seq != self.seq || m.what != what {
            return Err(KernelError::invalid(format!(
                "comp_devices: device {from} sent {:?} (exchange {}) where device {me} waits for {what:?} (exchange {}): the devices ask for different exchanges",
                m.what, m.seq, self.seq
            )));
        }
        Ok(m.packed)
    }
}

/// Exchange `x` of one device's thread: its rows to every receiver of the lists, then the rows
/// of every sender in the order of the lists. A device sends its owned rows (its copies' pushed
/// rows for [`Exchange::Push`]) and receives into others, so its sends and receives of one
/// exchange do not touch the same rows, and the result is the one of [`exchange`].
fn exchange_thread(dev: &mut dyn CompStepDevice, links: &CompLinks, x: Exchange, wire: &mut Wire) -> Result<(), KernelError> {
    wire.seq += 1;
    let list = links.of(x);
    if list.is_empty() {
        return Ok(());
    }
    let parity = dev.state().parity(x.level());
    let aa = dev.aa();
    if aa && parity == 0 && matches!(x, Exchange::Push(_)) {
        return Ok(());
    }
    let me = wire.me;
    let me32 = me as u32;
    if !list.iter().any(|k| k.from == me32 || k.to == me32) {
        return Ok(());
    }
    timed(|| dev.sync(), |t, s| *StepTimes::at(&mut t.sync, me) += s)?;
    let rows = rows_of(x, parity, aa, dev.state().sa(), dev.state().sst());
    for k in list.iter().filter(|k| k.from == me32) {
        let packed = timed(|| dev.gather(&rows, &k.send), |t, s| *StepTimes::at(&mut t.gather, me) += s)?;
        if let Ok(mut t) = TIMES.lock() {
            t.messages += 1;
            t.bytes += packed.len() as u64;
        }
        wire.send(k.to as usize, HookExchange::Pool(x), packed)?;
    }
    let merge_into = if aa { 0 } else { 1 - parity };
    for k in list.iter().filter(|k| k.to == me32) {
        let packed = wire.recv(k.from as usize, HookExchange::Pool(x))?;
        timed(
            || match x {
                Exchange::Push(_) => dev.merge(merge_into, k.from, &k.recv, &packed),
                _ => dev.scatter(&rows, &k.recv, &packed),
            },
            |t, s| *StepTimes::at(&mut t.scatter, me) += s,
        )?;
        // the memory of the message is there for the next one (load_queue.md Q-D11)
        crate::stage::give_bytes(packed);
    }
    Ok(())
}

/// The hooks' own exchange `tag` of one device's thread: its rows for every device its hooks
/// send to (an empty message too, so the receiver knows), then the rows of every device whose
/// hooks send to this one, in device order. Two devices whose hooks have nothing for each
/// other (C-D75: known before the step) pass no message, so neither waits for the other here:
/// a device without walls steps its levels while the device with the walls runs ahead.
fn own_exchange_thread(dev: &mut dyn CompStepDevice, tag: u32, wire: &mut Wire) -> Result<(), KernelError> {
    wire.seq += 1;
    let me = wire.me;
    let nd = wire.tx.len();
    // ==================== own exchange peers: begin (amr_pool.md 14.45, C-D75)
    if (0..nd).any(|p| p != me && (wire.own_out[p] || wire.own_in[p])) {
        timed(|| dev.sync(), |t, s| *StepTimes::at(&mut t.sync, me) += s)?;
    }
    // ==================== own exchange peers: end
    for to in (0..nd).filter(|&to| to != me) {
        let packed = timed(|| dev.hook_send(tag, to as u32), |t, s| *StepTimes::at(&mut t.gather, me) += s)?;
        // ==================== own exchange peers: begin (amr_pool.md 14.45, C-D75)
        if !wire.own_out[to] {
            if !packed.is_empty() {
                return Err(KernelError::invalid(format!(
                    "comp_devices: the hooks of device {me} have rows of own exchange {tag} for device {to}, to which they said they send none"
                )));
            }
            continue;
        }
        // ==================== own exchange peers: end
        if !packed.is_empty() {
            if let Ok(mut t) = TIMES.lock() {
                t.messages += 1;
                t.bytes += packed.len() as u64;
            }
        }
        wire.send(to, HookExchange::Own(tag), packed)?;
    }
    for from in (0..nd).filter(|&from| from != me && wire.own_in[from]) {
        let packed = wire.recv(from, HookExchange::Own(tag))?;
        if !packed.is_empty() {
            timed(|| dev.hook_receive(tag, from as u32, &packed), |t, s| *StepTimes::at(&mut t.scatter, me) += s)?;
        }
    }
    Ok(())
}

/// The rounds of the hooks at `at` in one device's thread, each followed by its exchanges.
fn hooks_thread(dev: &mut dyn CompStepDevice, links: &CompLinks, at: HookPoint, wire: &mut Wire) -> Result<(), KernelError> {
    let me = wire.me;
    for round in 0..dev.hook_rounds(at) {
        let xs = timed(|| dev.hook(at, round), |t, s| *StepTimes::at(&mut t.hooks, me) += s)?;
        for x in xs {
            match x {
                HookExchange::Pool(x) => exchange_thread(dev, links, x, wire)?,
                HookExchange::Own(tag) => own_exchange_thread(dev, tag, wire)?,
            }
        }
    }
    Ok(())
}

/// One level-0 step of one device in its own thread: the schedule in order, each exchange
/// waiting only for the rows this device receives.
fn device_step(
    dev: &mut dyn CompStepDevice,
    links: &CompLinks,
    ops: &[StepOp],
    wire: &mut Wire,
    mut home: Option<&mut HomeEnd>,
) -> Result<(), KernelError> {
    let me = wire.me;
    let by_op = std::env::var_os(OP_TIMES).is_some();
    for &op in ops {
        let mut t0 = Instant::now();
        let mut divided = false;
        // a window of load movement (14.40): from the macroscopic pass of a level with a plan to
        // its end (`window_ends`); windows of two levels do not overlap
        if let Some(h) = home.as_deref_mut() {
            if let Some(l) = h.open.as_ref().map(|o| o.0)
                && window_ends(op, l, &h.plans[l], &mut h.stepped)
            {
                window_end(dev, h, me, l)?;
            }
            // (without refluxing the pass that ends the window of the finest level is the first
            // of the level above, whose window begins with it)
            if let (None, StepOp::Macro(l)) = (&h.open, op)
                && !h.plans[l].is_empty()
            {
                let s = window_begin(dev, h, me, l)?;
                if by_op {
                    if let Ok(mut t) = TIMES.lock() {
                        t.op((me, l, op_kind(StepOp::Prolong(l))), s);
                    }
                    t0 += std::time::Duration::from_secs_f64(s);
                }
            }
            // the ghosts of a level with a window next: those of the home's passes now, the
            // others while the buffer starts (Q-D22)
            if let StepOp::Prolong(l) = op
                && !h.plans[l].is_empty()
            {
                let fill = timed(
                    || dev.fill_home(l),
                    |t, s| {
                        *StepTimes::at(&mut t.run, me) += s;
                        t.transit.ghosts_before += s;
                    },
                )?;
                h.fill = fill.map(|with| (l, with));
                divided = h.fill.is_some();
            }
        }
        match op {
            StepOp::Exchange(x) => {
                exchange_thread(dev, links, x, wire)?;
                hooks_thread(dev, links, HookPoint::Exchanged(x), wire)?;
            }
            _ => {
                if !divided {
                    timed(|| dev.run(op), |t, s| *StepTimes::at(&mut t.run, me) += s)?;
                }
                hooks_thread(dev, links, HookPoint::Pass(op), wire)?;
            }
        }
        if by_op {
            timed(|| dev.sync(), |t, s| *StepTimes::at(&mut t.sync, me) += s)?;
            if let Ok(mut t) = TIMES.lock() {
                t.op((me, op_level(op), op_kind(op)), t0.elapsed().as_secs_f64());
            }
        }
        if me == 0 {
            if let Ok(mut t) = TIMES.lock() {
                *StepTimes::at(&mut t.level, op_level(op)) += t0.elapsed().as_secs_f64();
            }
        }
    }
    if let Some(h) = home {
        // (a schedule without refluxing has no pass after the last restriction)
        if let (Some(l), true) = (h.open.as_ref().map(|o| o.0), h.stepped) {
            window_end(dev, h, me, l)?;
        }
        if let Some((l, _)) = h.open {
            return Err(KernelError::invalid(format!("comp_devices::step: device {me}: a window of level {l} was left open")));
        }
        dev.window(WindowAt::Done)?;
    }
    hooks_thread(dev, links, HookPoint::End, wire)?;
    timed(|| dev.end_step(), |t, s| *StepTimes::at(&mut t.run, me) += s)
}
// ==================== device threads: end

/// The range record of the integer path over the devices: the OR of every device's (14.18).
pub fn range_record(devs: &mut [&mut dyn CompStepDevice]) -> Result<u32, KernelError> {
    let mut r = 0;
    for d in devs.iter_mut() {
        r |= d.range_record()?;
    }
    Ok(r)
}

/// Clears the range record of every device.
pub fn clear_range_record(devs: &mut [&mut dyn CompStepDevice]) -> Result<(), KernelError> {
    for d in devs.iter_mut() {
        d.clear_range_record()?;
    }
    Ok(())
}

/// The covered patches of every level from their children, finest pair first, with the
/// children exchanged before each level (the start of a run, the end of a regrid after every
/// device's [`CompMultiStep::prepare`] and new [`links`]).
pub fn restrict_all(devs: &mut [&mut dyn CompStepDevice], links: &CompLinks) -> Result<(), KernelError> {
    check_devices(devs, "comp_devices::restrict_all")?;
    let nl = devs[0].state().derived().n_levels();
    for l in (0..nl.saturating_sub(1)).rev() {
        exchange(devs, links, Exchange::Children(l + 1))?;
        for d in devs.iter_mut() {
            d.restrict_level(l)?;
        }
    }
    for d in devs.iter_mut() {
        d.sync()?;
    }
    Ok(())
}

/// The start of a regrid on every device (14.14, regrid steps 1 and 2): `align` and M of
/// every owned patch, M exchanged, then level by level from level 1 the owned ghosts rebuilt
/// with their M and M exchanged again (a ghost of level `l + 1` reads the ghosts of level `l`).
/// Complete when it returns.
pub fn regrid_begin(devs: &mut [&mut dyn CompStepDevice], links: &CompLinks) -> Result<(), KernelError> {
    macro_levels(devs, links, true, "comp_devices::regrid_begin")
}

/// M of the present state on every device (14.32, C-D40: outputs, samples, checkpoints):
/// [`regrid_begin`] without the `align`, so at any parity. Complete when it returns.
pub fn current(devs: &mut [&mut dyn CompStepDevice], links: &CompLinks) -> Result<(), KernelError> {
    macro_levels(devs, links, false, "comp_devices::current")
}

fn macro_levels(devs: &mut [&mut dyn CompStepDevice], links: &CompLinks, align: bool, who: &str) -> Result<(), KernelError> {
    check_devices(devs, who)?;
    let nl = devs[0].state().derived().n_levels();
    if links.levels.len() != nl {
        return Err(KernelError::invalid(format!("{who}: the lists are of another tree")));
    }
    for d in devs.iter_mut() {
        if align {
            d.align_macro()?;
        } else {
            d.macro_all()?;
        }
    }
    if nl > 0 {
        exchange(devs, links, Exchange::Macro(0))?;
    }
    for l in 1..nl {
        for d in devs.iter_mut() {
            d.refresh_level(l)?;
        }
        exchange(devs, links, Exchange::Macro(l))?;
    }
    for d in devs.iter_mut() {
        d.sync()?;
    }
    Ok(())
}

/// The old rows the moves read (regrid step 3, 8.4): after the decision, `prepare_moves`,
/// [`CompStepDevice::fit`] and `save_rows` on every device, F0, M, E, A and r of every move
/// source from its owner to every device that needs it. `n_patches` is the old patch count.
pub fn move_sources(devs: &mut [&mut dyn CompStepDevice], n_patches: u64) -> Result<u64, KernelError> {
    let nd = devs.len();
    let row_list = move_rows(devs.first().is_some_and(|d| d.state().sa()), devs.first().is_some_and(|d| d.state().sst()));
    let mut rows = 0u64;
    for from in 0..nd {
        for to in 0..nd {
            if from == to {
                continue;
            }
            let (a, b) = (from as u32, to as u32);
            let send = devs[from].move_list(n_patches, a, b)?;
            let recv = devs[to].move_list(n_patches, a, b)?;
            if send.len() != recv.len() {
                return Err(KernelError::invalid(format!(
                    "comp_devices::move_sources: device {from} lists {} move sources for {to}, which lists {}",
                    send.len(),
                    recv.len()
                )));
            }
            if send.is_empty() {
                continue;
            }
            let packed = devs[from].gather(&row_list, &send)?;
            devs[to].scatter(&row_list, &recv, &packed)?;
            rows += send.len() as u64;
        }
    }
    Ok(rows)
}

// ==================== recut: begin (amr_pool.md 14.39)
/// The rows a patch takes along when it changes its owner (8.7): the state between two steps
/// (F in the one buffer, M, E, A, r) and the cell flags.
pub const RECUT_ROWS: [CompRows; 4] = [CompRows::F(0), CompRows::M, CompRows::State, CompRows::Flags];

/// [`RECUT_ROWS`], and with the Spalart-Allmaras model (`sa`) `nu~` and the wall distance; with
/// the k-omega SST model (`sst`) `omega` and `S F2` and the copies that go with M too.
pub fn recut_rows_of(sa: bool, sst: bool) -> Vec<CompRows> {
    let mut rows = RECUT_ROWS.to_vec();
    if sa {
        rows.extend([CompRows::Nt, CompRows::Dist]);
    }
    if sst {
        rows.extend([CompRows::Sst, CompRows::Mt]);
    }
    rows
}

/// Step 3 of a recut (8.7), after `prepare_recut` on every device (the placements hold the new
/// cuts and the old ones): every patch whose owner changes goes from its old owner to its new
/// one, `piece` patches at a time, so that no buffer holds more than a piece. `n_patches` is
/// the patch count of the tree. Returns the patches moved.
pub fn recut_rows(devs: &mut [&mut dyn CompStepDevice], n_patches: u64, piece: usize) -> Result<u64, KernelError> {
    let nd = devs.len();
    let piece = piece.max(1);
    let recut = recut_rows_of(devs.first().is_some_and(|d| d.state().sa()), devs.first().is_some_and(|d| d.state().sst()));
    let mut rows = 0u64;
    for from in 0..nd {
        for to in 0..nd {
            if from == to {
                continue;
            }
            let (a, b) = (from as u32, to as u32);
            let send = devs[from].recut_list(n_patches, a, b)?;
            let recv = devs[to].recut_list(n_patches, a, b)?;
            if send.len() != recv.len() {
                return Err(KernelError::invalid(format!(
                    "comp_devices::recut_rows: device {from} lists {} patches for {to}, which lists {}",
                    send.len(),
                    recv.len()
                )));
            }
            for (s, r) in send.chunks(piece).zip(recv.chunks(piece)) {
                let packed = devs[from].gather(&recut, s)?;
                devs[to].scatter(&recut, r, &packed)?;
            }
            rows += send.len() as u64;
        }
    }
    Ok(rows)
}
// ==================== recut: end

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_follow_the_parity() {
        assert_eq!(rows_of(Exchange::Push(1), 0, false, false, false), vec![CompRows::F(1)]);
        assert_eq!(rows_of(Exchange::Post(1), 1, false, false, false), vec![CompRows::F(0)]);
        assert_eq!(rows_of(Exchange::Reflux(2), 1, false, false, false), vec![CompRows::F(1), CompRows::Flux]);
        assert_eq!(rows_of(Exchange::Children(1), 0, false, false, false), vec![CompRows::F(0), CompRows::State]);
        // the AA layout: every parity in F0
        assert_eq!(rows_of(Exchange::Push(1), 0, true, false, false), vec![CompRows::F(0)]);
        assert_eq!(rows_of(Exchange::Reflux(2), 1, true, false, false), vec![CompRows::F(0), CompRows::Flux]);
        assert_eq!(rows_of(Exchange::Macro(0), 1, true, false, false), vec![CompRows::M]);
        // the Spalart-Allmaras model: only the children bring a row more
        let passes = [Exchange::Macro(1), Exchange::Push(1), Exchange::Post(1), Exchange::Faces(1), Exchange::Reflux(1)];
        for x in passes {
            assert_eq!(rows_of(x, 1, false, true, false), rows_of(x, 1, false, false, false));
        }
        let children = vec![CompRows::F(0), CompRows::State, CompRows::Nt];
        assert_eq!(rows_of(Exchange::Children(1), 1, true, true, false), children);
        assert_eq!(move_rows(false, false), MOVE_ROWS.to_vec());
        assert_eq!(move_rows(true, false).last(), Some(&CompRows::Nt));
        assert_eq!(recut_rows_of(true, false)[4..], [CompRows::Nt, CompRows::Dist]);
        // the k-omega SST model: the copies, omega and S F2 with M; omega and S F2 with the
        // children
        for x in passes {
            let more = if x == Exchange::Macro(1) { vec![CompRows::Mt, CompRows::Sst] } else { Vec::new() };
            assert_eq!(rows_of(x, 1, false, true, true), [rows_of(x, 1, false, false, false), more].concat());
        }
        assert_eq!(rows_of(Exchange::Children(1), 1, true, true, true), [children, vec![CompRows::Sst]].concat());
        assert_eq!(move_rows(true, true)[4..], [CompRows::Sst, CompRows::Mt]);
        assert_eq!(recut_rows_of(true, true)[4..], [CompRows::Nt, CompRows::Dist, CompRows::Sst, CompRows::Mt]);
        assert_eq!(Exchange::Faces(0).mask(), NEED_HALO);
    }
}
