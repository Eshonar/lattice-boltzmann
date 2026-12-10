//! Several devices stepping one mesh (`docs/spec/amr_pool.md` 13.9). Every device holds the
//! whole tree and the slots of the patches it needs (section 8); it runs each pass of the
//! level-0 step ([`MultiStep::schedule`]) on the patches it owns, and between the passes the
//! devices exchange what the next pass reads from patches another device owns:
//!
//! * [`Exchange::Macro`]: M of the level, owner to HALO (phase (b) reads the neighbours' M)
//!   and GSRC (the ghosts of the finer level read the coarse M);
//! * [`Exchange::Push`]: the `F_dst` a device pushed into its copies, back to the owner, which
//!   takes each entry from the device that computed it (`merge_takes`), so that every owned
//!   patch ends the push with the bits of one device;
//! * [`Exchange::Reflux`]: F of the fine level, owner to RFX, for the fine refluxing pass of
//!   the interface patches of the coarse level;
//! * [`Exchange::Children`]: F of the finer level, owner to CKID, for the covered patches.
//!
//! The coarse refluxing pass reads in its covered neighbours only what its own cells pushed
//! there, which the device's copies hold. The lists ([`Links`]) are made once per tree from
//! [`crate::multi::peer_list`] over the patches of one level, by the sender and the receiver
//! alike, so slot numbers never leave a device.

use lbm_kernels::KernelError;

use crate::step::{Exchange, MultiStep, Rows, StepExec, StepOp};
use crate::tree::{List, MapArgs};

/// What [`step`] needs of one device; [`Device`] gives it for a tree and its fields.
pub trait StepDevice {
    /// The step state (parities, level structure, the patches this device owns).
    fn state(&self) -> &MultiStep;
    /// Queues one pass of the schedule on the patches this device owns.
    fn run(&mut self, op: StepOp) -> Result<(), KernelError>;
    /// Ends a level-0 step (waits, counts the step).
    fn end_step(&mut self) -> Result<(), KernelError>;
    /// Queues the owned covered patches of level `l`.
    fn restrict_level(&mut self, l: usize) -> Result<(), KernelError>;
    /// Waits for the queued passes.
    fn sync(&mut self) -> Result<(), KernelError>;
    /// This device's slots of the patches of the patch list `[begin, begin + n)` whose owner
    /// is `from` and that `to` needs for a reason in `mask` ([`crate::multi::peer_list`] over a span).
    fn peer_slots(&mut self, begin: u64, n: u64, from: u32, to: u32, mask: u8) -> Result<Vec<u64>, KernelError>;
    fn gather(&mut self, rows: Rows, slots: &[u64]) -> Result<Vec<u8>, KernelError>;
    fn scatter(&mut self, rows: Rows, slots: &[u64], packed: &[u8]) -> Result<(), KernelError>;
    fn merge(&mut self, parity: u8, sender: u32, slots: &[u64], packed: &[u8]) -> Result<(), KernelError>;
}

/// A tree, its step fields and its step state.
pub struct Device<E: StepExec> {
    pub ex: E,
    pub f: E::StepFields,
    pub ms: MultiStep,
}

impl<E: StepExec> StepDevice for Device<E> {
    fn state(&self) -> &MultiStep {
        &self.ms
    }

    fn run(&mut self, op: StepOp) -> Result<(), KernelError> {
        self.ms.run(&mut self.ex, &mut self.f, op)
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

    fn gather(&mut self, rows: Rows, slots: &[u64]) -> Result<Vec<u8>, KernelError> {
        self.ex.step_gather(&mut self.f, rows, slots)
    }

    fn scatter(&mut self, rows: Rows, slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
        self.ex.step_scatter(&mut self.f, rows, slots, packed)
    }

    fn merge(&mut self, parity: u8, sender: u32, slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
        self.ex.step_merge(&mut self.f, parity, sender, slots, packed)
    }
}

/// [`crate::multi::peer_list`] over the patch list span `[begin, begin + n)`: this device's slots.
pub fn peer_slots<E: crate::tree::TreeExec>(
    ex: &mut E,
    begin: u64,
    n: u64,
    from: u32,
    to: u32,
    mask: u8,
) -> Result<Vec<u64>, KernelError> {
    use lbm_kernels::pool_ffi as ffi;
    let args = MapArgs {
        target: to,
        from,
        need_mask: mask,
        ..MapArgs::default()
    };
    ex.map(ffi::LBM_POOL_MAP_PEER, List::Patches, begin, n, &args)?;
    let k = ex.select(ffi::LBM_POOL_SEL_PEER, List::Patches, begin, n, List::Scratch, 0)?;
    let args = MapArgs {
        out: Some(List::Values),
        ..MapArgs::default()
    };
    let missing = ex.map(ffi::LBM_POOL_MAP_SLOT_OF, List::Scratch, 0, k, &args)?;
    if missing > 0 {
        return Err(KernelError::invalid(format!(
            "peer_slots {from} -> {to} (mask {mask:#x}): {missing} patches of the list have no slot on this device"
        )));
    }
    ex.get_list(List::Values, 0, k)
}

/// One list of an exchange: the rows go from device `from` (its `send` slots) to device `to`
/// (its `recv` slots), entry by entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Link {
    pub from: u32,
    pub to: u32,
    pub send: Vec<u64>,
    pub recv: Vec<u64>,
}

/// The exchange lists of one tree (made after every derive): per level and reason, the
/// non-empty lists between pairs of devices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Links {
    levels: Vec<[Vec<Link>; 4]>,
}

/// The list slot of an exchange of the isothermal step (None: the compressible step's own).
fn kind(x: Exchange) -> Option<usize> {
    match x {
        Exchange::Macro(_) => Some(0),
        Exchange::Push(_) => Some(1),
        Exchange::Reflux(_) => Some(2),
        Exchange::Children(_) => Some(3),
        Exchange::Post(_) | Exchange::Faces(_) => None,
    }
}

impl Links {
    /// The lists of exchange `x` (none for the compressible step's own exchanges).
    pub fn of(&self, x: Exchange) -> &[Link] {
        match kind(x) {
            Some(k) => &self.levels[x.level()][k],
            None => &[],
        }
    }

    /// The rows of every list once (a size for logs).
    pub fn rows(&self) -> u64 {
        self.levels.iter().flatten().flatten().map(|k| k.send.len() as u64).sum()
    }
}

fn check_devices(devs: &[&mut dyn StepDevice], who: &str) -> Result<(), KernelError> {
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
    }
    Ok(())
}

/// The exchange lists of the devices' current tree; `devs[d]` must be device `d`, each
/// prepared ([`MultiStep::prepare`]) for the same derive.
pub fn links(devs: &mut [&mut dyn StepDevice]) -> Result<Links, KernelError> {
    check_devices(devs, "devices::links")?;
    let derived = devs[0].state().derived().clone();
    let nd = devs.len();
    let mut out = Links::default();
    for l in 0..derived.n_levels() {
        let r = derived.ranges[l];
        let (b, n) = (r[0], r[3] - r[0]);
        let mut lv: [Vec<Link>; 4] = Default::default();
        for x in [Exchange::Macro(l), Exchange::Push(l), Exchange::Reflux(l), Exchange::Children(l)] {
            for owner in 0..nd {
                for other in 0..nd {
                    if owner == other {
                        continue;
                    }
                    let (o, h) = (owner as u32, other as u32);
                    let at_owner = devs[owner].peer_slots(b, n, o, h, x.mask())?;
                    let at_other = devs[other].peer_slots(b, n, o, h, x.mask())?;
                    if at_owner.len() != at_other.len() {
                        return Err(KernelError::invalid(format!(
                            "devices::links: level {l} {x:?}: device {owner} lists {} patches for {other}, which lists {}",
                            at_owner.len(),
                            at_other.len()
                        )));
                    }
                    if at_owner.is_empty() {
                        continue;
                    }
                    // the pushed rows go from the holder of the copies to the owner
                    let k = kind(x).expect("an isothermal exchange");
                    lv[k].push(match x {
                        Exchange::Push(_) => Link {
                            from: h,
                            to: o,
                            send: at_other,
                            recv: at_owner,
                        },
                        _ => Link {
                            from: o,
                            to: h,
                            send: at_owner,
                            recv: at_other,
                        },
                    });
                }
            }
        }
        out.levels.push(lv);
    }
    Ok(out)
}

/// Exchange `x` between the devices (every device's queued passes done first).
pub fn exchange(devs: &mut [&mut dyn StepDevice], links: &Links, x: Exchange) -> Result<(), KernelError> {
    let list = links.of(x);
    if list.is_empty() {
        return Ok(());
    }
    for d in devs.iter_mut() {
        d.sync()?;
    }
    let parity = devs[0].state().parity(x.level());
    let Some(rows) = x.rows(parity) else {
        return Err(KernelError::invalid(format!("devices::exchange: {x:?} belongs to the compressible step")));
    };
    for k in list {
        let packed = devs[k.from as usize].gather(rows, &k.send)?;
        let to = &mut devs[k.to as usize];
        match (x, rows) {
            (Exchange::Push(_), Rows::F(p)) => to.merge(p, k.from, &k.recv, &packed)?,
            _ => to.scatter(rows, &k.recv, &packed)?,
        }
    }
    Ok(())
}

/// One level-0 step on every device: the passes of the schedule in order, each on every
/// device, and the exchanges between them. `devs[d]` is device `d`; `links` the lists of the
/// current tree ([`links`]).
pub fn step(devs: &mut [&mut dyn StepDevice], links: &Links) -> Result<(), KernelError> {
    check_devices(devs, "devices::step")?;
    if links.levels.len() != devs[0].state().derived().n_levels() {
        return Err(KernelError::invalid("devices::step: the lists are of another tree"));
    }
    let ops = devs[0].state().schedule();
    for op in ops {
        match op {
            StepOp::Exchange(x) => exchange(devs, links, x)?,
            _ => {
                for d in devs.iter_mut() {
                    d.run(op)?;
                }
            }
        }
    }
    for d in devs.iter_mut() {
        d.end_step()?;
    }
    Ok(())
}

/// The covered patches of every level from their children, finest pair first, with the
/// children exchanged before each level ([`MultiStep::restrict_all`] on several devices: the
/// end of a regrid, after every device's [`MultiStep::prepare`] and new [`links`]).
pub fn restrict_all(devs: &mut [&mut dyn StepDevice], links: &Links) -> Result<(), KernelError> {
    check_devices(devs, "devices::restrict_all")?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_rows_are_the_destination_buffer() {
        assert_eq!(Exchange::Push(1).rows(0), Some(Rows::F(1)));
        assert_eq!(Exchange::Reflux(1).rows(1), Some(Rows::F(1)));
        assert_eq!(Exchange::Macro(0).rows(1), Some(Rows::M));
        assert_eq!(Exchange::Faces(0).rows(0), None);
        assert_eq!(Exchange::Push(2).mask(), crate::multi::NEED_HALO);
    }
}
