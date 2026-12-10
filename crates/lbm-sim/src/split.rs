//! A level stepped by the GPU and the CPU at once (`docs/DESIGN.md` section 7).
//!
//! The patches of a level are in curve order and one cut divides them: the GPU owns the
//! patches before the cut, the CPU those after it.
//!
//! * The GPU holds its own patches and copies of the CPU's patches that touch them
//!   (`lbm_mesh::Halo::copies_for`), in a numbering of its own: owned patch `p` is local
//!   patch `p`, the copies follow in increasing order of their index in the level. Its
//!   neighbour table is written in that numbering and its buffers have room for an
//!   eighth of the level more, so that the cut can move without a new allocation.
//! * The CPU works in the host buffers of the level, which a run has anyway for output and
//!   checkpoints and which are indexed by the patch numbers of the level. Its own patches
//!   are stepped in place; the places of the GPU's patches serve as its copies. A part of
//!   its own would cost host memory a second time and a copy at every output.
//!
//! A step follows the order of section 7.2 with the lists, links and counters of
//! `lbm-kernels` ([`Shared::step`]). Between two steps the owned patches of both devices
//! hold what a single device would hold, in all three buffers; the copies hold nothing
//! that is read before it is written again. That is why moving the cut
//! ([`Shared::recut`]) only has to carry the patches that change owner.

use std::time::Instant;

use lbm_core::{FLAG_INACTIVE, NBR, NBR_SELF, PATCH_CELLS};
use lbm_kernels::level::{F_PER_PATCH, M_PER_PATCH};
use lbm_kernels::{
    Buffer, CpuStepper, DirectionLists, GpuLevel, GpuPatchList, GpuRecvLink, GpuSendLink,
    HostLevel, LinkData, NbrIx, Params, PartView, PatchList, SlotList, StepCounters,
    direction_lists,
};

use crate::error::SimError;

/// Two changes to the order of a step that `docs/reports/kernel_bench.md` section 8.3
/// measured. Both leave the result untouched.
///
/// The default leads with half of the GPU's interior set: the throughput without device
/// timers is that of the plain order, and a step with timers, which the load balancing
/// needs now and then, loses 4 % instead of 19 % (`docs/reports/coupled.md`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuning {
    /// Share of the GPU's interior set whose collide + push is queued right after the
    /// macro pass, before the CPU's M has arrived. 0 is the order of section 7.2.
    pub gpu_lead: f64,
    /// The CPU runs each phase on all its patches in one go and packs afterwards.
    pub cpu_whole: bool,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            gpu_lead: 0.5,
            cpu_whole: false,
        }
    }
}

/// Sizes of the two parts of a shared level and of what crosses between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExchangeSizes {
    /// Patches the GPU owns: the position of the cut.
    pub gpu_owned: usize,
    /// GPU patches with a neighbour on the CPU: its border set.
    pub gpu_border: usize,
    /// Copies of CPU patches on the GPU.
    pub gpu_copies: usize,
    /// Patches the GPU's buffers have room for.
    pub gpu_capacity: usize,
    pub cpu_owned: usize,
    pub cpu_border: usize,
    /// Bytes per step from the GPU to the CPU: M elements and F slots.
    pub gpu_to_cpu: [u64; 2],
    /// Bytes per step from the CPU to the GPU: M elements and F slots.
    pub cpu_to_gpu: [u64; 2],
}

impl ExchangeSizes {
    /// Bytes that cross per step, both directions.
    pub fn bytes_per_step(&self) -> u64 {
        self.gpu_to_cpu.iter().sum::<u64>() + self.cpu_to_gpu.iter().sum::<u64>()
    }
}

/// What moving the cut took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recut {
    /// Patches that changed owner.
    pub moved: usize,
    /// True when they went to the GPU.
    pub to_gpu: bool,
    /// Bytes of patch values carried over the bus.
    pub bytes: u64,
    /// True when the GPU's buffers had to be allocated anew.
    pub reallocated: bool,
    /// Wall-clock seconds, lists and links included.
    pub seconds: f64,
    /// The part of them spent carrying patch values; the rest made tables, lists and
    /// links and does not depend on how many patches moved.
    pub transfer_seconds: f64,
}

/// Elements of the level, by their index in its M and F buffers, that the exchange of a step
/// carries besides its own lists: what the boundary passes read on the other device
/// ([`crate::open::OpenLevel::cross_inputs`]). Each is written by its owner in the border
/// set, before that device packs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CrossInputs {
    pub m_to_gpu: Vec<u64>,
    pub m_to_cpu: Vec<u64>,
    pub f_to_gpu: Vec<u64>,
    pub f_to_cpu: Vec<u64>,
}

/// The patches of the CPU a pass of [`StepHooks::cpu_after_push`] is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CpuPart {
    /// The border set, before its values are packed.
    Border,
    /// The interior set, before the swap.
    Interior,
    /// All patches, before the pack ([`Tuning::cpu_whole`], or a level the CPU holds alone).
    All,
}

/// Work queued at fixed points of a step: the boundary passes ([`crate::open`]). GPU calls
/// queue on the level's stream; CPU calls run on the stepper's threads.
pub(crate) trait StepHooks {
    /// GPU: after phase (a) of all its patches, before any collide and push.
    fn gpu_after_macro(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError>;
    /// GPU: after the CPU's M is unpacked, before the border set's collide and push.
    fn gpu_after_m_exchange(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError>;
    /// GPU: after collide and push of the border set, before its F is sent.
    fn gpu_after_border_push(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError>;
    /// GPU: after collide and push of the interior set, before the swap.
    fn gpu_after_interior_push(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError>;
    /// GPU: after the swap and the unpack of the CPU's F.
    fn gpu_after_f_exchange(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError>;
    /// CPU: after the GPU's M is unpacked, before any collide and push.
    fn cpu_after_m_exchange(
        &mut self,
        host: &mut HostLevel,
        stepper: &CpuStepper,
    ) -> Result<(), SimError>;
    /// CPU: after collide and push of `part`.
    fn cpu_after_push(
        &mut self,
        host: &mut HostLevel,
        stepper: &CpuStepper,
        part: CpuPart,
    ) -> Result<(), SimError>;
    /// CPU: after the swap and the unpack of the GPU's F.
    fn cpu_after_f_exchange(
        &mut self,
        host: &mut HostLevel,
        stepper: &CpuStepper,
    ) -> Result<(), SimError>;
}

/// No work at the points of a step.
pub(crate) struct NoHooks;

impl StepHooks for NoHooks {
    fn gpu_after_macro(&mut self, _: &mut GpuLevel) -> Result<(), SimError> {
        Ok(())
    }
    fn gpu_after_m_exchange(&mut self, _: &mut GpuLevel) -> Result<(), SimError> {
        Ok(())
    }
    fn gpu_after_border_push(&mut self, _: &mut GpuLevel) -> Result<(), SimError> {
        Ok(())
    }
    fn gpu_after_interior_push(&mut self, _: &mut GpuLevel) -> Result<(), SimError> {
        Ok(())
    }
    fn gpu_after_f_exchange(&mut self, _: &mut GpuLevel) -> Result<(), SimError> {
        Ok(())
    }
    fn cpu_after_m_exchange(&mut self, _: &mut HostLevel, _: &CpuStepper) -> Result<(), SimError> {
        Ok(())
    }
    fn cpu_after_push(
        &mut self,
        _: &mut HostLevel,
        _: &CpuStepper,
        _: CpuPart,
    ) -> Result<(), SimError> {
        Ok(())
    }
    fn cpu_after_f_exchange(&mut self, _: &mut HostLevel, _: &CpuStepper) -> Result<(), SimError> {
        Ok(())
    }
}

/// The lists and links on the device.
#[derive(Clone, Copy)]
struct Handles {
    all: GpuPatchList,
    border: GpuPatchList,
    interior: GpuPatchList,
    /// The interior set in two parts ([`Tuning::gpu_lead`]).
    lead: GpuPatchList,
    rest: GpuPatchList,
    g2c_m: GpuSendLink,
    g2c_f: GpuSendLink,
    c2g_m: GpuRecvLink,
    c2g_f: GpuRecvLink,
}

/// The host side of the lists.
struct Lists {
    handles: Handles,
    gpu_border: usize,
    /// The GPU's border set, by the patch numbers of the level (those of its own patches).
    g_border: PatchList,
    c_all: PatchList,
    c_border: PatchList,
    c_interior: PatchList,
    /// GPU to CPU: the GPU's send links pack `m_src` and `f_src`, the CPU unpacks.
    g2c: DirectionLists,
    /// CPU to GPU: the CPU packs, the GPU's receive links unpack.
    c2g: DirectionLists,
}

/// A level shared by the two devices.
pub(crate) struct Shared {
    gpu: GpuLevel,
    /// Patches `0..split` of the level are the GPU's.
    split: usize,
    /// The CPU patches the GPU holds copies of, by their index in the level, increasing.
    /// Copy `k` is local patch `split + k` on the GPU.
    copies: Vec<u32>,
    lists: Lists,
    tuning: Tuning,
    /// What the exchange carries for the boundary passes.
    extras: CrossInputs,
}

/// Patches the GPU's buffers get when `need` are in use and the level has `n_level`: room
/// for the cut to move by an eighth of the level, never more than the level. Growing
/// later means carrying the whole GPU part through the host.
fn capacity_for(n_level: usize, need: usize) -> usize {
    (need + (n_level / 8).max(16)).min(n_level).max(need)
}

/// Bytes of the state of one patch: both distribution buffers and M.
const STATE_BYTES: u64 = ((2 * F_PER_PATCH + M_PER_PATCH) * 8) as u64;

/// Sends the state of the patches `patches` of the level, which are GPU patches with the
/// same numbers, to the device.
fn upload_state(
    gpu: &mut GpuLevel,
    host: &HostLevel,
    patches: std::ops::Range<usize>,
) -> Result<(), SimError> {
    if patches.is_empty() {
        return Ok(());
    }
    let (f, m) = (
        patches.start * F_PER_PATCH..patches.end * F_PER_PATCH,
        patches.start * M_PER_PATCH..patches.end * M_PER_PATCH,
    );
    gpu.upload(Buffer::FSrc, patches.start, &host.f_src_bits()[f.clone()])?;
    gpu.upload(Buffer::FDst, patches.start, &host.f_dst_bits()[f])?;
    gpu.upload(Buffer::M, patches.start, &host.m()[m])?;
    Ok(())
}

/// Brings the state of the GPU patches `patches` into the same places of the host level.
fn download_state(
    gpu: &mut GpuLevel,
    host: &mut HostLevel,
    patches: std::ops::Range<usize>,
) -> Result<(), SimError> {
    if patches.is_empty() {
        return Ok(());
    }
    let (f, m) = (
        patches.start * F_PER_PATCH..patches.end * F_PER_PATCH,
        patches.start * M_PER_PATCH..patches.end * M_PER_PATCH,
    );
    gpu.download(
        Buffer::FSrc,
        patches.start,
        &mut host.f_src_bits_mut()[f.clone()],
    )?;
    gpu.download(Buffer::FDst, patches.start, &mut host.f_dst_bits_mut()[f])?;
    gpu.download(Buffer::M, patches.start, &mut host.m_mut()[m])?;
    Ok(())
}

/// Adds the elements `extra` of the level to one direction of the exchange, keeping the
/// pairs in increasing order of the destination: `to_src` gives an element's index on the
/// sender, `to_dst` on the receiver. An element the lists carry already is not added again.
fn add_elements(
    src_list: &mut SlotList,
    dst_list: &mut SlotList,
    extra: &[u64],
    to_src: impl Fn(u64) -> Option<u64>,
    to_dst: impl Fn(u64) -> Option<u64>,
) -> Result<(), SimError> {
    if extra.is_empty() {
        return Ok(());
    }
    let mut pairs: Vec<(u64, u64)> = dst_list
        .as_slice()
        .iter()
        .copied()
        .zip(src_list.as_slice().iter().copied())
        .collect();
    for &e in extra {
        let (Some(s), Some(d)) = (to_src(e), to_dst(e)) else {
            return Err(SimError::Invalid(format!(
                "element {e} that a boundary pass reads is not held by both devices"
            )));
        };
        pairs.push((d, s));
    }
    pairs.sort_unstable();
    pairs.dedup_by_key(|p| p.0);
    *dst_list = SlotList::new(pairs.iter().map(|p| p.0).collect());
    *src_list = SlotList::new(pairs.iter().map(|p| p.1).collect());
    Ok(())
}

/// Adds the cross inputs of the boundary passes to the two directions of the exchange.
fn add_cross_inputs(
    g2c: &mut DirectionLists,
    c2g: &mut DirectionLists,
    extras: &CrossInputs,
    split: usize,
    copies: &[u32],
    g_border: &PatchList,
    c_border: &PatchList,
) -> Result<(), SimError> {
    let local = |p: usize| -> Option<usize> {
        if p < split {
            Some(p)
        } else {
            copies
                .binary_search(&(p as u32))
                .ok()
                .map(|k| split + k)
        }
    };
    // element `e` of a buffer with `per` elements per patch, on the GPU
    let on_gpu = |per: usize| {
        move |e: u64| local(e as usize / per).map(|l| (l * per + e as usize % per) as u64)
    };
    let on_cpu = |e: u64| Some(e);
    // the sender writes the element in its border set, which is done before it packs
    let sent_in_time = |list: &[u64], per: usize, from_gpu: bool| -> Result<(), SimError> {
        for &e in list {
            let p = e as usize / per;
            let (owned, border) = if from_gpu {
                (p < split, g_border)
            } else {
                (p >= split, c_border)
            };
            if !owned || border.as_slice().binary_search(&(p as u64)).is_err() {
                return Err(SimError::Invalid(format!(
                    "a boundary pass reads element {e} of patch {p}, which is not in the border set of its owner"
                )));
            }
        }
        Ok(())
    };
    sent_in_time(&extras.m_to_cpu, M_PER_PATCH, true)?;
    sent_in_time(&extras.f_to_cpu, F_PER_PATCH, true)?;
    sent_in_time(&extras.m_to_gpu, M_PER_PATCH, false)?;
    sent_in_time(&extras.f_to_gpu, F_PER_PATCH, false)?;
    add_elements(
        &mut g2c.m_src,
        &mut g2c.m_dst,
        &extras.m_to_cpu,
        on_gpu(M_PER_PATCH),
        on_cpu,
    )?;
    add_elements(
        &mut g2c.f_src,
        &mut g2c.f_dst,
        &extras.f_to_cpu,
        on_gpu(F_PER_PATCH),
        on_cpu,
    )?;
    add_elements(
        &mut c2g.m_src,
        &mut c2g.m_dst,
        &extras.m_to_gpu,
        on_cpu,
        on_gpu(M_PER_PATCH),
    )?;
    add_elements(
        &mut c2g.f_src,
        &mut c2g.f_dst,
        &extras.f_to_gpu,
        on_cpu,
        on_gpu(F_PER_PATCH),
    )?;
    Ok(())
}

/// Writes the GPU's flags and neighbour table for the cut at `split` with the copies
/// `copies`, and makes the lists and links of both devices; the exchange carries `extras`
/// as well.
fn attach(
    gpu: &mut GpuLevel,
    host: &HostLevel,
    split: usize,
    copies: &[u32],
    tuning: Tuning,
    extras: &CrossInputs,
) -> Result<Lists, SimError> {
    let n_level = host.n_patches();
    let (n_local, capacity) = (split + copies.len(), gpu.n_patches());
    if split == 0 || split >= n_level || n_local > capacity {
        return Err(SimError::Invalid(format!(
            "a cut at {split} of {n_level} patches with {} copies does not fit a GPU part of {capacity} patches",
            copies.len()
        )));
    }
    if copies.windows(2).any(|w| w[0] >= w[1])
        || copies
            .iter()
            .any(|&q| (q as usize) < split || q as usize >= n_level)
    {
        return Err(SimError::Invalid(
            "the copies of a GPU part must be CPU patches in increasing order".into(),
        ));
    }
    // index on the GPU of patch `q` of the level, -1 if the GPU does not hold it
    let local = |q: NbrIx| -> NbrIx {
        if q < 0 {
            -1
        } else if (q as usize) < split {
            q
        } else {
            copies
                .binary_search(&(q as u32))
                .map_or(-1, |k| (split + k) as NbrIx)
        }
    };

    // Patches beyond the copies are not in use: inactive cells, no neighbours.
    let mut flags = vec![FLAG_INACTIVE; capacity * PATCH_CELLS];
    flags[..split * PATCH_CELLS].copy_from_slice(&host.flags()[..split * PATCH_CELLS]);
    for (k, &q) in copies.iter().enumerate() {
        let (to, from) = ((split + k) * PATCH_CELLS, q as usize * PATCH_CELLS);
        flags[to..to + PATCH_CELLS].copy_from_slice(&host.flags()[from..from + PATCH_CELLS]);
    }
    let mut nbr: Vec<NbrIx> = vec![-1; capacity * NBR];
    for (p, row) in nbr.as_chunks_mut::<NBR>().0.iter_mut().enumerate() {
        row[NBR_SELF] = p as NbrIx;
    }
    for p in 0..split {
        for s in 0..NBR {
            let q = host.nbr()[p * NBR + s];
            let here = local(q);
            if q >= 0 && here < 0 {
                return Err(SimError::Invalid(format!(
                    "patch {q}, a neighbour of GPU patch {p}, is not among the GPU's copies"
                )));
            }
            nbr[p * NBR + s] = here;
        }
    }
    gpu.upload(Buffer::Flags, 0, &flags)?;
    gpu.upload(Buffer::Nbr, 0, &nbr)?;

    let gpu_is_copy: Vec<bool> = (0..n_local).map(|p| p >= split).collect();
    let gpu_peer: Vec<NbrIx> = (0..split as NbrIx)
        .chain(copies.iter().map(|&q| q as NbrIx))
        .collect();
    let cpu_is_copy: Vec<bool> = (0..n_level).map(|q| q < split).collect();
    let cpu_peer: Vec<NbrIx> = (0..n_level as NbrIx).map(local).collect();
    let gpu_view = PartView {
        nbr: &nbr[..n_local * NBR],
        flags: &flags[..n_local * PATCH_CELLS],
        is_copy: &gpu_is_copy,
        peer: &gpu_peer,
    };
    let cpu_view = PartView {
        nbr: host.nbr(),
        flags: host.flags(),
        is_copy: &cpu_is_copy,
        peer: &cpu_peer,
    };
    let (g_border, g_interior) = gpu_view.border_and_interior()?;
    let (c_border, c_interior) = cpu_view.border_and_interior()?;
    // The two directions are most of what moving the cut costs; they are independent.
    let (g2c, c2g) = std::thread::scope(|scope| {
        let there = scope.spawn(|| direction_lists(&gpu_view, &cpu_view));
        let back = direction_lists(&cpu_view, &gpu_view);
        (there.join(), back)
    });
    let mut g2c = g2c.map_err(|_| {
        SimError::Invalid("the thread that builds the exchange lists panicked".into())
    })??;
    let mut c2g = c2g?;
    add_cross_inputs(
        &mut g2c, &mut c2g, extras, split, copies, &g_border, &c_border,
    )?;

    let interior = g_interior.as_slice();
    let lead = ((tuning.gpu_lead.clamp(0.0, 1.0) * interior.len() as f64).round() as usize)
        .min(interior.len());
    let handles = Handles {
        all: gpu.create_patch_list(&PatchList::from_range(0..split)?)?,
        border: gpu.create_patch_list(&g_border)?,
        interior: gpu.create_patch_list(&g_interior)?,
        lead: gpu.create_patch_list(&PatchList::new(interior[..lead].to_vec())?)?,
        rest: gpu.create_patch_list(&PatchList::new(interior[lead..].to_vec())?)?,
        g2c_m: gpu.create_send_link(LinkData::M, &g2c.m_src)?,
        g2c_f: gpu.create_send_link(LinkData::F, &g2c.f_src)?,
        c2g_m: gpu.create_recv_link(LinkData::M, &c2g.m_dst)?,
        c2g_f: gpu.create_recv_link(LinkData::F, &c2g.f_dst)?,
    };
    Ok(Lists {
        handles,
        gpu_border: g_border.len(),
        g_border,
        c_all: PatchList::from_range(split..n_level)?,
        c_border,
        c_interior,
        g2c,
        c2g,
    })
}

/// Frees the lists and links of the device after waiting for its queue.
fn detach(gpu: &mut GpuLevel, handles: Handles) -> Result<(), SimError> {
    for list in [
        handles.all,
        handles.border,
        handles.interior,
        handles.lead,
        handles.rest,
    ] {
        gpu.destroy_patch_list(list)?;
    }
    gpu.destroy_send_link(handles.g2c_m)?;
    gpu.destroy_send_link(handles.g2c_f)?;
    gpu.destroy_recv_link(handles.c2g_m)?;
    gpu.destroy_recv_link(handles.c2g_f)?;
    Ok(())
}

/// The patch origins of the GPU's part of a level (`docs/spec/force.md` 2.4): patch `p <
/// split` and copy `split + k` take those of host patches `p` and `copies[k]`, the rest of the
/// `capacity` zero. None when the host has none.
fn part_origin(host: &HostLevel, split: usize, copies: &[u32], capacity: usize) -> Option<Vec<i32>> {
    let o = host.origin()?;
    let mut out = vec![0i32; 3 * capacity];
    out[..3 * split].copy_from_slice(&o[..3 * split]);
    for (k, &c) in copies.iter().enumerate() {
        let (d, s) = (3 * (split + k), 3 * c as usize);
        out[d..d + 3].copy_from_slice(&o[s..s + 3]);
    }
    Some(out)
}

impl Shared {
    /// Cuts `host` at `split` and gives the patches before the cut to GPU `device`, with
    /// the state they have in the host buffers. `copies` are the CPU patches next to them.
    /// The exchange carries `extras` as well.
    pub fn new(
        device: i32,
        host: &HostLevel,
        split: usize,
        copies: Vec<u32>,
        tuning: Tuning,
        extras: CrossInputs,
    ) -> Result<Shared, SimError> {
        let capacity = capacity_for(host.n_patches(), split + copies.len());
        let mut gpu = GpuLevel::new(device, capacity, host.wall_u().len(), host.storage())?;
        gpu.upload_wall(host.wall_u())?;
        upload_state(&mut gpu, host, 0..split)?;
        let lists = attach(&mut gpu, host, split, &copies, tuning, &extras)?;
        let origin = part_origin(host, split, &copies, gpu.n_patches());
        gpu.set_origin(origin.as_deref())?;
        Ok(Shared {
            gpu,
            split,
            copies,
            lists,
            tuning,
            extras,
        })
    }

    /// The CPU patches the GPU holds copies of, increasing: copy `k` is GPU patch
    /// `split() + k`.
    pub fn copies(&self) -> &[u32] {
        &self.copies
    }

    /// The border sets of the GPU and of the CPU, by the patch numbers of the level.
    pub fn border_sets(&self) -> (&[u64], &[u64]) {
        (
            self.lists.g_border.as_slice(),
            self.lists.c_border.as_slice(),
        )
    }

    pub fn gpu(&self) -> &GpuLevel {
        &self.gpu
    }

    pub fn gpu_mut(&mut self) -> &mut GpuLevel {
        &mut self.gpu
    }

    /// Patches `0..split()` of the level are the GPU's.
    pub fn split(&self) -> usize {
        self.split
    }

    pub fn sizes(&self, n_level: usize) -> ExchangeSizes {
        let l = &self.lists;
        ExchangeSizes {
            gpu_owned: self.split,
            gpu_border: l.gpu_border,
            gpu_copies: self.copies.len(),
            gpu_capacity: self.gpu.n_patches(),
            cpu_owned: n_level - self.split,
            cpu_border: l.c_border.len(),
            gpu_to_cpu: [l.g2c.m_src.bytes(), l.g2c.f_src.bytes()],
            cpu_to_gpu: [l.c2g.m_src.bytes(), l.c2g.f_src.bytes()],
        }
    }

    /// Moves the cut to `split`, between two steps. The patches that change owner take
    /// their state along: both distribution buffers and M, so that the new owner holds
    /// exactly what the old one held. Lists and links are made anew; the exchange carries
    /// `extras` as well.
    pub fn recut(
        &mut self,
        device: i32,
        host: &mut HostLevel,
        split: usize,
        copies: Vec<u32>,
        extras: CrossInputs,
    ) -> Result<Recut, SimError> {
        let start = Instant::now();
        let old = self.split;
        let need = split + copies.len();
        let moved = split.abs_diff(old);
        let mut bytes = moved as u64 * STATE_BYTES;
        let reallocated = need > self.gpu.n_patches();
        if reallocated {
            // Everything the GPU owns goes through the host into buffers of the new size.
            download_state(&mut self.gpu, host, 0..old)?;
            let capacity = capacity_for(host.n_patches(), need);
            let mut gpu = GpuLevel::new(device, capacity, host.wall_u().len(), host.storage())?;
            gpu.upload_wall(host.wall_u())?;
            upload_state(&mut gpu, host, 0..split)?;
            bytes = (old + split) as u64 * STATE_BYTES;
            // the old buffers go, and their lists and links with them
            self.gpu = gpu;
        } else {
            detach(&mut self.gpu, self.lists.handles)?;
            if split > old {
                upload_state(&mut self.gpu, host, old..split)?;
            } else {
                download_state(&mut self.gpu, host, split..old)?;
            }
        }
        let transfer_seconds = start.elapsed().as_secs_f64();
        self.lists = attach(&mut self.gpu, host, split, &copies, self.tuning, &extras)?;
        let origin = part_origin(host, split, &copies, self.gpu.n_patches());
        self.gpu.set_origin(origin.as_deref())?;
        self.split = split;
        self.copies = copies;
        self.extras = extras;
        Ok(Recut {
            moved,
            to_gpu: split > old,
            bytes,
            reallocated,
            seconds: start.elapsed().as_secs_f64(),
            transfer_seconds,
        })
    }

    /// Changes the order of a step ([`Tuning`]).
    pub fn set_tuning(&mut self, host: &HostLevel, tuning: Tuning) -> Result<(), SimError> {
        if tuning != self.tuning {
            detach(&mut self.gpu, self.lists.handles)?;
            self.lists = attach(
                &mut self.gpu,
                host,
                self.split,
                &self.copies,
                tuning,
                &self.extras,
            )?;
            self.tuning = tuning;
        }
        Ok(())
    }

    /// Phase (a) on the owned patches of both devices, without an exchange.
    pub fn macro_pass(
        &mut self,
        host: &mut HostLevel,
        stepper: &CpuStepper,
        params: &Params,
    ) -> Result<(), SimError> {
        self.gpu.macro_list(params, &self.lists.handles.all)?;
        self.gpu.flush()?;
        stepper.macro_list(host, params, &self.lists.c_all)?;
        Ok(())
    }

    /// Brings `F_src` of the GPU's patches into the host level.
    pub fn download_f(&mut self, host: &mut HostLevel) -> Result<(), SimError> {
        let slots = ..self.split * F_PER_PATCH;
        self.gpu
            .download(Buffer::FSrc, 0, &mut host.f_src_bits_mut()[slots])?;
        Ok(())
    }

    /// Brings M of the GPU's patches into the host level.
    pub fn download_m(&mut self, host: &mut HostLevel) -> Result<(), SimError> {
        let elements = ..self.split * M_PER_PATCH;
        self.gpu
            .download(Buffer::M, 0, &mut host.m_mut()[elements])?;
        Ok(())
    }

    /// Sends `F_src` of the GPU's patches from the host level to the device.
    pub fn upload_f(&mut self, host: &HostLevel) -> Result<(), SimError> {
        let slots = ..self.split * F_PER_PATCH;
        self.gpu
            .upload(Buffer::FSrc, 0, &host.f_src_bits()[slots])?;
        Ok(())
    }

    /// One time step on both devices in the order of `docs/DESIGN.md` section 7.2. The
    /// GPU calls only queue work; the CPU's phases run on this thread's pool in between,
    /// so both devices compute at the same time.
    ///
    /// With `timing` the step ends by reading the device-side timers, which waits for the
    /// GPU to finish the step; without it only the host-side times are measured and the
    /// host waits for the GPU for data only. `hooks` run at their points of the step; their
    /// time counts with the part they follow.
    pub fn step(
        &mut self,
        host: &mut HostLevel,
        stepper: &CpuStepper,
        params: &Params,
        timing: bool,
        hooks: &mut dyn StepHooks,
    ) -> Result<StepCounters, SimError> {
        let started = Instant::now();
        let Shared {
            gpu, lists, tuning, ..
        } = self;
        let h = &lists.handles;
        let mut out = StepCounters::default();
        macro_rules! on_cpu {
            ($part:expr, $work:expr) => {{
                let t = Instant::now();
                let r = $work;
                out.cpu_parts[$part] += t.elapsed().as_secs_f64();
                r
            }};
        }
        // the CPU's patches before and after its pack
        let (c_first, c_second) = if tuning.cpu_whole {
            (&lists.c_all, None)
        } else {
            (&lists.c_border, Some(&lists.c_interior))
        };

        // 1, 2 on the GPU: macro pass of the border set, its M on the way, the interior
        // set; then the interior patches that do not wait for the CPU's M
        if timing {
            gpu.mark(0)?;
        }
        gpu.macro_list(params, &h.border)?;
        gpu.link_send(&h.g2c_m, Buffer::M)?;
        gpu.macro_list(params, &h.interior)?;
        hooks.gpu_after_macro(gpu)?;
        gpu.collide_push_list(params, &h.lead)?;
        if timing {
            gpu.mark(1)?;
        }
        gpu.flush()?;

        // 1 on the CPU, then its M on the way
        on_cpu!(0, stepper.macro_list(host, params, c_first))?;
        on_cpu!(
            1,
            stepper.pack_m(host.m(), &lists.c2g.m_src, gpu.link_buffer_mut(&h.c2g_m)?)
        )?;
        gpu.link_upload(&h.c2g_m)?;

        // 3, 4 on the GPU: unpack M, collide and push the border set, its F on the way,
        // the rest of the interior set
        if timing {
            gpu.mark(2)?;
        }
        gpu.link_unpack(&h.c2g_m, Buffer::M)?;
        hooks.gpu_after_m_exchange(gpu)?;
        gpu.collide_push_list(params, &h.border)?;
        hooks.gpu_after_border_push(gpu)?;
        gpu.link_send(&h.g2c_f, Buffer::FDst)?;
        gpu.collide_push_list(params, &h.rest)?;
        hooks.gpu_after_interior_push(gpu)?;
        if timing {
            gpu.mark(3)?;
        }
        gpu.flush()?;

        // 2, 3 on the CPU
        if let Some(rest) = c_second {
            on_cpu!(2, stepper.macro_list(host, params, rest))?;
        }
        {
            let (data, waited) = gpu.link_wait(&h.g2c_m)?;
            out.cpu.wait += waited;
            on_cpu!(3, stepper.unpack_m(host.m_mut(), &lists.g2c.m_dst, data))?;
        }
        on_cpu!(3, hooks.cpu_after_m_exchange(host, stepper))?;
        on_cpu!(4, stepper.collide_push_list(host, params, c_first))?;
        let first = if c_second.is_some() {
            CpuPart::Border
        } else {
            CpuPart::All
        };
        on_cpu!(4, hooks.cpu_after_push(host, stepper, first))?;
        on_cpu!(
            5,
            stepper.pack(
                host.f_dst_bits(),
                &lists.c2g.f_src,
                gpu.link_buffer_mut(&h.c2g_f)?
            )
        )?;
        gpu.link_upload(&h.c2g_f)?;

        // 5 on the GPU: swap, unpack F
        gpu.swap()?;
        if timing {
            gpu.mark(4)?;
        }
        gpu.link_unpack(&h.c2g_f, Buffer::FSrc)?;
        hooks.gpu_after_f_exchange(gpu)?;
        if timing {
            gpu.mark(5)?;
        }
        gpu.flush()?;

        // 4, 5 on the CPU
        if let Some(rest) = c_second {
            on_cpu!(6, stepper.collide_push_list(host, params, rest))?;
            on_cpu!(6, hooks.cpu_after_push(host, stepper, CpuPart::Interior))?;
        }
        host.swap();
        {
            let (data, waited) = gpu.link_wait(&h.g2c_f)?;
            out.cpu.wait += waited;
            on_cpu!(
                7,
                stepper.unpack(host.f_src_bits_mut(), &lists.g2c.f_dst, data)
            )?;
        }
        on_cpu!(7, hooks.cpu_after_f_exchange(host, stepper))?;
        out.cpu.compute = out.cpu_parts.iter().sum();

        if timing {
            let lag = Instant::now();
            let block_a = gpu.mark_elapsed(0, 1)?;
            out.gpu_lag = lag.elapsed().as_secs_f64();
            // the stream stood between the blocks until the host could queue the unpack,
            // and at the unpack until the upload had arrived
            let idle_m = gpu.mark_elapsed(1, 2)?.max(0.0);
            let block_b = gpu.mark_elapsed(2, 3)?;
            let idle_f = gpu.mark_elapsed(3, 4)?.max(0.0);
            let block_c = gpu.mark_elapsed(4, 5)?;
            let (up_m, up_f) = (gpu.recv_times(&h.c2g_m)?, gpu.recv_times(&h.c2g_f)?);
            let (down_m, down_f) = (gpu.send_times(&h.g2c_m)?, gpu.send_times(&h.g2c_f)?);
            // the marks around blocks B and C include the wait at their first unpack
            out.gpu_parts = [
                block_a,
                idle_m,
                up_m.stream_wait,
                (block_b - up_m.stream_wait).max(0.0),
                idle_f,
                up_f.stream_wait,
                (block_c - up_f.stream_wait).max(0.0),
            ];
            let g = &out.gpu_parts;
            out.gpu.wait = g[1] + g[2] + g[4] + g[5];
            out.gpu.compute = g[0] + g[3] + g[6];
            out.gpu.transfer = down_m.copy + down_f.copy;
            out.cpu.transfer = up_m.copy + up_f.copy;
        }
        out.gpu.bytes_sent = lists.g2c.bytes_per_step();
        out.cpu.bytes_sent = lists.c2g.bytes_per_step();
        out.wall = started.elapsed().as_secs_f64();
        Ok(out)
    }
}
