//! One level shared by a GPU and the CPU, stepped by both at the same time with the
//! exchange of `docs/DESIGN.md` section 7.2. This is the test driver of the exchange
//! primitives: it cuts a single [`HostLevel`] in two and shows the complete protocol. The
//! simulation driver (`lbm-sim`) builds its device parts from the mesh partition instead
//! and has several levels; the calls it makes per level and step are the ones of
//! [`CoupledLevel::step`].

use std::time::Instant;

use lbm_core::{NBR, NBR_SELF, PATCH_CELLS};

use crate::cpu::CpuStepper;
use crate::error::KernelError;
use crate::exchange::{DirectionLists, PartView, direction_lists};
use crate::ffi::NbrIx;
use crate::gpu::{Buffer, GpuLevel, GpuPatchList, GpuRecvLink, GpuSendLink, LinkData};
use crate::level::{F_PER_PATCH, HostLevel, M_PER_PATCH};
use crate::params::Params;
use crate::patchlist::PatchList;

/// One device's part of a level in device-local patch numbering: the patches it owns, in
/// the order of the level, followed by copies of the other device's patches that touch them.
#[derive(Clone, Debug)]
pub struct DevicePart {
    /// The local buffers. `F_src` of the owned patches holds the level's values; the copies
    /// have their flags and nothing else.
    pub level: HostLevel,
    /// Patch of the undivided level for every local patch.
    pub global: Vec<u64>,
    /// The first `n_owned` local patches are owned, the rest are copies.
    pub n_owned: usize,
    pub is_copy: Vec<bool>,
    /// Local index of the same patch on the other device, `-1` if it holds none.
    pub peer: Vec<NbrIx>,
}

impl DevicePart {
    pub fn view(&self) -> PartView<'_> {
        PartView {
            nbr: self.level.nbr(),
            flags: self.level.flags(),
            is_copy: &self.is_copy,
            peer: &self.peer,
        }
    }
}

/// Cuts a level in two: `owner[p]` (0 or 1) is the device of patch `p`. Both devices must
/// get at least one patch.
pub fn split_level(level: &HostLevel, owner: &[u8]) -> Result<[DevicePart; 2], KernelError> {
    let n = level.n_patches();
    if owner.len() != n || owner.iter().any(|&d| d > 1) {
        return Err(KernelError::invalid(
            "split_level: one owner (0 or 1) per patch is needed",
        ));
    }
    let nbr = level.nbr();
    // local numbering of both devices: owned patches first, then the copies
    let mut global: [Vec<u64>; 2] = [Vec::new(), Vec::new()];
    let mut n_owned = [0usize; 2];
    let mut local_of: [Vec<NbrIx>; 2] = [vec![-1; n], vec![-1; n]];
    for d in 0..2 {
        let owned: Vec<u64> = (0..n as u64)
            .filter(|&p| owner[p as usize] == d as u8)
            .collect();
        if owned.is_empty() {
            return Err(KernelError::invalid(format!(
                "split_level: device {d} owns no patch"
            )));
        }
        let mut copies: Vec<u64> = owned
            .iter()
            .flat_map(|&p| {
                nbr[p as usize * NBR..(p as usize + 1) * NBR]
                    .iter()
                    .copied()
            })
            .filter(|&q| q >= 0 && owner[q as usize] != d as u8)
            .map(|q| q as u64)
            .collect();
        copies.sort_unstable();
        copies.dedup();
        n_owned[d] = owned.len();
        global[d] = owned;
        global[d].extend(copies);
        for (l, &g) in global[d].iter().enumerate() {
            local_of[d][g as usize] = l as NbrIx;
        }
    }
    let build = |d: usize| -> Result<DevicePart, KernelError> {
        let n_local = global[d].len();
        let mut part = HostLevel::new(n_local, level.storage(), level.wall_u().to_vec())?;
        for (l, &g) in global[d].iter().enumerate() {
            let g = g as usize;
            part.flags_mut()[l * PATCH_CELLS..(l + 1) * PATCH_CELLS]
                .copy_from_slice(&level.flags()[g * PATCH_CELLS..(g + 1) * PATCH_CELLS]);
            if l >= n_owned[d] {
                continue; // a copy: no neighbours, no data
            }
            let row = &mut part.nbr_mut()[l * NBR..(l + 1) * NBR];
            for (s, entry) in row.iter_mut().enumerate() {
                let q = nbr[g * NBR + s];
                *entry = if q < 0 { -1 } else { local_of[d][q as usize] };
            }
            debug_assert_eq!(row[NBR_SELF], l as NbrIx);
            part.f_src_bits_mut()[l * F_PER_PATCH..(l + 1) * F_PER_PATCH]
                .copy_from_slice(&level.f_src_bits()[g * F_PER_PATCH..(g + 1) * F_PER_PATCH]);
        }
        part.validate()?;
        Ok(DevicePart {
            level: part,
            n_owned: n_owned[d],
            is_copy: (0..n_local).map(|l| l >= n_owned[d]).collect(),
            peer: global[d]
                .iter()
                .map(|&g| local_of[1 - d][g as usize])
                .collect(),
            global: global[d].clone(),
        })
    };
    Ok([build(0)?, build(1)?])
}

/// How the two devices exchange within a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeMode {
    /// Border patches first, pack, start the copy, compute the interior while it is in
    /// flight, unpack before the next phase needs it (the table of DESIGN.md section 7.2).
    Overlapped,
    /// The same exchange after each phase has finished on both devices: nothing is computed
    /// while the data is packed, copied and unpacked.
    Synchronous,
}

/// Seconds and bytes of one device, per step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeviceCounters {
    /// Time in the two phases and in packing and unpacking.
    pub compute: f64,
    /// Time the data this device sent spent on the bus (the copies themselves).
    pub transfer: f64,
    /// Time the device had nothing it could do because data from the other device had not
    /// arrived. Overlapped: near zero when the overlap works. Synchronous: the whole
    /// exchange, since nothing is computed during it.
    pub wait: f64,
    /// Bytes this device sent.
    pub bytes_sent: u64,
}

/// Counters of a step, or their mean over the steps since they were last taken.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepCounters {
    /// Wall-clock seconds of the step on the host.
    pub wall: f64,
    pub gpu: DeviceCounters,
    pub cpu: DeviceCounters,
    /// Seconds the host waited at the end of the step for the GPU to finish it, which the
    /// device-side timers need. Not a wait for a transfer: the GPU's share is too large.
    pub gpu_lag: f64,
    /// The parts of an overlapped step on the CPU, in the order of [`CPU_PARTS`].
    pub cpu_parts: [f64; 8],
    /// The parts of an overlapped step on the GPU, in the order of [`GPU_PARTS`] (with the
    /// device timers only).
    pub gpu_parts: [f64; 7],
}

/// What the CPU does in an overlapped step, in order. The sum is its compute time. When the
/// CPU does not split its phases ([`CoupledLevel::set_cpu_whole`]) the border entries hold
/// the whole phase and the interior entries are 0.
pub const CPU_PARTS: [&str; 8] = [
    "macro pass, border set",
    "pack M",
    "macro pass, interior set",
    "unpack M",
    "collide + push, border set",
    "pack F",
    "collide + push, interior set",
    "unpack F",
];

/// What the GPU's stream does in an overlapped step, in order. Entries 1, 2, 4 and 5 are its
/// waiting time, the others its compute time.
pub const GPU_PARTS: [&str; 7] = [
    "macro pass of both sets, pack M, collide + push of the interior lead",
    "idle until the host could queue the unpack of M",
    "waiting at the unpack for the upload of M",
    "unpack M, collide + push of the border set, pack F, rest of the interior",
    "idle until the host could queue the unpack of F",
    "waiting at the unpack for the upload of F",
    "unpack F",
];

/// A level split between GPU `device` and the CPU.
pub struct CoupledLevel {
    gpu: GpuLevel,
    /// Host copy of the GPU's part, the target of downloads.
    gpu_host: HostLevel,
    gpu_global: Vec<u64>,
    gpu_owned: usize,
    cpu: HostLevel,
    cpu_global: Vec<u64>,
    cpu_owned: usize,
    stepper: CpuStepper,
    g_border: GpuPatchList,
    g_interior: GpuPatchList,
    /// The interior set in two parts: collide + push of the first is queued before the
    /// CPU's M has arrived, of the second after the border set.
    g_lead: GpuPatchList,
    g_rest: GpuPatchList,
    g_interior_host: PatchList,
    g_all: GpuPatchList,
    c_border: PatchList,
    c_interior: PatchList,
    c_all: PatchList,
    /// GPU -> CPU: send links on the GPU, unpack lists on the CPU.
    g2c_m: GpuSendLink,
    g2c_f: GpuSendLink,
    g2c: DirectionLists,
    /// CPU -> GPU: pack lists on the CPU, receive links on the GPU.
    c2g_m: GpuRecvLink,
    c2g_f: GpuRecvLink,
    c2g: DirectionLists,
    cpu_whole: bool,
    timing: bool,
    sum: StepCounters,
    steps: u64,
}

/// Sizes of the two parts and of the exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoupledSizes {
    pub gpu_owned: usize,
    pub gpu_border: usize,
    pub gpu_copies: usize,
    pub cpu_owned: usize,
    pub cpu_border: usize,
    pub cpu_copies: usize,
    /// Bytes per step GPU -> CPU: M elements and F slots.
    pub gpu_to_cpu: [u64; 2],
    /// Bytes per step CPU -> GPU: M elements and F slots.
    pub cpu_to_gpu: [u64; 2],
}

impl CoupledLevel {
    /// Splits `level` by `owner` (0: the GPU, 1: the CPU) and uploads the GPU's part. The
    /// CPU's part is stepped with `threads` threads.
    pub fn new(
        device: i32,
        level: &HostLevel,
        owner: &[u8],
        threads: usize,
    ) -> Result<Self, KernelError> {
        let [gp, cp] = split_level(level, owner)?;
        let (g_border, g_interior) = gp.view().border_and_interior()?;
        let (c_border, c_interior) = cp.view().border_and_interior()?;
        let g2c = direction_lists(&gp.view(), &cp.view())?;
        let c2g = direction_lists(&cp.view(), &gp.view())?;
        let mut gpu_host = gp.level;
        let mut gpu = GpuLevel::from_host(device, &mut gpu_host)?;
        Ok(CoupledLevel {
            g_all: gpu.create_patch_list(&PatchList::from_range(0..gp.n_owned)?)?,
            g_border: gpu.create_patch_list(&g_border)?,
            g_interior: gpu.create_patch_list(&g_interior)?,
            g_lead: gpu.create_patch_list(&PatchList::default())?,
            g_rest: gpu.create_patch_list(&g_interior)?,
            g_interior_host: g_interior,
            g2c_m: gpu.create_send_link(LinkData::M, &g2c.m_src)?,
            g2c_f: gpu.create_send_link(LinkData::F, &g2c.f_src)?,
            c2g_m: gpu.create_recv_link(LinkData::M, &c2g.m_dst)?,
            c2g_f: gpu.create_recv_link(LinkData::F, &c2g.f_dst)?,
            gpu,
            gpu_host,
            gpu_global: gp.global,
            gpu_owned: gp.n_owned,
            cpu: cp.level,
            cpu_global: cp.global,
            cpu_owned: cp.n_owned,
            stepper: CpuStepper::new(threads)?,
            c_all: PatchList::from_range(0..cp.n_owned)?,
            c_border,
            c_interior,
            g2c,
            c2g,
            cpu_whole: false,
            timing: false,
            sum: StepCounters::default(),
            steps: 0,
        })
    }

    pub fn sizes(&self) -> CoupledSizes {
        CoupledSizes {
            gpu_owned: self.gpu_owned,
            gpu_border: self.g_border.len(),
            gpu_copies: self.gpu_global.len() - self.gpu_owned,
            cpu_owned: self.cpu_owned,
            cpu_border: self.c_border.len(),
            cpu_copies: self.cpu_global.len() - self.cpu_owned,
            gpu_to_cpu: [self.g2c.m_src.bytes(), self.g2c.f_src.bytes()],
            cpu_to_gpu: [self.c2g.m_src.bytes(), self.c2g.f_src.bytes()],
        }
    }

    /// The GPU's level, for example to choose the thread layout.
    pub fn gpu_mut(&mut self) -> &mut GpuLevel {
        &mut self.gpu
    }

    /// The share of the GPU's interior set whose collide + push is queued right after the
    /// macro pass, ahead of the border set. The border set needs the CPU's M, and the CPU
    /// needs longer for the macro pass of its border set than the GPU for its whole macro
    /// pass; with a share of 0 (the order of the table in DESIGN.md section 7.2, and the
    /// default) the GPU stands still for that difference in every step. The lead has to
    /// keep the GPU busy until the CPU's M has arrived; what is left of the interior then
    /// still overlaps the transfer of the GPU's F.
    pub fn set_gpu_lead(&mut self, share: f64) -> Result<(), KernelError> {
        if !(0.0..=1.0).contains(&share) {
            return Err(KernelError::invalid(format!(
                "CoupledLevel: GPU lead {share} outside 0..=1"
            )));
        }
        let interior = self.g_interior_host.as_slice();
        let cut = ((share * interior.len() as f64).round() as usize).min(interior.len());
        let lead = PatchList::new(interior[..cut].to_vec())?;
        let rest = PatchList::new(interior[cut..].to_vec())?;
        let lead = self.gpu.create_patch_list(&lead)?;
        let rest = self.gpu.create_patch_list(&rest)?;
        self.gpu
            .destroy_patch_list(std::mem::replace(&mut self.g_lead, lead))?;
        self.gpu
            .destroy_patch_list(std::mem::replace(&mut self.g_rest, rest))
    }

    /// With `on`, the CPU runs each phase of an overlapped step on all its patches in one go
    /// and packs afterwards, instead of border set, pack, interior set. Its data then leaves
    /// later, which the GPU has to bridge with a lead ([`CoupledLevel::set_gpu_lead`]), but
    /// the CPU's part is small and splitting its phases into two short sections costs more
    /// than the transfer it would hide. Default: off, the order of the table.
    pub fn set_cpu_whole(&mut self, on: bool) {
        self.cpu_whole = on;
    }

    /// With timing every step ends by reading the device-side timers, which waits for the
    /// GPU to finish the step. Without it only the CPU-side timers and the byte counts are
    /// kept and the host never waits for the GPU except for data.
    pub fn set_timing(&mut self, on: bool) {
        self.timing = on;
    }

    /// One time step on both devices.
    pub fn step(&mut self, params: &Params, mode: ExchangeMode) -> Result<(), KernelError> {
        let start = Instant::now();
        let mut c = match mode {
            ExchangeMode::Overlapped => self.step_overlapped(params)?,
            ExchangeMode::Synchronous => self.step_synchronous(params)?,
        };
        c.wall = start.elapsed().as_secs_f64();
        c.gpu.bytes_sent = self.g2c.bytes_per_step();
        c.cpu.bytes_sent = self.c2g.bytes_per_step();
        let s = &mut self.sum;
        s.wall += c.wall;
        s.gpu_lag += c.gpu_lag;
        for (acc, v) in s.cpu_parts.iter_mut().zip(c.cpu_parts) {
            *acc += v;
        }
        for (acc, v) in s.gpu_parts.iter_mut().zip(c.gpu_parts) {
            *acc += v;
        }
        for (acc, dev) in [(&mut s.gpu, &c.gpu), (&mut s.cpu, &c.cpu)] {
            acc.compute += dev.compute;
            acc.transfer += dev.transfer;
            acc.wait += dev.wait;
            acc.bytes_sent += dev.bytes_sent;
        }
        self.steps += 1;
        Ok(())
    }

    /// The mean counters per step since the last call, and that number of steps.
    pub fn take_counters(&mut self) -> (StepCounters, u64) {
        let n = self.steps;
        let mut mean = std::mem::take(&mut self.sum);
        self.steps = 0;
        if n > 0 {
            let k = 1.0 / n as f64;
            mean.wall *= k;
            mean.gpu_lag *= k;
            mean.cpu_parts.iter_mut().for_each(|v| *v *= k);
            mean.gpu_parts.iter_mut().for_each(|v| *v *= k);
            for dev in [&mut mean.gpu, &mut mean.cpu] {
                dev.compute *= k;
                dev.transfer *= k;
                dev.wait *= k;
                dev.bytes_sent /= n;
            }
        }
        (mean, n)
    }

    /// The order of DESIGN.md section 7.2. The GPU calls only queue work; the CPU's phases
    /// run on this thread's pool in between, so both devices compute at the same time.
    fn step_overlapped(&mut self, params: &Params) -> Result<StepCounters, KernelError> {
        let timing = self.timing;
        let Self {
            gpu, cpu, stepper, ..
        } = self;
        let mut out = StepCounters::default();
        macro_rules! on_cpu {
            ($part:expr, $work:expr) => {{
                let t = Instant::now();
                let r = $work;
                out.cpu_parts[$part] = t.elapsed().as_secs_f64();
                r
            }};
        }
        // the CPU's patches before and after its pack
        let (c_first, c_second) = if self.cpu_whole {
            (&self.c_all, None)
        } else {
            (&self.c_border, Some(&self.c_interior))
        };

        // 1, 2 on the GPU: macro pass of the border set, its M on the way, the interior set;
        // then the interior patches that do not wait for the CPU's M
        if timing {
            gpu.mark(0)?;
        }
        gpu.macro_list(params, &self.g_border)?;
        gpu.link_send(&self.g2c_m, Buffer::M)?;
        gpu.macro_list(params, &self.g_interior)?;
        gpu.collide_push_list(params, &self.g_lead)?;
        if timing {
            gpu.mark(1)?;
        }
        gpu.flush()?;

        // 1 on the CPU, then its M on the way
        on_cpu!(0, stepper.macro_list(cpu, params, c_first))?;
        on_cpu!(
            1,
            stepper.pack_m(cpu.m(), &self.c2g.m_src, gpu.link_buffer_mut(&self.c2g_m)?)
        )?;
        gpu.link_upload(&self.c2g_m)?;

        // 3, 4 on the GPU: unpack M, collide and push the border set, its F on the way, the
        // rest of the interior set
        if timing {
            gpu.mark(2)?;
        }
        gpu.link_unpack(&self.c2g_m, Buffer::M)?;
        gpu.collide_push_list(params, &self.g_border)?;
        gpu.link_send(&self.g2c_f, Buffer::FDst)?;
        gpu.collide_push_list(params, &self.g_rest)?;
        if timing {
            gpu.mark(3)?;
        }
        gpu.flush()?;

        // 2, 3 on the CPU
        if let Some(rest) = c_second {
            on_cpu!(2, stepper.macro_list(cpu, params, rest))?;
        }
        {
            let (data, waited) = gpu.link_wait(&self.g2c_m)?;
            out.cpu.wait += waited;
            on_cpu!(3, stepper.unpack_m(cpu.m_mut(), &self.g2c.m_dst, data))?;
        }
        on_cpu!(4, stepper.collide_push_list(cpu, params, c_first))?;
        on_cpu!(
            5,
            stepper.pack(
                cpu.f_dst_bits(),
                &self.c2g.f_src,
                gpu.link_buffer_mut(&self.c2g_f)?
            )
        )?;
        gpu.link_upload(&self.c2g_f)?;

        // 5 on the GPU: swap, unpack F
        gpu.swap()?;
        if timing {
            gpu.mark(4)?;
        }
        gpu.link_unpack(&self.c2g_f, Buffer::FSrc)?;
        if timing {
            gpu.mark(5)?;
        }
        gpu.flush()?;

        // 4, 5 on the CPU
        if let Some(rest) = c_second {
            on_cpu!(6, stepper.collide_push_list(cpu, params, rest))?;
        }
        cpu.swap();
        {
            let (data, waited) = gpu.link_wait(&self.g2c_f)?;
            out.cpu.wait += waited;
            on_cpu!(
                7,
                stepper.unpack(cpu.f_src_bits_mut(), &self.g2c.f_dst, data)
            )?;
        }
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
            let (up_m, up_f) = (gpu.recv_times(&self.c2g_m)?, gpu.recv_times(&self.c2g_f)?);
            let (down_m, down_f) = (gpu.send_times(&self.g2c_m)?, gpu.send_times(&self.g2c_f)?);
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
        Ok(out)
    }

    /// Each phase on all owned patches of both devices, then the exchange with everything
    /// else standing still.
    fn step_synchronous(&mut self, params: &Params) -> Result<StepCounters, KernelError> {
        let timing = self.timing;
        let Self {
            gpu, cpu, stepper, ..
        } = self;
        let mut out = StepCounters::default();
        let mut exchange = 0.0f64;

        if timing {
            gpu.mark(0)?;
        }
        gpu.macro_list(params, &self.g_all)?;
        if timing {
            gpu.mark(1)?;
        }
        gpu.flush()?;
        let t = Instant::now();
        stepper.macro_list(cpu, params, &self.c_all)?;
        out.cpu.compute += t.elapsed().as_secs_f64();
        gpu.sync()?;

        let t = Instant::now();
        gpu.link_send(&self.g2c_m, Buffer::M)?;
        stepper.pack_m(cpu.m(), &self.c2g.m_src, gpu.link_buffer_mut(&self.c2g_m)?)?;
        gpu.link_upload(&self.c2g_m)?;
        gpu.link_unpack(&self.c2g_m, Buffer::M)?;
        stepper.unpack_m(cpu.m_mut(), &self.g2c.m_dst, gpu.link_wait(&self.g2c_m)?.0)?;
        gpu.sync()?;
        exchange += t.elapsed().as_secs_f64();

        if timing {
            gpu.mark(2)?;
        }
        gpu.collide_push_list(params, &self.g_all)?;
        if timing {
            gpu.mark(3)?;
        }
        gpu.flush()?;
        let t = Instant::now();
        stepper.collide_push_list(cpu, params, &self.c_all)?;
        out.cpu.compute += t.elapsed().as_secs_f64();
        gpu.sync()?;

        let t = Instant::now();
        gpu.link_send(&self.g2c_f, Buffer::FDst)?;
        stepper.pack(
            cpu.f_dst_bits(),
            &self.c2g.f_src,
            gpu.link_buffer_mut(&self.c2g_f)?,
        )?;
        gpu.link_upload(&self.c2g_f)?;
        gpu.swap()?;
        gpu.link_unpack(&self.c2g_f, Buffer::FSrc)?;
        cpu.swap();
        stepper.unpack(
            cpu.f_src_bits_mut(),
            &self.g2c.f_dst,
            gpu.link_wait(&self.g2c_f)?.0,
        )?;
        gpu.sync()?;
        exchange += t.elapsed().as_secs_f64();

        out.gpu.wait = exchange;
        out.cpu.wait = exchange;
        if timing {
            out.gpu.compute = gpu.mark_elapsed(0, 1)? + gpu.mark_elapsed(2, 3)?;
            out.gpu.transfer =
                gpu.send_times(&self.g2c_m)?.copy + gpu.send_times(&self.g2c_f)?.copy;
            out.cpu.transfer =
                gpu.recv_times(&self.c2g_m)?.copy + gpu.recv_times(&self.c2g_f)?.copy;
        }
        Ok(out)
    }

    /// Waits for the GPU.
    pub fn sync(&mut self) -> Result<(), KernelError> {
        self.gpu.sync()
    }

    /// The range record ([`crate::range`]) of the integer phases of both devices since the
    /// level was created or the record was cleared. Waits for the GPU.
    pub fn range_flags(&mut self) -> Result<u32, KernelError> {
        Ok(self.gpu.range_flags()? | self.cpu.range_flags())
    }

    pub fn clear_range_flags(&mut self) -> Result<(), KernelError> {
        self.cpu.clear_range_flags();
        self.gpu.clear_range_flags()
    }

    /// Writes `F_src` and M of every patch back into the undivided level, each from the
    /// device that owns it.
    pub fn collect(&mut self, level: &mut HostLevel) -> Result<(), KernelError> {
        if level.storage() != self.cpu.storage() {
            return Err(KernelError::invalid(
                "CoupledLevel: the level to collect into has another storage format",
            ));
        }
        self.gpu.sync()?;
        let all = 0..self.gpu_global.len();
        self.gpu.download_f(&mut self.gpu_host, all.clone())?;
        self.gpu.download_m(&mut self.gpu_host, all)?;
        for (part, global, owned) in [
            (&self.gpu_host, &self.gpu_global, self.gpu_owned),
            (&self.cpu, &self.cpu_global, self.cpu_owned),
        ] {
            for (l, &g) in global[..owned].iter().enumerate() {
                let g = g as usize;
                if g >= level.n_patches() {
                    return Err(KernelError::invalid(
                        "CoupledLevel: the level to collect into is too small",
                    ));
                }
                level.f_src_bits_mut()[g * F_PER_PATCH..(g + 1) * F_PER_PATCH]
                    .copy_from_slice(&part.f_src_bits()[l * F_PER_PATCH..(l + 1) * F_PER_PATCH]);
                level.m_mut()[g * M_PER_PATCH..(g + 1) * M_PER_PATCH]
                    .copy_from_slice(&part.m()[l * M_PER_PATCH..(l + 1) * M_PER_PATCH]);
            }
        }
        Ok(())
    }
}
