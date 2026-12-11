//! A level shared by two devices (`docs/DESIGN.md` section 7.2): the phases on patch lists,
//! the pack and unpack primitives, the lists of what crosses between the devices, and the
//! complete step with the GPU and the CPU computing at the same time while the exchange is
//! in flight. Everything is compared bit for bit with the plain CPU step.

mod common;

use std::collections::BTreeSet;

use common::{SplitMix64, bits_of, count_diff};
use lbm_core::{FLAG_FLUID, PATCH_CELLS};
use lbm_kernels::{
    AxisBc, Buffer, CoupledLevel, CpuStepper, DevicePart, ExchangeMode, GpuLevel, HostLevel,
    KernelError, LinkData, Params, PatchList, SlotList, Storage, UniformBox, direction_lists,
    gpu_fmad_enabled, split_level,
};

const F_PER_PATCH: usize = 27 * PATCH_CELLS;
const M_PER_PATCH: usize = 4 * PATCH_CELLS;
/// A NaN pattern no computation produces.
const POISON: u64 = 0x7FF8_0BAD_0BAD_0001;

fn case_params() -> Params {
    let mut p = Params::new(0.003, 0.6);
    p.sigma = 0.9;
    // a uniform force that differs from the one of the step before (`docs/spec/force.md` 2.1)
    p.force = lbm_kernels::force::ForceStep::uniform([1e-5, -2e-6, 3e-6], [2e-6, 1e-6, -4e-6]);
    p
}

/// A box in Morton order started from a smooth flow with cell-scale noise. With `walls` it
/// is periodic along x and has moving walls on y and z, else it is periodic.
fn build_case(np: [usize; 3], walls: bool, storage: Storage) -> (UniformBox, HostLevel) {
    let (bc, wall_u) = if walls {
        (
            [
                AxisBc::Periodic,
                AxisBc::Walls { lo: 0, hi: 1 },
                AxisBc::Walls { lo: 2, hi: 3 },
            ],
            vec![
                [0.0; 3],
                [0.08, 0.0, -0.03],
                [0.02, -0.04, 0.0],
                [0.0, 0.05, 0.0],
            ],
        )
    } else {
        ([AxisBc::Periodic; 3], vec![])
    };
    let grid = UniformBox::new(np, bc, true).unwrap();
    let mut level = grid.build(storage, wall_u).unwrap();
    let n = grid.n_cells();
    grid.init_equilibrium(&mut level, |x| {
        let mut rng = SplitMix64((x[0] + n[0] * (x[1] + n[1] * x[2])) as u64 ^ 0x5EED);
        let phase = 2.0 * std::f64::consts::PI * x[0] as f64 / n[0] as f64;
        let rho = 1.0 + 0.01 * rng.range(-1.0, 1.0);
        let u = [
            0.04 * phase.sin() + 0.01 * rng.range(-1.0, 1.0),
            0.03 * phase.cos() + 0.01 * rng.range(-1.0, 1.0),
            0.01 * rng.range(-1.0, 1.0),
        ];
        (rho, u)
    })
    .unwrap();
    (grid, level)
}

/// Device 0 owns the first `split` patches of the Morton order, device 1 the rest.
fn owners(n: usize, split: usize) -> Vec<u8> {
    (0..n).map(|p| (p >= split) as u8).collect()
}

fn reference(level: &HostLevel, steps: usize) -> HostLevel {
    let mut r = level.clone();
    let stepper = CpuStepper::new(8).unwrap();
    let params = case_params();
    for _ in 0..steps {
        stepper.step(&mut r, &params).unwrap();
    }
    r
}

/// Differing F slots of fluid cells and differing M elements of all cells.
fn compare(a: &HostLevel, b: &HostLevel) -> (usize, usize) {
    let mut df = 0;
    for p in 0..a.n_patches() {
        for c in 0..PATCH_CELLS {
            if a.flags()[p * PATCH_CELLS + c] != FLAG_FLUID {
                continue;
            }
            for q in 0..27 {
                let i = (p * 27 + q) * PATCH_CELLS + c;
                df += (a.f_src_bits()[i] != b.f_src_bits()[i]) as usize;
            }
        }
    }
    (df, count_diff(&bits_of(a.m()), &bits_of(b.m())).0)
}

#[test]
fn phases_on_patch_lists_equal_the_full_step() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let steps = 40;
    let params = case_params();
    let (_, level) = build_case([6, 4, 3], true, Storage::Fp64);
    let n = level.n_patches();
    let expected = reference(&level, steps);

    // two interleaved sets, neither of them a range
    let mut rng = SplitMix64(11);
    let pick: Vec<bool> = (0..n).map(|_| rng.unit() < 0.4).collect();
    let first = PatchList::new((0..n as u64).filter(|&p| pick[p as usize]).collect()).unwrap();
    let second = first.complement(n).unwrap();
    assert!(!first.is_empty() && !second.is_empty());

    let stepper = CpuStepper::new(8).unwrap();
    let mut cpu = level.clone();
    for _ in 0..steps {
        stepper.macro_list(&mut cpu, &params, &first).unwrap();
        stepper.macro_list(&mut cpu, &params, &second).unwrap();
        stepper
            .collide_push_list(&mut cpu, &params, &second)
            .unwrap();
        stepper
            .collide_push_list(&mut cpu, &params, &first)
            .unwrap();
        cpu.swap();
    }
    let (df_cpu, _) = count_diff(expected.f_src_bits(), cpu.f_src_bits());
    let (dm_cpu, _) = count_diff(&bits_of(expected.m()), &bits_of(cpu.m()));

    let mut host = level.clone();
    let mut gpu = GpuLevel::from_host(0, &mut host).unwrap();
    let (g_first, g_second) = (
        gpu.create_patch_list(&first).unwrap(),
        gpu.create_patch_list(&second).unwrap(),
    );
    for _ in 0..steps {
        gpu.macro_list(&params, &g_first).unwrap();
        gpu.macro_list(&params, &g_second).unwrap();
        gpu.collide_push_list(&params, &g_second).unwrap();
        gpu.collide_push_list(&params, &g_first).unwrap();
        gpu.swap().unwrap();
    }
    gpu.download_f(&mut host, 0..n).unwrap();
    gpu.download_m(&mut host, 0..n).unwrap();
    let (df_gpu, _) = count_diff(expected.f_src_bits(), host.f_src_bits());
    let (dm_gpu, _) = count_diff(&bits_of(expected.m()), &bits_of(host.m()));
    println!(
        "{steps} steps on two patch lists ({} and {} of {n} patches) against the full step: \
         CPU {df_cpu} F slots and {dm_cpu} M values differ, GPU {df_gpu} and {dm_gpu} (all must be 0)",
        first.len(),
        second.len()
    );
    assert_eq!((df_cpu, dm_cpu), (0, 0));
    if gpu_fmad_enabled() {
        println!("GPU built with FMA contraction: its bit comparison is skipped");
    } else {
        assert_eq!((df_gpu, dm_gpu), (0, 0));
    }

    // a list that leaves the level, a list of another level
    let outside = PatchList::new(vec![0, n as u64]).unwrap();
    assert!(stepper.macro_list(&mut cpu, &params, &outside).is_err());
    assert!(gpu.create_patch_list(&outside).is_err());
    let mut other = GpuLevel::new(0, 2, 0, Storage::Fp64).unwrap();
    let foreign = other
        .create_patch_list(&PatchList::from_range(0..2).unwrap())
        .unwrap();
    let err = gpu.macro_list(&params, &foreign).unwrap_err();
    println!("list of another level: {err}");
    gpu.destroy_patch_list(g_first).unwrap();
    assert!(gpu.macro_list(&params, &g_first).is_err());
}

#[test]
fn links_move_exactly_the_listed_elements() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let n = 9usize;
    let mut rng = SplitMix64(5);
    let f_src: Vec<u64> = (0..n * F_PER_PATCH).map(|_| rng.next_u64()).collect();
    let f_dst: Vec<u64> = (0..n * F_PER_PATCH).map(|_| rng.next_u64()).collect();
    let m: Vec<f64> = (0..n * M_PER_PATCH)
        .map(|_| f64::from_bits(rng.next_u64()))
        .collect();
    let mut gpu = GpuLevel::new(0, n, 0, Storage::Fp64).unwrap();
    gpu.upload(Buffer::FSrc, 0, &f_src).unwrap();
    gpu.upload(Buffer::FDst, 0, &f_dst).unwrap();
    gpu.upload(Buffer::M, 0, &m).unwrap();
    let stepper = CpuStepper::new(4).unwrap();

    // send: any elements, repeats allowed, in list order
    let f_list = SlotList::new(
        (0..5000)
            .map(|_| rng.next_u64() % (n * F_PER_PATCH) as u64)
            .collect(),
    );
    let m_list = SlotList::new(
        (0..700)
            .map(|_| rng.next_u64() % (n * M_PER_PATCH) as u64)
            .collect(),
    );
    let send_f = gpu.create_send_link(LinkData::F, &f_list).unwrap();
    let send_m = gpu.create_send_link(LinkData::M, &m_list).unwrap();
    let mut packed = vec![0u64; f_list.len()];
    let mut wrong = 0usize;
    for (buffer, host) in [(Buffer::FSrc, &f_src), (Buffer::FDst, &f_dst)] {
        gpu.link_send(&send_f, buffer).unwrap();
        let (data, _) = gpu.link_wait(&send_f).unwrap();
        stepper.pack(host, &f_list, &mut packed).unwrap();
        wrong += count_diff(data, &packed).0;
    }
    gpu.link_send(&send_m, Buffer::M).unwrap();
    let mut packed_m = vec![0u64; m_list.len()];
    stepper.pack_m(&m, &m_list, &mut packed_m).unwrap();
    wrong += count_diff(gpu.link_wait(&send_m).unwrap().0, &packed_m).0;
    let t = gpu.send_times(&send_f).unwrap();
    println!(
        "send links: {} F and {} M elements, {wrong} differ from the host pack (must be 0); \
         last F copy {:.1} us",
        2 * f_list.len(),
        m_list.len(),
        t.copy * 1e6
    );
    assert_eq!(wrong, 0);
    assert!(t.copy >= 0.0 && t.stream_wait == 0.0);

    // receive: distinct elements; everything else stays
    let mut picked = BTreeSet::new();
    while picked.len() < 3000 {
        picked.insert(rng.next_u64() % (n * F_PER_PATCH) as u64);
    }
    let mut order: Vec<u64> = picked.into_iter().collect();
    for i in (1..order.len()).rev() {
        order.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
    }
    let r_list = SlotList::new(order);
    let recv_f = gpu.create_recv_link(LinkData::F, &r_list).unwrap();
    let values: Vec<u64> = (0..r_list.len()).map(|_| rng.next_u64()).collect();
    gpu.link_buffer_mut(&recv_f)
        .unwrap()
        .copy_from_slice(&values);
    gpu.link_upload(&recv_f).unwrap();
    gpu.link_unpack(&recv_f, Buffer::FDst).unwrap();
    let mut expected = f_dst.clone();
    stepper.unpack(&mut expected, &r_list, &values).unwrap();
    let mut got = vec![0u64; n * F_PER_PATCH];
    gpu.download(Buffer::FDst, 0, &mut got).unwrap();
    let (diff, _) = count_diff(&expected, &got);
    let mut untouched = vec![0u64; n * F_PER_PATCH];
    gpu.download(Buffer::FSrc, 0, &mut untouched).unwrap();
    let t = gpu.recv_times(&recv_f).unwrap();
    println!(
        "receive link: {} F elements unpacked, {diff} elements of F_dst differ from the host \
         unpack (must be 0); copy {:.1} us, stream waited {:.1} us",
        r_list.len(),
        t.copy * 1e6,
        t.stream_wait * 1e6
    );
    assert_eq!(diff, 0);
    assert_eq!(count_diff(&f_src, &untouched).0, 0);

    // misuse is refused with a message instead of touching memory
    let twice = SlotList::new(vec![3, 4, 3]);
    let outside = SlotList::new(vec![(n * M_PER_PATCH) as u64]);
    let errors: Vec<KernelError> = vec![
        gpu.create_recv_link(LinkData::F, &twice).unwrap_err(),
        gpu.create_send_link(LinkData::M, &outside).unwrap_err(),
        gpu.link_send(&send_m, Buffer::FSrc).unwrap_err(),
        gpu.link_send(&send_f, Buffer::M).unwrap_err(),
        gpu.link_unpack(&recv_f, Buffer::FDst).unwrap_err(),
        stepper.pack(&f_src, &f_list, &mut packed[1..]).unwrap_err(),
        stepper
            .pack_m(&m[..10], &m_list, &mut packed_m)
            .unwrap_err(),
    ];
    for e in &errors {
        println!("refused: {e}");
    }
    let mut other = GpuLevel::new(0, 1, 0, Storage::Fp64).unwrap();
    assert!(other.link_send(&send_f, Buffer::FSrc).is_err());
    gpu.destroy_send_link(send_m).unwrap();
    assert!(gpu.link_send(&send_m, Buffer::M).is_err());
    gpu.destroy_recv_link(recv_f).unwrap();

    // an empty link is legal and moves nothing
    let empty = gpu
        .create_send_link(LinkData::M, &SlotList::new(vec![]))
        .unwrap();
    gpu.link_send(&empty, Buffer::M).unwrap();
    assert!(gpu.link_wait(&empty).unwrap().0.is_empty());

    // marks order the queue and give non-negative times
    gpu.mark(0).unwrap();
    gpu.link_send(&send_f, Buffer::FSrc).unwrap();
    gpu.mark(1).unwrap();
    gpu.flush().unwrap();
    let dt = gpu.mark_elapsed(0, 1).unwrap();
    assert!((0.0..1.0).contains(&dt), "mark time {dt}");
    assert!(gpu.mark_elapsed(0, 7).is_err());
    assert!(gpu.mark(lbm_kernels::GPU_MARKS).is_err());
}

/// The F elements of `range` patches of a buffer that are not POISON.
fn written(buffer: &[u64], patches: std::ops::Range<usize>) -> BTreeSet<u64> {
    (patches.start * F_PER_PATCH..patches.end * F_PER_PATCH)
        .filter(|&i| buffer[i] != POISON)
        .map(|i| i as u64)
        .collect()
}

#[test]
fn exchange_lists_name_exactly_what_crosses() {
    let params = case_params();
    let stepper = CpuStepper::new(4).unwrap();
    for walls in [true, false] {
        let (_, level) = build_case([6, 4, 3], walls, Storage::Fp64);
        let n = level.n_patches();
        let [mut a, mut b] = split_level(&level, &owners(n, 5 * n / 8)).unwrap();
        let lists = [
            direction_lists(&a.view(), &b.view()).unwrap(),
            direction_lists(&b.view(), &a.view()).unwrap(),
        ];
        let mut pushed_across = Vec::new();
        let mut left_empty = Vec::new();
        for part in [&mut a, &mut b] {
            let owned = PatchList::from_range(0..part.n_owned).unwrap();
            let n_local = part.level.n_patches();
            part.level.f_dst_bits_mut().fill(POISON);
            stepper
                .collide_push_list(&mut part.level, &params, &owned)
                .unwrap();
            // slots of the copies that the owned cells wrote
            pushed_across.push(written(part.level.f_dst_bits(), part.n_owned..n_local));
            // slots of owned fluid cells that nobody on this device wrote
            let empty: BTreeSet<u64> = (0..part.n_owned * F_PER_PATCH)
                .filter(|&i| {
                    let cell = (i / F_PER_PATCH) * PATCH_CELLS + i % PATCH_CELLS;
                    part.level.flags()[cell] == FLAG_FLUID && part.level.f_dst_bits()[i] == POISON
                })
                .map(|i| i as u64)
                .collect();
            left_empty.push(empty);
        }
        for (d, l) in lists.iter().enumerate() {
            let src: BTreeSet<u64> = l.f_src.as_slice().iter().copied().collect();
            let dst: BTreeSet<u64> = l.f_dst.as_slice().iter().copied().collect();
            println!(
                "{} box, device {d} -> {}: {} F slots and {} M values per step ({} bytes); \
                 list equals the slots pushed into the copies: {}, and the slots the receiver \
                 lacks: {}",
                if walls { "walled" } else { "periodic" },
                1 - d,
                l.f_src.len(),
                l.m_src.len(),
                l.bytes_per_step(),
                src == pushed_across[d],
                dst == left_empty[1 - d]
            );
            assert_eq!(src.len(), l.f_src.len());
            assert!(src == pushed_across[d]);
            assert!(dst == left_empty[1 - d]);
            assert!(l.m_dst.is_distinct() && l.f_dst.is_distinct());
        }
    }
}

/// Copies the owned patches of a part back into the undivided level.
fn collect(part: &DevicePart, level: &mut HostLevel) {
    for (l, &g) in part.global[..part.n_owned].iter().enumerate() {
        let g = g as usize;
        level.f_src_bits_mut()[g * F_PER_PATCH..(g + 1) * F_PER_PATCH]
            .copy_from_slice(&part.level.f_src_bits()[l * F_PER_PATCH..(l + 1) * F_PER_PATCH]);
        level.m_mut()[g * M_PER_PATCH..(g + 1) * M_PER_PATCH]
            .copy_from_slice(&part.level.m()[l * M_PER_PATCH..(l + 1) * M_PER_PATCH]);
    }
}

#[test]
fn two_parts_with_the_listed_exchange_equal_the_undivided_level() {
    // Both parts on the CPU, in the order of DESIGN.md section 7.2: border set, pack,
    // interior set, unpack. Before every exchange the copies are poisoned, so a value that
    // the lists miss would spread NaN, and a value packed too early would be stale.
    let steps = 60;
    let params = case_params();
    let stepper = CpuStepper::new(4).unwrap();
    for (walls, share) in [(true, 0.3), (true, 0.7), (false, 0.55)] {
        let (_, level) = build_case([6, 4, 5], walls, Storage::Fp64);
        let n = level.n_patches();
        let expected = reference(&level, steps);
        let split = (share * n as f64) as usize;
        let mut parts = split_level(&level, &owners(n, split)).unwrap();
        let lists = [
            direction_lists(&parts[0].view(), &parts[1].view()).unwrap(),
            direction_lists(&parts[1].view(), &parts[0].view()).unwrap(),
        ];
        let sets: Vec<(PatchList, PatchList)> = parts
            .iter()
            .map(|p| p.view().border_and_interior().unwrap())
            .collect();
        let mut wire_m = [
            vec![0u64; lists[0].m_src.len()],
            vec![0u64; lists[1].m_src.len()],
        ];
        let mut wire_f = [
            vec![0u64; lists[0].f_src.len()],
            vec![0u64; lists[1].f_src.len()],
        ];
        for _ in 0..steps {
            for d in 0..2 {
                let p = &mut parts[d];
                let owned = p.n_owned;
                p.level.m_mut()[owned * M_PER_PATCH..].fill(f64::from_bits(POISON));
                p.level.f_dst_bits_mut()[owned * F_PER_PATCH..].fill(POISON);
                stepper
                    .macro_list(&mut p.level, &params, &sets[d].0)
                    .unwrap();
                stepper
                    .pack_m(p.level.m(), &lists[d].m_src, &mut wire_m[d])
                    .unwrap();
                stepper
                    .macro_list(&mut p.level, &params, &sets[d].1)
                    .unwrap();
            }
            for d in 0..2 {
                let p = &mut parts[d];
                stepper
                    .unpack_m(p.level.m_mut(), &lists[1 - d].m_dst, &wire_m[1 - d])
                    .unwrap();
                stepper
                    .collide_push_list(&mut p.level, &params, &sets[d].0)
                    .unwrap();
                stepper
                    .pack(p.level.f_dst_bits(), &lists[d].f_src, &mut wire_f[d])
                    .unwrap();
                stepper
                    .collide_push_list(&mut p.level, &params, &sets[d].1)
                    .unwrap();
            }
            for d in 0..2 {
                let p = &mut parts[d];
                p.level.swap();
                stepper
                    .unpack(
                        p.level.f_src_bits_mut(),
                        &lists[1 - d].f_dst,
                        &wire_f[1 - d],
                    )
                    .unwrap();
            }
        }
        let mut got = level.clone();
        collect(&parts[0], &mut got);
        collect(&parts[1], &mut got);
        let (df, dm) = compare(&expected, &got);
        println!(
            "{} box of {n} patches split at {split}, {steps} steps, border {} + interior {} | \
             border {} + interior {}: {df} F slots and {dm} M values differ (must be 0)",
            if walls { "walled" } else { "periodic" },
            sets[0].0.len(),
            sets[0].1.len(),
            sets[1].0.len(),
            sets[1].1.len()
        );
        assert_eq!((df, dm), (0, 0));
    }
}

#[test]
fn gpu_and_cpu_with_overlapped_exchange_equal_the_cpu_only_run() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    if gpu_fmad_enabled() {
        println!("GPU built with FMA contraction: bit comparison of the coupled run skipped");
        return;
    }
    let steps = 300;
    let params = case_params();
    println!(
        "level split along the Morton order between GPU 0 and the CPU (8 threads), {steps} steps, \
         against the CPU-only run:"
    );
    println!(
        "  box        storage  split     mode         lead  timers  F diff  M diff  bytes/step G->C  C->G    \
         wait GPU    wait CPU"
    );
    let cases = [
        // walls, storage, GPU share, mode, GPU lead, device timers
        (
            true,
            Storage::Fp64,
            0.82,
            ExchangeMode::Overlapped,
            0.0,
            true,
        ),
        (
            true,
            Storage::Fp64,
            0.82,
            ExchangeMode::Overlapped,
            0.0,
            false,
        ),
        (
            true,
            Storage::Fp64,
            0.82,
            ExchangeMode::Overlapped,
            0.5,
            true,
        ),
        (
            true,
            Storage::Fp64,
            0.82,
            ExchangeMode::Overlapped,
            1.0,
            false,
        ),
        (
            true,
            Storage::Fp64,
            0.35,
            ExchangeMode::Overlapped,
            0.0,
            true,
        ),
        (
            true,
            Storage::Fp64,
            0.82,
            ExchangeMode::Synchronous,
            0.0,
            true,
        ),
        (
            false,
            Storage::Fp64,
            0.6,
            ExchangeMode::Overlapped,
            0.3,
            false,
        ),
        (
            false,
            Storage::Fp64,
            0.6,
            ExchangeMode::Synchronous,
            0.0,
            false,
        ),
        (
            true,
            Storage::Fx64 { frac: 40 },
            0.7,
            ExchangeMode::Overlapped,
            0.5,
            true,
        ),
    ];
    for (walls, storage, share, mode, lead, timing) in cases {
        let (_, level) = build_case([8, 6, 5], walls, storage);
        let n = level.n_patches();
        let expected = reference(&level, steps);
        let split = (share * n as f64) as usize;
        let mut pair = CoupledLevel::new(0, &level, &owners(n, split), 8).unwrap();
        pair.set_timing(timing);
        assert!(pair.set_gpu_lead(1.5).is_err());
        pair.set_gpu_lead(lead).unwrap();
        // with a lead of a half or more the CPU also runs its phases in one go
        pair.set_cpu_whole(lead >= 0.5);
        for _ in 0..steps {
            pair.step(&params, mode).unwrap();
        }
        let (mean, counted) = pair.take_counters();
        let mut got = level.clone();
        pair.collect(&mut got).unwrap();
        let (df, dm) = compare(&expected, &got);
        let sizes = pair.sizes();
        println!(
            "  {:9}  {:7}  {split:3}|{:3}   {:11}  {lead:4.1}  {:6}  {df:6}  {dm:6}  {:15}  {:6}  {:8.1} us  {:8.1} us",
            if walls { "walled" } else { "periodic" },
            if storage == Storage::Fp64 {
                "fp64"
            } else {
                "fx64"
            },
            n - split,
            format!("{mode:?}").to_lowercase(),
            if timing { "on" } else { "off" },
            mean.gpu.bytes_sent,
            mean.cpu.bytes_sent,
            mean.gpu.wait * 1e6,
            mean.cpu.wait * 1e6
        );
        assert_eq!((df, dm), (0, 0));
        assert_eq!(counted, steps as u64);
        assert_eq!(
            mean.gpu.bytes_sent,
            sizes.gpu_to_cpu[0] + sizes.gpu_to_cpu[1]
        );
        assert_eq!(
            mean.cpu.bytes_sent,
            sizes.cpu_to_gpu[0] + sizes.cpu_to_gpu[1]
        );
        assert!(mean.gpu.bytes_sent > 0 && mean.cpu.bytes_sent > 0);
        assert!(mean.wall > 0.0 && mean.cpu.compute > 0.0);
        assert!(mean.gpu.wait >= 0.0 && mean.cpu.wait >= 0.0);
        if timing {
            assert!(mean.gpu.compute > 0.0 && mean.gpu.transfer > 0.0 && mean.cpu.transfer > 0.0);
        }
        assert_eq!(sizes.gpu_owned, split);
        assert_eq!(sizes.cpu_owned, n - split);
    }
}

#[test]
fn a_split_needs_two_owners_and_matching_parts() {
    let (_, level) = build_case([4, 2, 2], false, Storage::Fp64);
    let n = level.n_patches();
    assert!(split_level(&level, &owners(n, 0)).is_err());
    assert!(split_level(&level, &owners(n, n)).is_err());
    assert!(split_level(&level, &owners(n - 1, 3)).is_err());
    let [a, b] = split_level(&level, &owners(n, 6)).unwrap();
    // a part against itself is not a valid pair
    let err = direction_lists(&a.view(), &a.view()).unwrap_err();
    println!("part paired with itself: {err}");
    // flags that differ between the devices are caught
    let mut b_wrong = b.clone();
    let border = b_wrong.view().border_and_interior().unwrap().0;
    let p = border.as_slice()[0] as usize;
    b_wrong.level.flags_mut()[p * PATCH_CELLS..(p + 1) * PATCH_CELLS].fill(lbm_core::FLAG_INACTIVE);
    let err = direction_lists(&a.view(), &b_wrong.view()).unwrap_err();
    println!("flags differ: {err}");
    assert!(direction_lists(&a.view(), &b.view()).is_ok());
}
