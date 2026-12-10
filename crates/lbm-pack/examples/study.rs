//! The measurements quoted in `docs/reports/compression.md`.
//!
//! ```text
//! study table <set> [block=N]     ratio, speed and memory of every candidate
//! study blocks <set>              ratio, speed and memory against the block size
//! study threads <set> [block=N]   speed against the number of threads
//! study moments <set>             what storing density, momentum and stress would cost
//! study dump <set> <dir>          raw buffers for tools/packbench
//! study vtk <set> <dir>           VTK files and the zlib levels of the VTK writer
//! ```
//!
//! `<set>` is a run directory under `runs/` (its newest checkpoint; fp64 checkpoints are
//! also measured converted to fixed point) or `syn:<case>:<fp64|fx62>` for a 64^3 box made
//! here (`sound3`, `sound6`, `sound9`, `vort`, `uni1`, `uni3`, `mixed`).
#[path = "../devsrc/data.rs"]
mod data;

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use data::{Kind, State};
use lbm_core::{C, PATCH_CELLS, Q};
use lbm_pack::{Group, Method, Options, Order, Stage, Transform};
use rayon::prelude::*;

/// Counts the bytes on the heap and their peak.
struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(n: usize) {
    let now = CURRENT.fetch_add(n, Relaxed) + n;
    PEAK.fetch_max(now, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: AllocLayout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            grow(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: AllocLayout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            grow(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: AllocLayout) {
        unsafe { System.dealloc(p, l) };
        CURRENT.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: AllocLayout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            if new >= l.size() {
                grow(new - l.size());
            } else {
                CURRENT.fetch_sub(l.size() - new, Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// Heap bytes in use now; the peak starts again from here.
fn mark() -> usize {
    let now = CURRENT.load(Relaxed);
    PEAK.store(now, Relaxed);
    now
}

fn peak_above(base: usize) -> usize {
    PEAK.load(Relaxed).saturating_sub(base)
}

/// Shortest of repeated runs, at least two and at least `min_s` seconds in all.
fn timed<T>(min_s: f64, mut work: impl FnMut() -> T) -> (T, f64) {
    let mut best = f64::MAX;
    let mut spent = 0.0;
    let mut runs = 0;
    loop {
        let t = Instant::now();
        let r = work();
        let dt = t.elapsed().as_secs_f64();
        best = best.min(dt);
        spent += dt;
        runs += 1;
        if runs >= 2 && spent >= min_s {
            return (r, best);
        }
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
}

fn pack_kind(kind: Kind) -> lbm_pack::Kind {
    data::pack_kind(kind)
}

/// The candidates: transforms and entropy stages.
fn candidates() -> Vec<(&'static str, Method)> {
    let tr = |order: Order, cross: bool, neighbours: bool| {
        Some(Transform {
            order,
            cross,
            neighbours,
        })
    };
    let fixed = |k: u8| Order::Fixed([k; 3]);
    let lengths = Stage::Lengths;
    vec![
        ("zlib-1, as stored", Method::deflate(1, Group::None)),
        ("zlib-1, bytes grouped", Method::deflate(1, Group::Bytes)),
        ("zlib-6, bytes grouped", Method::deflate(6, Group::Bytes)),
        ("zlib-6, bits grouped", Method::deflate(6, Group::Bits)),
        (
            "leading-bit packing",
            Method {
                transform: tr(fixed(0), false, false),
                stage: lengths,
            },
        ),
        (
            "difference along x in patch",
            Method {
                transform: tr(Order::Fixed([1, 0, 0]), false, false),
                stage: lengths,
            },
        ),
        (
            "Lorenzo in patch",
            Method {
                transform: tr(fixed(1), false, false),
                stage: lengths,
            },
        ),
        (
            "Lorenzo across patches",
            Method {
                transform: tr(fixed(1), false, true),
                stage: lengths,
            },
        ),
        (
            "order 4 across patches",
            Method {
                transform: tr(fixed(4), false, true),
                stage: lengths,
            },
        ),
        (
            "moments only (directions)",
            Method {
                transform: tr(fixed(0), true, false),
                stage: lengths,
            },
        ),
        ("order 1 + directions", Method::predictive(1)),
        ("order 2 + directions", Method::predictive(2)),
        ("order 4 + directions", Method::predictive(4)),
        ("adaptive order + directions", Method::adaptive(4)),
        (
            "best order + directions",
            Method {
                transform: tr(Order::Best(4), true, true),
                stage: lengths,
            },
        ),
        (
            "order 4 + directions, zlib-1 bytes",
            Method {
                transform: tr(fixed(4), true, true),
                stage: Stage::Deflate {
                    level: 1,
                    group: Group::Bytes,
                },
            },
        ),
        (
            "order 4 + directions, zlib-6 bits",
            Method {
                transform: tr(fixed(4), true, true),
                stage: Stage::Deflate {
                    level: 6,
                    group: Group::Bits,
                },
            },
        ),
    ]
}

fn syn_state(case: &str, fmt: &str) -> State {
    let n = [64usize; 3];
    let mixed_v = data::vortices(n, 0.1, data::flow(0.1), true);
    let mixed_s = data::sound(n, 1e-6, [0.0; 3]);
    let (name, init): (&str, Box<data::Field>) = match case {
        "sound3" => (
            "sound 1e-3 at rest",
            Box::new(data::sound(n, 1e-3, [0.0; 3])),
        ),
        "sound6" => (
            "sound 1e-6 at rest",
            Box::new(data::sound(n, 1e-6, [0.0; 3])),
        ),
        "sound9" => (
            "sound 1e-9 at rest",
            Box::new(data::sound(n, 1e-9, [0.0; 3])),
        ),
        "vort" => (
            "vortices Ma 0.1",
            Box::new(data::vortices(n, 0.1, [0.0; 3], false)),
        ),
        "uni1" => (
            "uniform Ma 0.1 + sound 1e-6",
            Box::new(data::sound(n, 1e-6, data::flow(0.1))),
        ),
        "uni3" => (
            "uniform Ma 0.3 + sound 1e-6",
            Box::new(data::sound(n, 1e-6, data::flow(0.3))),
        ),
        "mixed" => (
            "Ma 0.1, vortex ball, sound 1e-6",
            Box::new(move |x, y, z| {
                let (_, u) = mixed_v(x, y, z);
                let (drho, s) = mixed_s(x, y, z);
                (drho, [u[0] + s[0], u[1] + s[1], u[2] + s[2]])
            }),
        ),
        _ => panic!("unknown synthetic case {case}"),
    };
    let steps = 200;
    match fmt {
        "fp64" => data::run_fp64(name, n, 0.002, steps, init.as_ref()),
        "fx62" => data::run_fx62(name, n, 0.002, steps, init.as_ref()),
        _ => panic!("format must be fp64 or fx62"),
    }
}

/// The states of a set: a checkpoint as stored and in fixed point, or one synthetic box.
fn load_set(set: &str) -> Vec<State> {
    if let Some(rest) = set.strip_prefix("syn:") {
        let mut it = rest.split(':');
        let case = it.next().expect("case");
        let fmt = it.next().unwrap_or("fp64");
        return vec![syn_state(case, fmt)];
    }
    let path = data::checkpoint_paths()
        .into_iter()
        .find(|p| {
            p.parent()
                .and_then(|d| d.parent())
                .and_then(|d| d.file_name())
                .is_some_and(|n| n == set)
        })
        .unwrap_or_else(|| panic!("no checkpoint for {set}"));
    let s = data::load_checkpoint(&path).expect("checkpoint");
    if s.kind == Kind::Fp64 {
        // A fixed-point checkpoint of the same state has the same size.
        let mut fx = s.to_fixed_dithered();
        fx.file_bytes = s.file_bytes;
        vec![s, fx]
    } else {
        vec![s]
    }
}

/// Bytes of the checkpoint file apart from the distributions: `(everything but the flags,
/// the flags after zlib-6)`. Header, padding, topology and configuration are counted as
/// they are.
fn other_sections(s: &State) -> (u64, u64) {
    if s.file_bytes == 0 {
        return (0, 0);
    }
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
    e.write_all(&s.flags).expect("in memory");
    let flags = e.finish().expect("in memory").len() as u64;
    (s.file_bytes - s.f_bytes() - s.flags.len() as u64, flags)
}

fn fluid_values(s: &State) -> u64 {
    s.fluid_cells() as u64 * Q as u64
}

fn table(set: &str, block: usize) {
    let threads = rayon::current_num_threads();
    let one = pool(1);
    for s in load_set(set) {
        let kind = pack_kind(s.kind);
        let fluid = s.fluid_patches();
        let mb = s.f_bytes() as f64 / 1e6;
        let (rest, flags) = other_sections(&s);
        println!(
            "## {} [{}]: {} patches, {:.1} MB of distributions, {} fluid cells of {}, file {} bytes; blocks of {block} patches, {threads} threads",
            s.name,
            s.kind.name(),
            s.patches(),
            mb,
            s.fluid_cells(),
            s.patches() * PATCH_CELLS,
            s.file_bytes
        );
        println!(
            "| method | ratio, distributions | ratio, file | bits per fluid value | ratio, fluid patches | pack 1 thread MB/s | pack {threads} threads MB/s | unpack 1 thread MB/s | unpack {threads} threads MB/s | extra memory, {threads} threads, MB |"
        );
        println!("|---|---|---|---|---|---|---|---|---|---|");
        for (name, method) in candidates() {
            let opt = Options::new(method, block);
            let (packed, t_all) = timed(1.0, || {
                lbm_pack::pack(&s.f, kind, Some(&s.nbr), &opt).expect("pack")
            });
            let (_, t_one) = timed(1.0, || {
                one.install(|| lbm_pack::pack(&s.f, kind, Some(&s.nbr), &opt).expect("pack"))
            });
            let mut back = vec![0u64; s.f.len()];
            let (_, u_all) = timed(1.0, || {
                lbm_pack::unpack_into(&packed, &mut back).expect("unpack")
            });
            let (_, u_one) = timed(1.0, || {
                one.install(|| lbm_pack::unpack_into(&packed, &mut back).expect("unpack"))
            });
            assert!(back == s.f, "{name}: round trip failed");
            let fluid_packed =
                lbm_pack::pack(&fluid.f, kind, Some(&fluid.nbr), &opt).expect("pack");
            // Streaming write of runs of one block per thread into a sink.
            let mem = {
                let base = mark();
                let mut w = lbm_pack::Writer::new(std::io::sink(), kind, opt).expect("writer");
                for (r, run) in
                    s.f.chunks(threads * block * lbm_pack::PATCH_VALUES)
                        .enumerate()
                {
                    let first = r * threads * block;
                    let rows =
                        &s.nbr[first * 27..(first + run.len() / lbm_pack::PATCH_VALUES) * 27];
                    w.write(run, Some(lbm_pack::Neighbours { rows, first }))
                        .expect("write");
                }
                w.finish().expect("finish");
                peak_above(base)
            };
            let file_ratio = if s.file_bytes > 0 {
                format!(
                    "{:.3}",
                    s.file_bytes as f64 / (packed.len() as u64 + rest + flags) as f64
                )
            } else {
                "-".into()
            };
            println!(
                "| {name} | {:.3} | {file_ratio} | {:.2} | {:.3} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} |",
                s.f_bytes() as f64 / packed.len() as f64,
                packed.len() as f64 * 8.0 / fluid_values(&s) as f64,
                fluid.f_bytes() as f64 / fluid_packed.len() as f64,
                mb / t_one,
                mb / t_all,
                mb / u_one,
                mb / u_all,
                mem as f64 / 1e6
            );
        }
    }
}

fn blocks(set: &str) {
    let threads = rayon::current_num_threads();
    let method = Method::adaptive(4);
    for s in load_set(set) {
        let kind = pack_kind(s.kind);
        let mb = s.f_bytes() as f64 / 1e6;
        println!(
            "## {} [{}], adaptive order + directions, {threads} threads",
            s.name,
            s.kind.name()
        );
        println!(
            "| patches per block | block MB | blocks | ratio | pack MB/s | unpack MB/s | extra memory writing MB | per block and thread | extra memory reading MB |"
        );
        println!("|---|---|---|---|---|---|---|---|---|");
        for block in [4usize, 16, 64, 256, 1024, 4096] {
            let opt = Options::new(method, block);
            let (packed, t) = timed(1.0, || {
                lbm_pack::pack(&s.f, kind, Some(&s.nbr), &opt).expect("pack")
            });
            let mut back = vec![0u64; s.f.len()];
            let (_, u) = timed(1.0, || {
                lbm_pack::unpack_into(&packed, &mut back).expect("unpack")
            });
            assert!(back == s.f);
            let nblocks = s.patches().div_ceil(block);
            let busy = threads.min(nblocks);
            let write_mem = {
                let base = mark();
                let mut w = lbm_pack::Writer::new(std::io::sink(), kind, opt).expect("writer");
                for (r, run) in
                    s.f.chunks(threads * block * lbm_pack::PATCH_VALUES)
                        .enumerate()
                {
                    let first = r * threads * block;
                    let rows =
                        &s.nbr[first * 27..(first + run.len() / lbm_pack::PATCH_VALUES) * 27];
                    w.write(run, Some(lbm_pack::Neighbours { rows, first }))
                        .expect("write");
                }
                w.finish().expect("finish");
                peak_above(base)
            };
            let read_mem = {
                let base = mark();
                let mut r = lbm_pack::Reader::new(packed.as_slice()).expect("reader");
                let run = threads * block * lbm_pack::PATCH_VALUES;
                let mut at = 0;
                loop {
                    let end = (at + run).min(back.len());
                    let n = r.read(&mut back[at..end]).expect("read");
                    if n == 0 {
                        break;
                    }
                    at += n * lbm_pack::PATCH_VALUES;
                }
                assert!(back == s.f);
                peak_above(base)
            };
            let block_mb = (block * lbm_pack::PATCH_VALUES * 8) as f64 / 1e6;
            println!(
                "| {block} | {:.2} | {nblocks} | {:.3} | {:.0} | {:.0} | {:.1} | {:.2} | {:.1} |",
                block_mb,
                s.f_bytes() as f64 / packed.len() as f64,
                mb / t,
                mb / u,
                write_mem as f64 / 1e6,
                write_mem as f64 / (busy as f64 * block_mb * 1e6),
                read_mem as f64 / 1e6
            );
        }
    }
}

fn threads_scan(set: &str, block: usize) {
    let method = Method::adaptive(4);
    for s in load_set(set) {
        let kind = pack_kind(s.kind);
        let mb = s.f_bytes() as f64 / 1e6;
        let opt = Options::new(method, block);
        println!(
            "## {} [{}], adaptive order + directions, blocks of {block} patches ({} blocks)",
            s.name,
            s.kind.name(),
            s.patches().div_ceil(block)
        );
        println!("| threads | pack MB/s | unpack MB/s |");
        println!("|---|---|---|");
        let packed = lbm_pack::pack(&s.f, kind, Some(&s.nbr), &opt).expect("pack");
        let mut back = vec![0u64; s.f.len()];
        for n in [1usize, 2, 4, 8, 16, 32, 48, 64] {
            let p = pool(n);
            let (_, t) = timed(1.0, || {
                p.install(|| lbm_pack::pack(&s.f, kind, Some(&s.nbr), &opt).expect("pack"))
            });
            let (_, u) = timed(1.0, || {
                p.install(|| lbm_pack::unpack_into(&packed, &mut back).expect("unpack"))
            });
            println!("| {n} | {:.0} | {:.0} |", mb / t, mb / u);
        }
        assert!(back == s.f);
    }
}

/// The ten raw moments of every fluid cell (density deviation, momentum, second moments)
/// as exact integer sums of the fixed-point state, coded with the order-4 prediction of
/// the library: what a file of density, velocity and stress would cost. Not a restart.
fn moments(set: &str) {
    for s in load_set(set) {
        let fx = if s.kind == Kind::Fp64 {
            s.to_fixed_dithered()
        } else {
            s
        };
        let fluid_cells = fx.fluid_cells() as f64;
        // Ten fields stored like ten directions of the patch layout, the other 17 empty.
        let patches = fx.patches();
        let mut m = vec![0u64; patches * lbm_pack::PATCH_VALUES];
        let mut mf = vec![0u64; patches * lbm_pack::PATCH_VALUES];
        const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
        for p in 0..patches {
            for c in 0..PATCH_CELLS {
                if fx.flags[p * PATCH_CELLS + c] != 0 {
                    continue;
                }
                let mut v = [0i64; 10];
                for q in 0..Q {
                    let x = fx.f[(p * Q + q) * PATCH_CELLS + c] as i64;
                    let cq = C[q].map(i64::from);
                    v[0] = v[0].wrapping_add(x);
                    for a in 0..3 {
                        v[1 + a] = v[1 + a].wrapping_add(cq[a] * x);
                    }
                    for (k, (a, b)) in PAIRS.iter().enumerate() {
                        v[4 + k] = v[4 + k].wrapping_add(cq[*a] * cq[*b] * x);
                    }
                }
                for k in 0..10 {
                    m[(p * Q + k) * PATCH_CELLS + c] = v[k] as u64;
                    mf[(p * Q + k) * PATCH_CELLS + c] =
                        (v[k] as f64 / 4_611_686_018_427_387_904.0).to_bits();
                }
            }
        }
        let opt = Options::new(Method::adaptive(4), 512);
        let opt_plain = Options::new(
            Method {
                transform: Some(Transform {
                    order: Order::Sampled(4),
                    cross: false,
                    neighbours: true,
                }),
                stage: Stage::Lengths,
            },
            512,
        );
        let full = lbm_pack::pack(&fx.f, lbm_pack::Kind::Fixed, Some(&fx.nbr), &opt).expect("pack");
        let mom =
            lbm_pack::pack(&m, lbm_pack::Kind::Fixed, Some(&fx.nbr), &opt_plain).expect("pack");
        let mom_f =
            lbm_pack::pack(&mf, lbm_pack::Kind::Fp64, Some(&fx.nbr), &opt_plain).expect("pack");
        let bits = |n: usize| n as f64 * 8.0 / fluid_cells;
        println!(
            "## {}: bits per fluid cell: 27 distributions raw 1728, packed {:.0}; 10 moments raw 640, packed {:.0} (fixed point), {:.0} (fp64); ratio to the packed distributions {:.2} and {:.2}",
            fx.name,
            bits(full.len()),
            bits(mom.len()),
            bits(mom_f.len()),
            full.len() as f64 / mom.len() as f64,
            full.len() as f64 / mom_f.len() as f64
        );
    }
}

/// Raw distribution buffers for the general-purpose compressors of `tools/packbench`: the
/// whole buffer and the fluid patches only.
fn dump(set: &str, dir: &str) {
    std::fs::create_dir_all(dir).expect("output directory");
    for s in load_set(set) {
        let tag = format!("{}_{}", set.replace(':', "_"), s.kind.name());
        let fluid = s.fluid_patches();
        for (suffix, st) in [("all", &s), ("fluid", &fluid)] {
            let path = format!("{dir}/{tag}_{suffix}.bin");
            let bytes: &[u8] = bytemuck::cast_slice(&st.f);
            std::fs::write(&path, bytes).expect("write");
            println!("{path}: {} bytes", bytes.len());
        }
    }
}

/// Density, velocity and pressure of a checkpoint as `.vtu` files (Float32 and Float64,
/// uncompressed, for `tools/packbench vtu`), and the writer of `lbm-io` timed at every
/// zlib level.
fn vtk(set: &str, dir: &str) {
    use lbm_io::{CellArray, CellMask, FieldView, PatchGeom, PatchSet, PointPrecision, VtuOptions};
    std::fs::create_dir_all(dir).expect("output directory");
    let s = load_set(set).into_iter().next().expect("state");
    let patches = s.patches();
    // Macroscopic buffer M: density deviation and velocity, four runs of 64 per patch.
    let mut m = vec![0.0f64; patches * 4 * PATCH_CELLS];
    let scale = 4_611_686_018_427_387_904.0f64;
    m.par_chunks_mut(4 * PATCH_CELLS)
        .enumerate()
        .for_each(|(p, out)| {
            for c in 0..PATCH_CELLS {
                let df: [f64; Q] = std::array::from_fn(|q| {
                    let b = s.f[(p * Q + q) * PATCH_CELLS + c];
                    match s.kind {
                        Kind::Fp64 => f64::from_bits(b),
                        Kind::Fx62 => b as i64 as f64 / scale,
                    }
                });
                let (drho, u) = lbm_ref::macroscopic(&df, &lbm_ref::CellForce::none());
                out[c] = drho;
                for a in 0..3 {
                    out[(1 + a) * PATCH_CELLS + c] = u[a];
                }
            }
        });
    let geom: Vec<PatchGeom> = s
        .coords
        .iter()
        .map(|c| PatchGeom {
            origin: c.map(|v| f64::from(v) * 4.0),
            dx: 1.0,
            level: 0,
        })
        .collect();
    let set_ = PatchSet::new(&geom).with_mask(CellMask::fluid_only(&s.flags));
    let cs2 = 1.0 / 3.0;
    for single in [true, false] {
        let mut arrays = vec![
            CellArray::new(
                "density",
                FieldView::blocks(&m[..], 4, 0, 1).scaled(1.0, 1.0),
            ),
            CellArray::new(
                "pressure",
                FieldView::blocks(&m[..], 4, 0, 1).scaled(cs2, 0.0),
            ),
            CellArray::new("velocity", FieldView::blocks(&m[..], 4, 1, 3)),
        ];
        if single {
            arrays = arrays.into_iter().map(CellArray::as_f32).collect();
        }
        let prec = if single { "float32" } else { "float64" };
        let mut opts = VtuOptions {
            compression: None,
            point_precision: PointPrecision::F32,
            ..VtuOptions::default()
        };
        let path = std::path::PathBuf::from(format!("{dir}/{set}_{prec}_raw.vtu"));
        let raw = lbm_io::write_vtu(&path, &set_, &arrays, &opts).expect("vtu");
        println!(
            "## {set}, {prec} fields: {} cells, raw file {} bytes ({})",
            raw.cells,
            raw.bytes,
            path.display()
        );
        println!("| zlib level | file bytes | ratio | write MB/s (1 thread) |");
        println!("|---|---|---|---|");
        for level in 1..=9u32 {
            opts.compression = Some(level);
            let (bytes, t) = timed(1.0, || {
                let mut cur = std::io::Cursor::new(Vec::with_capacity(raw.bytes as usize));
                lbm_io::vtk::write_vtu_to(&mut cur, &set_, &arrays, &opts)
                    .expect("vtu")
                    .bytes
            });
            println!(
                "| {level} | {bytes} | {:.2} | {:.0} |",
                raw.bytes as f64 / bytes as f64,
                raw.bytes as f64 / 1e6 / t
            );
        }
    }
}

/// Time of the stages of one block on one thread.
fn profile(set: &str, block: usize) {
    use lbm_pack::predict::{self, Layout, Predictor};
    for s in load_set(set) {
        let kind = pack_kind(s.kind);
        // The block with the most fluid cells.
        let slots = block * lbm_pack::PATCH_VALUES;
        let nb = s.patches() / block;
        let b = (0..nb)
            .max_by_key(|b| {
                s.flags[b * block * PATCH_CELLS..(b + 1) * block * PATCH_CELLS]
                    .iter()
                    .filter(|f| **f == 0)
                    .count()
            })
            .expect("a block");
        let f = &s.f[b * slots..(b + 1) * slots];
        let back = Layout::back_from_rows(&s.nbr[b * block * 27..(b + 1) * block * 27], b * block);
        let mb = (slots * 8) as f64 / 1e6;
        let (layout, t_layout) = timed(0.5, || Layout::from_data(f, back.clone()));
        let pred = Predictor {
            order: [4; 3],
            cross: true,
        };
        let mut res = vec![0u64; slots];
        let (_, t_fwd) = timed(0.5, || predict::forward(kind, pred, &layout, f, &mut res));
        let (bytes, t_enc) = timed(0.5, || {
            lbm_pack::entropy::encode(&res, &layout.mask, Vec::new())
        });
        let mut res2 = vec![0u64; slots];
        let (_, t_dec) = timed(0.5, || {
            lbm_pack::entropy::decode(&bytes, &layout.mask, &mut res2).expect("decode")
        });
        let mut back_f = vec![0u64; slots];
        let (_, t_inv) = timed(0.5, || {
            predict::inverse(kind, pred, &layout, &res2, &mut back_f)
        });
        assert!(back_f == f);
        let (_, t_pack) = timed(0.5, || {
            lbm_pack::pack_block(kind, Method::predictive(4), f, back.clone())
        });
        let (_, t_adapt) = timed(0.5, || {
            lbm_pack::pack_block(kind, Method::adaptive(4), f, back.clone())
        });
        let rate = |t: f64| mb / t;
        println!(
            "## {} [{}], block {b} of {block} patches, one thread, MB/s: layout {:.0}, transform {:.0}, length coder {:.0}; decode {:.0}, inverse {:.0}; pack_block order 4 {:.0}, adaptive {:.0}",
            s.name,
            s.kind.name(),
            rate(t_layout),
            rate(t_fwd),
            rate(t_enc),
            rate(t_dec),
            rate(t_inv),
            rate(t_pack),
            rate(t_adapt)
        );
    }
}

/// CRC-32 of the packed bytes of every candidate: the format must not change when the code
/// is made faster.
fn digest(set: &str, block: usize) {
    for s in load_set(set) {
        let kind = pack_kind(s.kind);
        for (name, method) in candidates() {
            let packed = lbm_pack::pack(&s.f, kind, Some(&s.nbr), &Options::new(method, block))
                .expect("pack");
            println!(
                "{} [{}] {name}: {} bytes, crc {:08x}",
                s.name,
                s.kind.name(),
                packed.len(),
                crc32fast::hash(&packed)
            );
        }
    }
}

fn main() {
    let arg: Vec<String> = std::env::args().collect();
    let what = arg.get(1).map(String::as_str).unwrap_or("");
    let block = arg
        .iter()
        .find_map(|a| a.strip_prefix("block="))
        .map(|v| v.parse().expect("block"))
        .unwrap_or(512);
    match what {
        "table" => table(&arg[2], block),
        "blocks" => blocks(&arg[2]),
        "threads" => threads_scan(&arg[2], block),
        "moments" => moments(&arg[2]),
        "dump" => dump(&arg[2], &arg[3]),
        "vtk" => vtk(&arg[2], &arg[3]),
        "profile" => profile(&arg[2], block),
        "digest" => digest(&arg[2], block),
        _ => eprintln!("usage: study table|blocks|threads|moments|dump|vtk <set> ..."),
    }
}
