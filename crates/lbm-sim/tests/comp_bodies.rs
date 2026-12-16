//! Bodies in a compressible case (`[[geometry]]` with `[compressible]`, `lbm_sim::comp_wall`,
//! `docs/spec/wall_kernel.md` W4b): the box of wall nodes as a part of the level gives the
//! bits of the whole periodic box as one box of wall nodes (and the sums over the box with the
//! table nodes keep the total energy exactly and the mass to rounding), the CPU and the GPU
//! give the same bits, a checkpoint continues with the same bits, and what the wall stages do
//! not take is refused. Each in fp64 and on the integer path (spec 8.10: `fx64` slots with 60
//! bits, `compressible.arithmetic = "int64"`), which also follows fp64 closely, stays in its
//! working range and keeps the mass of a closed box to rounding over many steps (D1).

mod common;

use std::collections::HashMap;
use std::path::Path;

use common::fresh_dir;
use lbm_core::PATCH_CELLS;
use lbm_geom::io::stl::write_stl_binary;
use lbm_geom::{GridFrame, Surface, SurfaceOptions, shapes, vec3};
use lbm_io::config::{CompArithmetic, CompUnits};
use lbm_io::{CheckpointStore, Config};
use lbm_kernels::comp::{CompLayout, CompLevel, ENERGY_NONE};
use lbm_kernels::comp_open::PaddedBox;
use lbm_kernels::wall_comp::{
    CpuCompWall, LBM_WALL_COMP_BUF_A, LBM_WALL_COMP_BUF_E, LBM_WALL_COMP_BUF_F,
    LbmWallCompParams,
};
use lbm_kernels::{Storage, cell, gpu_count};
use lbm_sim::comp::{CompRun, kernel_params, reference_params};
use lbm_sim::comp_wall::{MARGIN, WallSlots, ffi_comp_table};
use lbm_sim::wall::{FINE_CELLS, ffi_table, load_bodies, surface_rule};
use lbm_sim::Owner;
use lbm_wall::{AxisKind, CompWallSim, Face, WallGeometry, WallSim};

const Q: usize = 27;

/// A unit sphere in a binary STL file of `dir`.
fn unit_sphere(dir: &Path) {
    let mesh = shapes::icosphere(vec3(0.0, 0.0, 0.0), 1.0, 4);
    write_stl_binary(&dir.join("sphere.stl"), &mesh).expect("sphere is written");
}

/// A box of `n` cells of 1/32 m, free stream 60 m/s along x, a sphere of radius `r` cells
/// around `center` (cells) with surface model `surface`. `periodic` axes; the faces of the
/// others are far fields.
fn case_text(out: &Path, n: [u32; 3], periodic: [bool; 3], r: f64, center: [f64; 3], surface: &str) -> String {
    let dx = 1.0 / 32.0;
    let mut faces = String::new();
    for (a, name) in ["x", "y", "z"].iter().enumerate() {
        if !periodic[a] {
            for side in ["min", "max"] {
                faces.push_str(&format!("[boundary.{name}{side}]\ntype = \"far_field\"\n"));
            }
        }
    }
    format!(
        r#"
[case]
name = "comp_bodies"
output_dir = "{out}"
[reference]
length = 0.2
velocity = 60.0
sound_speed = 340.0
[fluid]
viscosity = 0.02
[domain]
min = [0.0, 0.0, 0.0]
max = [{mx:e}, {my:e}, {mz:e}]
dx0 = {dx:e}
periodic = [{px}, {py}, {pz}]
[frame]
free_stream = [60.0, 0.0, 0.0]
{faces}
[storage]
format = "fp64"
[run]
max_steps = 1000
[compressible]
theta = 0.55
[[geometry]]
file = "sphere.stl"
scale = {s:e}
rotate = [10.0, 20.0, 30.0]
translate = [{x:e}, {y:e}, {z:e}]
surface = "{surface}"
"#,
        out = out.display().to_string().replace('\\', "/"),
        mx = f64::from(n[0]) * dx,
        my = f64::from(n[1]) * dx,
        mz = f64::from(n[2]) * dx,
        px = periodic[0],
        py = periodic[1],
        pz = periodic[2],
        s = r * dx,
        x = center[0] * dx,
        y = center[1] * dx,
        z = center[2] * dx,
    )
}

/// The case of `text` on the integer path: fx64 slots with 60 fractional bits and
/// `compressible.arithmetic = "int64"`.
fn int64(text: &str) -> String {
    let out = text
        .replace("format = \"fp64\"", "format = \"fx64\"\nfrac_bits = 60")
        .replace("[compressible]\n", "[compressible]\narithmetic = \"int64\"\n");
    assert_ne!(out, text, "the case names its storage and its [compressible] table");
    out
}

/// `fp64` or `int64`: the arithmetic of `config`.
fn arithmetic(config: &Config) -> &'static str {
    match config.compressible.as_ref().expect("compressible").arithmetic {
        CompArithmetic::Fp64 => "fp64",
        CompArithmetic::Int64 => "int64",
    }
}

fn gpu_present() -> bool {
    let present = gpu_count().is_ok_and(|n| n > 0);
    if !present {
        println!("  (no GPU: the GPU comparisons are skipped)");
    }
    present
}

fn built(config: &Config, dir: &Path, owner: Owner, threads: usize) -> CompRun {
    CompRun::new_in(config, owner, Some(threads), dir).expect("run is built")
}

/// The level's raw `F_src`, A, E and parity with the table nodes' populations (raw slots), A
/// and E.
struct Bits {
    level: (Vec<u64>, Vec<f64>, Vec<i64>, bool),
    walls: WallSlots,
}

fn bits(run: &mut CompRun) -> Bits {
    Bits {
        level: run.state().expect("state"),
        walls: run.wall_slots().expect("wall slots").expect("bodies"),
    }
}

fn f64_differ(a: &[f64], b: &[f64]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn differing(a: &Bits, b: &Bits) -> usize {
    let (la, lb) = (&a.level, &b.level);
    la.0.iter().zip(&lb.0).filter(|(x, y)| x != y).count()
        + f64_differ(&la.1, &lb.1)
        + la.2.iter().zip(&lb.2).filter(|(x, y)| x != y).count()
        + usize::from(la.3 != lb.3)
        + a.walls.f.iter().zip(&b.walls.f).filter(|(x, y)| x != y).count()
        + f64_differ(&a.walls.a, &b.walls.a)
        + a.walls.e.iter().zip(&b.walls.e).filter(|(x, y)| x != y).count()
}

// ------------------------------------------------------------- the whole box as one box

/// The case's level with the whole periodic box as one box of wall nodes (no part box,
/// with the lower corner of the part box), in the arithmetic and on the slots of the case,
/// stepped by `CpuCompWall::step`: the passes and the wall stages in the order of
/// `CompRun::step`, without open faces.
struct Whole {
    level: CompLevel,
    wall: CpuCompWall,
    prm: LbmWallCompParams,
    node_slot: Vec<i64>,
    /// Cells without a node.
    solid: usize,
}

fn whole_box(config: &Config, dir: &Path) -> Whole {
    let comp = config.compressible.as_ref().expect("compressible");
    let units = CompUnits::new(config, comp);
    let reference = reference_params(config, comp, &units);
    let int = arithmetic(config) == "int64";
    let storage = if int { Storage::Fx64 { frac: 60 } } else { Storage::Fp64 };
    let kp = kernel_params(&reference, storage).expect("kernel parameters");
    let kp = if int { kp.with_int_arithmetic() } else { kp };
    let n = config.level0_cells().map(|v| v as usize);
    let bx = PaddedBox::new(n, [true; 3], true).expect("box");
    let mut level = bx.level(storage, CompLayout::Aa).expect("level");
    let free = units.velocity_to_lattice(config.frame.free_stream);
    let df = lbm_comp::equilibrium(&lbm_ref::Lattice::<f64>::new(), 1.0, &free, units.theta);
    let a = lbm_comp::thermo::entropy_of(1.0, units.theta, units.gamma);
    for p in 0..bx.n_patches() {
        for c in 0..PATCH_CELLS {
            level.set_df(p, c, &df);
            level.a_mut()[p * PATCH_CELLS + c] = a;
            level.e_mut()[p * PATCH_CELLS + c] = ENERGY_NONE;
        }
    }
    let mesh = load_bodies(config, dir).expect("bodies");
    let rule = surface_rule(config, config.geometry[0].surface).expect("rule");
    let surface = Surface::new(&mesh, SurfaceOptions::default());
    // the box starts at the lower corner of the part box (its cut is computed relative to
    // that corner) and wraps around the periodic level
    let (min, dx) = (config.domain.min, config.domain.dx0);
    let bb = mesh.bounding_box();
    let bmin = [bb.min.x, bb.min.y, bb.min.z];
    let lo: [i64; 3] = std::array::from_fn(|a| ((bmin[a] - min[a]) / dx).floor() as i64 - MARGIN);
    let corner: [f64; 3] = std::array::from_fn(|a| min[a] + lo[a] as f64 * dx);
    let frame = GridFrame::new(vec3(corner[0], corner[1], corner[2]), dx);
    let geo = WallGeometry::from_surface(&surface, &frame, FINE_CELLS, n, [AxisKind::Periodic; 3], |_| [0.0; 3]);
    let sim = WallSim::new(geo, reference.base, [[Face::Periodic; 2]; 3], rule);
    let stepper = CompWallSim::new(sim, reference.clone());
    let geo = stepper.wall_sim().geometry();
    let solid = (0..n[0] * n[1] * n[2])
        .filter(|&i| geo.nodes_of([(i % n[0]) as i64, ((i / n[0]) % n[1]) as i64, (i / (n[0] * n[1])) as i64]).is_empty())
        .count();
    let (mut table, mut ct) = stepper
        .kernel_table(|c| {
            let g: [i64; 3] = std::array::from_fn(|a| (c[a] + lo[a]).rem_euclid(n[a] as i64));
            let (p, cell) = bx.locate(g).expect("cell of the box");
            (p * PATCH_CELLS + cell) as i64
        })
        .expect("kernel table");
    table.n_patches = bx.n_patches();
    ct.mask.resize(bx.n_patches(), 0);
    level.set_wall_mask(Some(ct.mask.clone())).expect("mask");
    let prm = LbmWallCompParams {
        comp: kp,
        kappa: table.law.kappa,
        b: table.law.b,
    };
    // SAFETY: the arrays of both tables are alive during the call, which copies them.
    let mut wall = unsafe { CpuCompWall::new(&ffi_table(&table), &ffi_comp_table(&table, &ct), true) }
        .expect("wall stages");
    let nn = table.len();
    let mut node = [0u64; Q];
    cell::encode(storage, &df, &mut node).expect("slots of the free stream");
    let f: Vec<u64> = (0..nn).flat_map(|_| node).collect();
    wall.set_slots(&mut level, &prm, LBM_WALL_COMP_BUF_F, &f).unwrap();
    wall.set(&mut level, &prm, LBM_WALL_COMP_BUF_A, &vec![a; nn]).unwrap();
    wall.set_i64(&mut level, &prm, LBM_WALL_COMP_BUF_E, &vec![ENERGY_NONE; nn]).unwrap();
    Whole {
        level,
        wall,
        prm,
        node_slot: table.node_slot.clone(),
        solid,
    }
}

#[test]
fn the_part_box_gives_the_bits_of_the_whole_box() {
    let dir = fresh_dir("comp_bodies_part");
    unit_sphere(&dir);
    let steps = 30;
    let mut report = Vec::new();
    for (surface, int) in [("no_slip", false), ("wall_model", false), ("no_slip", true), ("wall_model", true)] {
        let text = case_text(&dir.join("out"), [32; 3], [true; 3], 3.3, [16.137, 15.927, 16.273], surface);
        let text = if int { int64(&text) } else { text };
        let config = Config::from_toml_str(&text).expect("valid case");
        let surface = format!("{surface} {}", arithmetic(&config));
        let mut run = built(&config, &dir, Owner::Cpu, 4);
        let mut whole = whole_box(&config, &dir);
        let mut first = None;
        for s in 1..=steps {
            run.step().unwrap();
            whole.wall.step(&mut whole.level, &whole.prm, 4).unwrap();
            if s == 1 {
                // a closed box: after the first step every cell and node has its energy
                first = Some(run.sample().unwrap());
            }
        }
        let first = first.unwrap();
        let got = bits(&mut run);
        let lv = &whole.level;
        let level_diff = got.level.0.iter().zip(lv.f_src_bits()).filter(|(x, y)| x != y).count()
            + f64_differ(&got.level.1, lv.a())
            + got.level.2.iter().zip(lv.e()).filter(|(x, y)| x != y).count()
            + usize::from(got.level.3 != lv.odd());
        // the table nodes by their slots (the part box numbers them differently)
        let slots = run.wall_node_slots().expect("bodies").to_vec();
        // the cells without fluid: the cells of the whole box without a node, none of them a
        // table node
        let solid = run.solid_mask().expect("bodies");
        let solid_cells: u32 = solid.iter().map(|w| w.count_ones()).sum();
        assert_eq!(solid_cells as usize, whole.solid, "{surface}: cells without fluid");
        assert!(
            slots.iter().all(|&s| solid[s as usize / PATCH_CELLS] >> (s as usize % PATCH_CELLS) & 1 == 0),
            "{surface}: a table node is marked solid"
        );
        let wf = whole.wall.get_slots(&mut whole.level, &whole.prm, LBM_WALL_COMP_BUF_F).unwrap();
        let wa = whole.wall.get(&mut whole.level, &whole.prm, LBM_WALL_COMP_BUF_A).unwrap();
        let we = whole.wall.get_i64(&mut whole.level, &whole.prm, LBM_WALL_COMP_BUF_E).unwrap();
        let index: HashMap<i64, usize> = whole.node_slot.iter().enumerate().map(|(i, &s)| (s, i)).collect();
        assert_eq!(slots.len(), whole.node_slot.len(), "{surface}: table nodes");
        let mut node_diff = 0;
        for (i, &s) in slots.iter().enumerate() {
            assert!(s >= 0, "{surface}: a sphere has no secondary nodes");
            let j = index[&s];
            node_diff += got.walls.f[i * Q..(i + 1) * Q].iter().zip(&wf[j * Q..(j + 1) * Q]).filter(|(x, y)| x != y).count();
            node_diff += usize::from(got.walls.a[i].to_bits() != wa[j].to_bits());
            node_diff += usize::from(got.walls.e[i] != we[j]);
        }
        let sample = run.sample().unwrap();
        // the sums with the table nodes: the total energy is kept exactly, the mass to rounding
        let kept = sample.energy.to_bits() == first.energy.to_bits()
            && sample.cells_without_energy == 0
            && (sample.mass - first.mass).abs() < 1e-11;
        // the integer path stays in its working range, as the whole box does
        let range = run.range_record().unwrap();
        let whole_range = whole.level.range_record();
        let line = format!(
            "{surface}: {} -> level differences {level_diff}, table node differences {node_diff}, range records {range:#x} / {whole_range:#x}; energy {:.9} -> {:.9}, mass {:+.3e} -> {:+.3e}; finite {}, theta {:.4}..{:.4}, Mach max {:.3}",
            run.bodies_summary().unwrap(),
            first.energy,
            sample.energy,
            first.mass,
            sample.mass,
            sample.finite,
            sample.theta_min,
            sample.theta_max,
            sample.mach_max
        );
        println!("{line}");
        report.push((line, level_diff + node_diff, sample.finite && kept && range == 0 && whole_range == 0));
    }
    for (line, diff, ok) in report {
        assert!(ok, "{line}");
        assert_eq!(diff, 0, "{line}");
    }
}

#[test]
fn compressible_bodies_run_identically_on_cpu_and_gpu_and_after_a_checkpoint() {
    let dir = fresh_dir("comp_bodies_devices");
    unit_sphere(&dir);
    let steps = 30;
    for (surface, int) in [("no_slip", false), ("wall_model", false), ("no_slip", true), ("wall_model", true)] {
        // far fields on x, y and z periodic: the box of wall nodes takes the periodic axes
        let text = case_text(&dir.join("out"), [48, 16, 16], [false, true, true], 3.3, [20.137, 7.927, 8.273], surface);
        let text = if int { int64(&text) } else { text };
        let config = Config::from_toml_str(&text).expect("valid case");
        let surface = format!("{surface} {}", arithmetic(&config));
        let chk = surface.replace(' ', "_");
        let mut cpu = built(&config, &dir, Owner::Cpu, 4);
        let s0 = cpu.sample().unwrap();
        for _ in 0..steps {
            cpu.step().unwrap();
        }
        let want = bits(&mut cpu);
        let s1 = cpu.sample().unwrap();
        println!(
            "{surface}: {}; mass {:+.3e} -> {:+.3e}, energy {:.6} -> {:.6}, cells without energy {} -> {}, Mach max {:.3}",
            cpu.bodies_summary().unwrap(),
            s0.mass,
            s1.mass,
            s0.energy,
            s1.energy,
            s0.cells_without_energy,
            s1.cells_without_energy,
            s1.mach_max
        );
        assert!(s1.finite, "{surface}: the flow stays finite");
        assert_eq!(s1.cells_without_energy, 0, "{surface}: every cell and node has its energy");
        assert_eq!(cpu.range_record().unwrap(), 0, "{surface}: the working range of the integer path");

        let mut one = built(&config, &dir, Owner::Cpu, 1);
        for _ in 0..steps {
            one.step().unwrap();
        }
        assert_eq!(differing(&bits(&mut one), &want), 0, "{surface}: 1 thread");

        // checkpoint half way, continued by a new run
        let store = CheckpointStore::new(dir.join(format!("chk_{chk}")));
        let mut first = built(&config, &dir, Owner::Cpu, 3);
        for _ in 0..steps / 2 {
            first.step().unwrap();
        }
        // a sample between steps changes nothing
        first.sample().unwrap();
        let info = first.write_checkpoint(&store, &config, false).expect("checkpoint");
        let mut resumed = built(&config, &dir, Owner::Cpu, 2);
        resumed.restore(&info.path).expect("restore");
        for _ in steps / 2..steps {
            resumed.step().unwrap();
        }
        assert_eq!(differing(&bits(&mut resumed), &want), 0, "{surface}: resumed");
        println!("{surface}: 1 and 4 threads and a checkpoint give the same bits");

        if gpu_present() {
            let mut gpu = built(&config, &dir, Owner::Gpu, 1);
            assert!(gpu.on_gpu());
            for _ in 0..steps {
                gpu.step().unwrap();
            }
            assert_eq!(differing(&bits(&mut gpu), &want), 0, "{surface}: GPU");
            assert_eq!(gpu.range_record().unwrap(), 0, "{surface}: GPU range record");
            let mut moved = built(&config, &dir, Owner::Gpu, 1);
            moved.restore(&info.path).expect("restore on the GPU");
            for _ in steps / 2..steps {
                moved.step().unwrap();
            }
            assert_eq!(differing(&bits(&mut moved), &want), 0, "{surface}: CPU checkpoint on the GPU");
            println!("{surface}: the GPU and the CPU checkpoint continued on the GPU give the same bits");
        }
    }
}

#[test]
fn what_the_compressible_wall_stages_do_not_take_is_refused() {
    let dir = fresh_dir("comp_bodies_refused");
    unit_sphere(&dir);
    let out = dir.join("out");
    let refused = |text: String, what: &str| {
        let message = match Config::from_toml_str(&text) {
            Err(e) => e.to_string(),
            Ok(config) => match CompRun::new_in(&config, Owner::Cpu, Some(1), &dir) {
                Err(e) => e.to_string(),
                Ok(_) => panic!("{what}: accepted"),
            },
        };
        println!("{what}: {message}");
        message
    };
    let base = || case_text(&out, [48, 16, 16], [false, true, true], 3.3, [20.137, 7.927, 8.273], "no_slip");
    // too close to the far field at x = 0
    let near = case_text(&out, [48, 16, 16], [false, true, true], 3.3, [6.1, 7.927, 8.273], "no_slip");
    assert!(refused(near, "near a face").contains("too close"));
    let slip = base().replace("surface = \"no_slip\"", "surface = \"free_slip\"");
    assert!(refused(slip, "free slip").contains("free_slip"));
    let entropy = base().replace("[compressible]\n", "[compressible]\nenergy = \"entropy\"\n");
    assert!(refused(entropy, "entropy energy").contains("total"));
}

/// Largest difference of the decoded populations, `F_src` of the level and the table nodes.
fn largest_difference(a: &mut CompRun, sa: Storage, b: &mut CompRun, sb: Storage) -> (f64, f64) {
    let decoded = |bits: &[u64], storage: Storage| {
        let mut v = vec![0.0; bits.len()];
        cell::decode(storage, bits, &mut v).expect("decoded");
        v
    };
    let (ba, bb) = (bits(a), bits(b));
    let largest = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0f64, f64::max);
    (
        largest(&decoded(&ba.level.0, sa), &decoded(&bb.level.0, sb)),
        largest(&decoded(&ba.walls.f, sa), &decoded(&bb.walls.f, sb)),
    )
}

#[test]
fn the_integer_path_of_the_bodies_follows_fp64_and_keeps_the_mass_of_a_closed_box() {
    let dir = fresh_dir("comp_bodies_int");
    unit_sphere(&dir);
    let (steps, long) = (30, 400);
    let mut lines = Vec::new();
    let mut ok = true;
    for surface in ["no_slip", "wall_model"] {
        let text = case_text(&dir.join("out"), [32; 3], [true; 3], 3.3, [16.137, 15.927, 16.273], surface);
        let fp = Config::from_toml_str(&text).expect("valid case");
        let it = Config::from_toml_str(&int64(&text)).expect("valid case");
        assert_eq!((arithmetic(&fp), arithmetic(&it)), ("fp64", "int64"));
        let mut a = built(&fp, &dir, Owner::Cpu, 8);
        let mut b = built(&it, &dir, Owner::Cpu, 8);
        for _ in 0..steps {
            a.step().unwrap();
            b.step().unwrap();
        }
        let (df_level, df_nodes) = largest_difference(&mut a, Storage::Fp64, &mut b, Storage::Fx64 { frac: 60 });
        let (sa, sb) = (a.sample().unwrap(), b.sample().unwrap());
        let follows = df_level < 1e-10 && df_nodes < 1e-10 && (sa.energy - sb.energy).abs() < 1e-9;
        lines.push(format!(
            "{surface}: after {steps} steps the integer path differs from fp64 by {df_level:.2e} (cells) and {df_nodes:.2e} (table nodes); energy {:.12} / {:.12}, mass {:+.3e} / {:+.3e}",
            sa.energy, sb.energy, sa.mass, sb.mass
        ));
        // the closed box on the integer path over many steps: E exactly, the mass to rounding
        let first = b.sample().unwrap();
        let mut worst: f64 = 0.0;
        for _ in steps..long {
            b.step().unwrap();
            let s = b.sample().unwrap();
            worst = worst.max((s.mass - first.mass).abs());
            if s.energy.to_bits() != first.energy.to_bits() {
                ok = false;
                lines.push(format!("{surface}: step {}: the total energy changed: {:.15} -> {:.15}", s.step, first.energy, s.energy));
                break;
            }
        }
        let last = b.sample().unwrap();
        let range = b.range_record().unwrap();
        lines.push(format!(
            "{surface}: integer path, steps {steps}..{long}: mass {:+.6e} -> {:+.6e}, largest drift {worst:.3e} ({:.3e} per step); energy kept exactly {}; range record {range:#x}; theta {:.4}..{:.4}, Mach max {:.3}",
            first.mass,
            last.mass,
            worst / (long - steps) as f64,
            last.energy.to_bits() == first.energy.to_bits(),
            last.theta_min,
            last.theta_max,
            last.mach_max
        ));
        ok &= follows && worst < 1e-11 && range == 0 && last.finite;
    }
    let text = lines.join("\n");
    println!("{text}");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs/wall");
    // the directory is not in the repository: this test may be the first to write there
    std::fs::create_dir_all(&dir).expect("runs/wall");
    let out = dir.join("w4i_comp_bodies_int.txt");
    std::fs::write(&out, format!("{text}\n")).expect("report is written");
    assert!(ok, "{text}");
}
