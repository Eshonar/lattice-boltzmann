//! Wall kernels W2 (`docs/spec/wall_kernel.md` 10): a periodic level of patches whose regular
//! cells run the regular kernel (phase (a), phase (b) skipping the wall-node cells) and whose
//! wall nodes run the wall stages on the level's buffers, against the reference
//! `lbm_wall::WallSim` stepping every node.
//!
//! Whole steps: the CPU and the GPU give the same bits; after many steps the populations of
//! every node agree with the reference to rounding (the regular kernel's collision matches
//! `lbm-ref` within tolerance, not bit for bit), and mass is kept to rounding. The same in
//! fx64 "store only" storage (W3a), where every stored value, secondary nodes included, lies
//! on the grid of 2^-frac and the agreement is to that grid, and on the integer path (W3a,
//! spec section 9), where the range record stays empty and the three range checks give the
//! same bits. On one F buffer (AA, W3b, spec section 7) every step gives the bits of two
//! buffers, regular cells and wall nodes, and the GPU the CPU's.

use lbm_core::PATCH_CELLS;
use lbm_core::patch::f_index;
use lbm_geom::airfoil::{extrude, signed_area};
use lbm_geom::{GridFrame, Surface, SurfaceOptions, TriMesh, shapes, vec3};
use lbm_kernels::wall::{wall_mask, wall_params};
use lbm_kernels::wall_ffi::*;
use lbm_kernels::{
    AaLevel, Arithmetic, AxisBc, CpuStepper, CpuWall, GpuAaLevel, GpuLevel, GpuWall, HostLevel,
    Params, RangeCheck, Storage, UniformBox,
};
use lbm_ref::Params as RefParams;
use lbm_wall::{
    AxisKind, Face, KernelTable, Spalding, WallGeometry, WallModelVariant, WallRule, WallSim,
};
use std::io::Write;

const Q: usize = 27;
const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

// ---------------------------------------------------------------- geometries (W1's, 4 deep)

fn prism(poly: &[(f64, f64)], z0: f64, z1: f64) -> TriMesh {
    let mut p = poly.to_vec();
    if signed_area(&p) < 0.0 {
        p.reverse();
    }
    extrude(&p, 1.0, z0, z1).expect("valid prism")
}

fn geometry(mesh: &TriMesh, n: [usize; 3], s: u32, u_wall: [f64; 3]) -> WallGeometry {
    let surface = Surface::new(mesh, SurfaceOptions::default());
    let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
    WallGeometry::from_surface(&surface, &frame, s, n, P3, |_| u_wall)
}

/// Periodic stack of plane channels inclined by `tan alpha = p / q`: box `[q k, p k, 4]`,
/// fluid width 3/4 of the period, lower wall at offset 0.3.
fn channel(p: u32, q: u32, k: usize, u_wall: [f64; 3]) -> (WallGeometry, [f64; 3]) {
    let r = f64::from(p * p + q * q).sqrt();
    let alpha = f64::from(p).atan2(f64::from(q));
    let n = [q as usize * k, p as usize * k, 4];
    let period = f64::from(p * q) * k as f64 / r;
    let (a, h) = (0.3, 0.75 * period);
    let nrm = [-alpha.sin(), alpha.cos()];
    let t = [alpha.cos(), alpha.sin()];
    let (lx, ly) = (n[0] as f64, n[1] as f64);
    let big = 3.0 * (lx + ly) + 20.0;
    let c = [0.5 * lx, 0.5 * ly];
    let nc = nrm[0] * c[0] + nrm[1] * c[1];
    let reach = 0.5 * (lx + ly) + 2.0 * period + 4.0;
    let m0 = ((nc - reach - a) / period).floor() as i64;
    let m1 = ((nc + reach - a) / period).ceil() as i64;
    let mut mesh = TriMesh::new(Vec::new(), Vec::new());
    for m in m0..=m1 {
        let lo = a + h + m as f64 * period;
        let hi = a + (m + 1) as f64 * period;
        let pt = |v: f64, sgn: f64| {
            let base = [c[0] + (v - nc) * nrm[0], c[1] + (v - nc) * nrm[1]];
            (base[0] + sgn * big * t[0], base[1] + sgn * big * t[1])
        };
        mesh.append(&prism(&[pt(lo, -1.0), pt(lo, 1.0), pt(hi, 1.0), pt(hi, -1.0)], -2.0, 6.0));
    }
    (geometry(&mesh, n, 1, u_wall), [t[0], t[1], 0.0])
}

/// Sphere of radius `r` off the middle of a periodic cube of edge `n`, `s` sub-cells.
fn sphere(n: usize, r: f64, s: u32) -> WallGeometry {
    let c = 0.5 * n as f64 + 0.137;
    let mesh = shapes::icosphere(vec3(c, c - 0.21, c + 0.09), r, 4);
    geometry(&mesh, [n, n, n], s, [0.0; 3])
}

/// Thin wedge whose two faces fall into the same cell near the tip: split cells for `s = 4`.
fn wedge(s: u32) -> WallGeometry {
    let n = [48usize, 24, 4];
    let (tip, len, yc) = (32.0, 22.0, 12.3);
    let h = len * 6f64.to_radians().tan();
    let poly = [(tip - len, yc - h), (tip, yc), (tip - len, yc + h)];
    geometry(&prism(&poly, -2.0, 6.0), n, s, [0.0; 3])
}

fn wall_model() -> WallRule {
    WallRule::WallModel { law: Spalding::default(), y_min: 0.75 }
}

/// A sim with a non-uniform start and some steps behind it; a wall model reflects at the
/// nodes (appendix A).
fn started(geo: WallGeometry, rule: WallRule, accel: [f64; 3], warm: usize) -> WallSim {
    // a wall model: the node reflection of `docs/spec/wall.md` appendix A
    let node = matches!(rule, WallRule::WallModel { .. }).then_some(WallModelVariant::SPEC);
    started_with(geo, rule, accel, warm, node)
}

/// The same with the wall elements of `docs/spec/wall.md` 5.2.
fn started_surfel(geo: WallGeometry, accel: [f64; 3], warm: usize) -> WallSim {
    started_with(geo, wall_model(), accel, warm, Some(WallModelVariant::SURFEL))
}

fn started_with(
    geo: WallGeometry,
    rule: WallRule,
    accel: [f64; 3],
    warm: usize,
    variant: Option<WallModelVariant>,
) -> WallSim {
    let n = geo.n.map(|v| v as f64);
    let tau = std::f64::consts::TAU;
    let mut sim = WallSim::new(geo, RefParams::new(0.01, 0.6), FP, rule);
    if let Some(v) = variant {
        sim.set_wall_model_variant(v);
    }
    sim.set_force(lbm_core::force::Force::uniform(accel));
    sim.set_equilibrium(|x| {
        let (sx, sy, sz) =
            ((tau * x[0] / n[0]).sin(), (tau * x[1] / n[1]).sin(), (tau * x[2] / n[2]).cos());
        (1e-3 * sx * sy, [0.04 + 0.01 * sy, 0.015 * sx + 0.005 * sz, 0.008 * sx * sy])
    });
    sim.run(warm);
    sim
}

struct Case {
    name: &'static str,
    sim: WallSim,
    /// Velocity of the solid cells (one body per case).
    u_wall: [f64; 3],
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    for (p, q, k, wm, bb) in [
        (1, 2, 12, "channel tan 1/2, node reflection", Some("channel tan 1/2, bounce-back")),
        (1, 3, 8, "channel tan 1/3, node reflection", None),
        (1, 1, 24, "channel 45 deg, node reflection", Some("channel 45 deg, bounce-back")),
    ] {
        let (geo, t) = channel(p, q, k, [0.0; 3]);
        let g = t.map(|x| 2e-5 * x);
        if let Some(bb) = bb {
            v.push(Case { name: bb, sim: started(geo.clone(), WallRule::BounceBack, g, 20), u_wall: [0.0; 3] });
        }
        if (p, q) == (1, 2) {
            v.push(Case { name: "channel tan 1/2, surfels", sim: started_surfel(geo.clone(), g, 20), u_wall: [0.0; 3] });
        }
        v.push(Case { name: wm, sim: started(geo, wall_model(), g, 20), u_wall: [0.0; 3] });
    }
    let tw = [2.0 / 5f64.sqrt(), 1.0 / 5f64.sqrt()];
    let uw = [0.01 * tw[0], 0.01 * tw[1], 0.002];
    let (geo, t) = channel(1, 2, 8, uw);
    v.push(Case {
        name: "channel tan 1/2, moving walls, node reflection",
        sim: started(geo.clone(), wall_model(), t.map(|x| 2e-5 * x), 20),
        u_wall: uw,
    });
    v.push(Case {
        name: "channel tan 1/2, moving walls, surfels",
        sim: started_surfel(geo, t.map(|x| 2e-5 * x), 20),
        u_wall: uw,
    });
    for (s, wm, bb) in [
        (1, "sphere s = 1, node reflection", Some("sphere s = 1, bounce-back")),
        (2, "sphere s = 2, node reflection", None),
    ] {
        let geo = sphere(16, 4.3, s);
        if let Some(bb) = bb {
            v.push(Case { name: bb, sim: started(geo.clone(), WallRule::BounceBack, [1e-5, 0.0, 0.0], 15), u_wall: [0.0; 3] });
        }
        if s == 2 {
            v.push(Case { name: "sphere s = 2, surfels", sim: started_surfel(geo.clone(), [1e-5, 0.0, 0.0], 15), u_wall: [0.0; 3] });
        }
        v.push(Case { name: wm, sim: started(geo, wall_model(), [1e-5, 0.0, 0.0], 15), u_wall: [0.0; 3] });
    }
    let geo = wedge(4);
    assert!(geo.split_cells > 0, "the wedge must have split cells");
    v.push(Case {
        name: "wedge s = 4 (split cells), node reflection",
        sim: started(geo.clone(), wall_model(), [2e-5, 0.0, 0.0], 20),
        u_wall: [0.0; 3],
    });
    v.push(Case {
        name: "wedge s = 4 (split cells), surfels",
        sim: started_surfel(geo.clone(), [2e-5, 0.0, 0.0], 20),
        u_wall: [0.0; 3],
    });
    v.push(Case {
        name: "wedge s = 4 (split cells), bounce-back",
        sim: started(geo, WallRule::BounceBack, [2e-5, 0.0, 0.0], 20),
        u_wall: [0.0; 3],
    });
    v
}

// ---------------------------------------------------------------- the level and its walls

fn ffi_table(t: &KernelTable) -> LbmWallTable {
    LbmWallTable {
        n_nodes: t.len() as i64,
        n_patches: t.n_patches as i64,
        n_secondary: t.n_secondary as i64,
        n_links: t.in_node.len() as i64,
        n_collected: t.col_dir.len() as i64,
        n_edges: t.adj_node.len() as i64,
        n_rows: t.uw.len() as i64,
        node_slot: t.node_slot.as_ptr(),
        kind: t.kind.as_ptr(),
        in_case: t.in_case.as_ptr(),
        in_start: t.in_start.as_ptr(),
        in_node: t.in_node.as_ptr(),
        in_w: t.in_w.as_ptr(),
        refl_w: t.refl_w.as_ptr(),
        col_start: t.col_start.as_ptr(),
        col_dir: t.col_dir.as_ptr(),
        col_vol: t.col_vol.as_ptr(),
        col_uw: t.col_uw.as_ptr(),
        uw_node: t.uw_node.as_ptr(),
        uw: t.uw.as_ptr().cast(),
        geom: t.geom.as_ptr().cast(),
        frame: t.frame.as_ptr().cast(),
        cap_inv: t.cap_inv.as_ptr().cast(),
        wall_y: t.wall_y.as_ptr(),
        area: t.area.as_ptr(),
        sample_ref: t.sample_ref.as_ptr(),
        sample_y: t.sample_y.as_ptr(),
        grad_ref: t.grad_ref.as_ptr().cast(),
        grad_wall: t.grad_wall.as_ptr().cast(),
        mass_g: t.mass_g.as_ptr().cast(),
        mass_vbar: t.mass_vbar.as_ptr(),
        adj_start: t.adj_start.as_ptr(),
        adj_node: t.adj_node.as_ptr(),
        adj_h: t.adj_h.as_ptr().cast(),
        out_slot: t.out_slot.as_ptr(),
        n_surfels: t.sf_owner.len() as i64,
        n_surfel_entries: t.sf_node.len() as i64,
        n_node_entries: t.nd_surfel.len() as i64,
        sf_owner: t.sf_owner.as_ptr(),
        sf_normal: t.sf_normal.as_ptr().cast(),
        sf_area: t.sf_area.as_ptr(),
        sf_start: t.sf_start.as_ptr(),
        sf_node: t.sf_node.as_ptr(),
        sf_dir: t.sf_dir.as_ptr(),
        sf_vol: t.sf_vol.as_ptr(),
        nd_start: t.nd_start.as_ptr(),
        nd_surfel: t.nd_surfel.as_ptr(),
        nd_dir: t.nd_dir.as_ptr(),
        nd_vol: t.nd_vol.as_ptr(),
        node_surfel: t.node_surfel.as_ptr(),
        node_cell: t.node_cell.as_ptr(),
    }
}

/// The regular kernel's parameters for the reference's.
fn kernel_params(sim: &WallSim, t: &KernelTable) -> Params {
    let p = sim.params();
    Params {
        nu: p.nu,
        r_zeta: p.bulk_ratio,
        omega2: p.omega2,
        sigma: p.sigma,
        c_wale: p.c_wale,
        // the reference's force step of its next step (force.md 2.1, 4); steady after the
        // warm steps
        force: sim.force_step().expect("force step"),
        use_grad: Some(t.use_gradient),
        ..Params::new(p.nu, p.bulk_ratio)
    }
}

/// The level of the case's box (periodic, 4^3 patches) in `storage`, its flags (cells
/// without a node are solid with the case's wall velocity), the table on it and the
/// wall-node bits.
fn level_of(case: &Case, storage: Storage) -> (UniformBox, HostLevel, KernelTable) {
    let geo = case.sim.geometry();
    let n = geo.n;
    assert!(n.iter().all(|&v| v % 4 == 0), "{}: box {n:?} not in whole patches", case.name);
    let grid = UniformBox::new(n.map(|v| v / 4), [AxisBc::Periodic; 3], true).unwrap();
    let mut level = grid.build(storage, vec![case.u_wall]).unwrap();
    {
        let flags = level.flags_mut();
        for p in 0..grid.n_patches() {
            for c in 0..PATCH_CELLS {
                let x = grid.position(p, c).map(|v| v as i64);
                if geo.nodes_of(x).is_empty() {
                    flags[p * PATCH_CELLS + c] = 1;
                }
            }
        }
    }
    level.validate().unwrap();
    let slot = |c: [i64; 3]| {
        let (p, cell) = grid.locate(c.map(|v| v as usize));
        (p * PATCH_CELLS + cell) as i64
    };
    let mut table = case.sim.kernel_table(slot, false).expect("table");
    table.n_patches = grid.n_patches();
    level.set_wall_mask(Some(wall_mask(&table.node_slot, grid.n_patches()).unwrap())).unwrap();
    (grid, level, table)
}

/// The reference's populations in table order.
fn flat(f: &[[f64; Q]], t: &KernelTable) -> Vec<f64> {
    t.node.iter().flat_map(|&b| f[b as usize]).collect()
}

/// Every node's populations, from the level (first nodes) and the table-order values of the
/// wall level (secondary nodes), in the reference's node order.
fn populations(level: &HostLevel, table: &KernelTable, wall_f: &[f64]) -> Vec<[f64; Q]> {
    table
        .storage
        .iter()
        .enumerate()
        .map(|(b, &s)| {
            if s >= 0 {
                let (p, c) = ((s as usize) / PATCH_CELLS, (s as usize) % PATCH_CELLS);
                level.cell_df(p, c)
            } else {
                let i = table.table_of[b] as usize;
                std::array::from_fn(|q| wall_f[i * Q + q])
            }
        })
        .collect()
}

fn diff_bits(a: &[[f64; Q]], b: &[[f64; Q]]) -> usize {
    a.iter().flatten().zip(b.iter().flatten()).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn tee(f: &mut std::fs::File, line: &str) {
    println!("{line}");
    let _ = writeln!(f, "{line}");
}

#[test]
fn level_with_wall_nodes_follows_the_reference_and_gpu_equals_cpu() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    run_cases(
        cases(),
        Storage::Fp64,
        Arithmetic::Fp64,
        "w2_level.txt",
        "W2: periodic level, regular kernel on regular cells and wall stages on wall nodes, \
         200 steps from the same state as lbm-wall",
        1e-9,
    );
}

/// W3a: the same in fx64 "store only" storage with 48 fractional bits, for one case of each
/// kind (inclined channel, sphere, split cells; wall model and bounce-back).
#[test]
fn fx64_level_with_wall_nodes_follows_the_reference_and_gpu_equals_cpu() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    run_cases(
        picked_cases(),
        Storage::Fx64 { frac: 48 },
        Arithmetic::Fp64,
        "w3a_level_fx64.txt",
        "W3a: as W2 in fx64 storage (store only, frac = 48), 200 steps",
        1e-9,
    );
}

/// W3a: the integer path (S = W = 60, range check on) for the same cases: the CPU and the GPU
/// give the same bits, the populations agree with the reference (fp64) to rounding, mass is
/// kept to rounding and no range bit is set.
#[test]
fn int64_level_with_wall_nodes_follows_the_reference_and_gpu_equals_cpu() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    run_cases(
        picked_cases(),
        Storage::Fx64 { frac: 60 },
        Arithmetic::INT64,
        "w3a_level_int64.txt",
        "W3a: as W2 on the integer path (S = W = 60, range check on), 200 steps",
        1e-9,
    );
}

/// The range checks of the integer path change no bit while nothing leaves the range: Off,
/// On and Full (which also tests every sum and product) step the wedge with split cells and
/// the moving-wall channel identically, on both devices (node reflection and wall elements).
#[test]
fn int64_range_checks_give_the_same_bits() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let keep = [
        "wedge s = 4 (split cells), node reflection",
        "channel tan 1/2, moving walls, node reflection",
        "wedge s = 4 (split cells), surfels",
        "channel tan 1/2, moving walls, surfels",
    ];
    for case in cases().into_iter().filter(|c| keep.contains(&c.name)) {
        let mut runs = Vec::new();
        for check in [RangeCheck::Off, RangeCheck::On, RangeCheck::Full] {
            let arithmetic = Arithmetic::Int64 { unit_bits: 60, check };
            let (_grid, mut level, table) = level_of(&case, Storage::Fx64 { frac: 60 });
            let params = Params { arithmetic, ..kernel_params(&case.sim, &table) };
            let prm = wall_params(&params, table.law.kappa, table.law.b);
            let f0 = case.sim.populations().to_vec();
            for (b, &s) in table.storage.iter().enumerate() {
                if s >= 0 {
                    level.set_cell_df((s as usize) / PATCH_CELLS, (s as usize) % PATCH_CELLS, &f0[b]);
                }
            }
            let ffi = ffi_table(&table);
            // SAFETY: the arrays of `ffi` are the table's, which outlives the walls.
            let mut cpu = unsafe { CpuWall::new(&ffi) }.unwrap();
            let mut gpu = unsafe { GpuWall::new(0, &ffi) }.unwrap();
            let mut glevel = GpuLevel::from_host(0, &mut level).unwrap();
            cpu.set_with(&mut level, LBM_WALL_BUF_F, &flat(&f0, &table), arithmetic).unwrap();
            gpu.set_with(&mut glevel, LBM_WALL_BUF_F, &flat(&f0, &table), arithmetic).unwrap();
            let stepper = CpuStepper::new(8).unwrap();
            for _ in 0..60 {
                cpu.step(&stepper, &mut level, &params, &prm).unwrap();
                gpu.step(&mut glevel, &params, &prm).unwrap();
            }
            let mut from_gpu = level.clone();
            let n_patches = from_gpu.n_patches();
            glevel.download_f(&mut from_gpu, 0..n_patches).unwrap();
            let wc = cpu.get_with(&mut level, LBM_WALL_BUF_F, arithmetic).unwrap();
            let wg = gpu.get_with(&mut glevel, LBM_WALL_BUF_F, arithmetic).unwrap();
            assert_eq!(level.range_flags(), 0, "{}: CPU range bits with {check:?}", case.name);
            assert_eq!(glevel.range_flags().unwrap(), 0, "{}: GPU range bits with {check:?}", case.name);
            runs.push((check, level.f_src_bits().to_vec(), from_gpu.f_src_bits().to_vec(), wc, wg));
        }
        let (_, f0, _, w0, _) = &runs[0];
        for (check, fc, fg, wc, wg) in &runs {
            assert!(fc == f0 && fg == f0, "{}: level F with {check:?} differs", case.name);
            let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same(wc, w0) && same(wg, w0), "{}: wall F with {check:?} differs", case.name);
        }
        println!("{}: range checks Off, On, Full give the same bits on both devices", case.name);
    }
}

/// D1 (`docs/spec/wall_kernel.md` 10, W3): the mass of a closed box (periodic, bodies inside,
/// a flow and sound waves from the start) on the integer path over many steps on the GPU, and
/// the same run in fp64 for scale. The mass is summed exactly from the stored words (in units
/// of 2^-60). On the integer path the regular cells keep their mass exactly and the wall nodes
/// round once per value received from a sum, with the remainder carried to the next step
/// (spec 9.2), so the integer rounding does not add up. What is left is the drift both paths
/// share: the conservation identities of the wall region hold only to fp64 rounding (table
/// weights, fp64 intermediates), and in a nearly steady flow those errors repeat every step.
/// Recorded: the mean change per sample interval against its standard error (t), the slope,
/// and the end change against a random walk (sd sqrt(n)). Fails if the integer path drifts by
/// more than 2e-20 of the volume per step: an order below the integer rounding without the
/// carry (1.2e-19 per step in the inclined channel). Steps: LBM_D1_STEPS (default 100000).
#[test]
#[ignore = "long: about a minute per case and path on the GPU"]
fn int64_mass_of_a_closed_box_has_no_trend() {
    use lbm_ref::Dd;
    let steps: usize = std::env::var("LBM_D1_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(100_000);
    let every = 10;
    let keep = [
        "sphere s = 2, node reflection",
        "sphere s = 2, surfels",
        "channel tan 1/3, node reflection",
        "wedge s = 4 (split cells), node reflection",
        "wedge s = 4 (split cells), surfels",
        "wedge s = 4 (split cells), bounce-back",
    ];
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/wall");
    std::fs::create_dir_all(dir).unwrap();
    let mut out = std::fs::File::create(format!("{dir}/w3a_d1_mass.txt")).unwrap();
    tee(
        &mut out,
        &format!(
            "D1: mass of a closed periodic box with bodies, GPU, {steps} steps, a sample every \
             {every} steps; mass in units of 2^-60, summed exactly from the stored words; integer \
             path (S = W = 60) and fp64"
        ),
    );
    let unit = (2f64).powi(60);
    let paths = [
        ("int64", Storage::Fx64 { frac: 60 }, Arithmetic::INT64),
        ("fp64", Storage::Fp64, Arithmetic::Fp64),
    ];
    let mut failures = Vec::new();
    for case in cases().into_iter().filter(|c| keep.contains(&c.name)) {
        let name = case.name;
        for &(path, storage, arithmetic) in &paths {
            let (_grid, mut level, table) = level_of(&case, storage);
            let params = Params { arithmetic, ..kernel_params(&case.sim, &table) };
            let prm = wall_params(&params, table.law.kappa, table.law.b);
            let f0 = case.sim.populations().to_vec();
            for (b, &s) in table.storage.iter().enumerate() {
                if s >= 0 {
                    level.set_cell_df((s as usize) / PATCH_CELLS, (s as usize) % PATCH_CELLS, &f0[b]);
                }
            }
            let ffi = ffi_table(&table);
            // SAFETY: the arrays of `ffi` are the table's, which outlives the walls.
            let mut gpu = unsafe { GpuWall::new(0, &ffi) }.unwrap();
            let mut glevel = GpuLevel::from_host(0, &mut level).unwrap();
            gpu.set_with(&mut glevel, LBM_WALL_BUF_F, &flat(&f0, &table), arithmetic).unwrap();
            let vol: Vec<f64> = case.sim.geometry().nodes.iter().map(|n| n.volume).collect();
            let mut host = level.clone();
            // one stored word in units of 2^-60, exactly (decoding the integers to fp64 would
            // lose about 6 bits)
            let word = |w: u64| -> Dd {
                match storage {
                    Storage::Fp64 => Dd::from(f64::from_bits(w) * unit),
                    Storage::Fx64 { .. } => Dd::from_i64(w as i64),
                }
            };
            let mut mass = |glevel: &mut GpuLevel, gpu: &mut GpuWall| -> Dd {
                let n_patches = host.n_patches();
                glevel.download_f(&mut host, 0..n_patches).unwrap();
                let bits = host.f_src_bits();
                let wf = gpu.get_bits(glevel, LBM_WALL_BUF_F).unwrap();
                let mut m = Dd::ZERO;
                for (b, &s) in table.storage.iter().enumerate() {
                    let sum = if s >= 0 {
                        let (p, c) = ((s as usize) / PATCH_CELLS, (s as usize) % PATCH_CELLS);
                        (0..Q).fold(Dd::ZERO, |a, q| a + word(bits[f_index(p, q, c)]))
                    } else {
                        let i = table.table_of[b] as usize;
                        wf[i * Q..i * Q + Q].iter().fold(Dd::ZERO, |a, &w| a + word(w))
                    };
                    m = m + if vol[b] == 1.0 { sum } else { Dd::from(vol[b]) * sum };
                }
                m
            };
            let m0 = mass(&mut glevel, &mut gpu);
            let mut samples = vec![0.0f64];
            let t0 = std::time::Instant::now();
            for s in 1..=steps {
                gpu.step(&mut glevel, &params, &prm).unwrap();
                if s % every == 0 {
                    samples.push((mass(&mut glevel, &mut gpu) - m0).to_f64());
                }
            }
            let secs = t0.elapsed().as_secs_f64();
            let range = glevel.range_flags().unwrap();
            // changes per interval: mean, standard deviation, t = mean / (sd / sqrt(n))
            let d: Vec<f64> = samples.windows(2).map(|w| w[1] - w[0]).collect();
            let n = d.len() as f64;
            let mean = d.iter().sum::<f64>() / n;
            let sd = (d.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)).sqrt();
            let t = if sd > 0.0 { mean / (sd / n.sqrt()) } else { 0.0 };
            // least-squares slope per step
            let xs: Vec<f64> = (0..samples.len()).map(|k| (k * every) as f64).collect();
            let xm = xs.iter().sum::<f64>() / xs.len() as f64;
            let ym = samples.iter().sum::<f64>() / samples.len() as f64;
            let sxy: f64 = xs.iter().zip(&samples).map(|(x, y)| (x - xm) * (y - ym)).sum();
            let sxx: f64 = xs.iter().map(|x| (x - xm) * (x - xm)).sum();
            let slope = sxy / sxx;
            let last = *samples.last().unwrap();
            let max_abs = samples.iter().fold(0.0f64, |a, x| a.max(x.abs()));
            let volume = case.sim.geometry().fluid_volume();
            tee(
                &mut out,
                &format!(
                    "{name}, {path}: {} wall nodes ({} secondary), {secs:.0} s; mass change at the \
                     end {last:.3e} (per volume {:.2e}), max |change| {max_abs:.3e}; per {every} \
                     steps mean {mean:.3e} sd {sd:.3e}, t = {t:.2}; slope {slope:.3e} per step; \
                     random walk |end| ~ sd sqrt(n) = {:.3e}; range bits {range:#x}",
                    table.len(),
                    table.n_secondary,
                    last / unit / volume,
                    sd * n.sqrt()
                ),
            );
            if range != 0 {
                failures.push(format!("{name}, {path}: range bits {range:#x}"));
            }
            let rate = (last / unit / volume / steps as f64).abs();
            if path == "int64" && rate > 2e-20 {
                failures.push(format!("{name}, {path}: mass drifts by {rate:.2e} of the volume per step"));
            }
            let stem = name
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|w| !w.is_empty())
                .collect::<Vec<_>>()
                .join("_");
            let mut csv = std::fs::File::create(format!("{dir}/w3a_d1_mass_{stem}_{path}.csv")).unwrap();
            let _ = writeln!(csv, "step,mass_change_2m60");
            for (k, v) in samples.iter().enumerate() {
                let _ = writeln!(csv, "{},{v:e}", k * every);
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// One case of each kind (inclined channel, moving walls, sphere, split cells; wall model,
/// wall elements and bounce-back).
fn picked_cases() -> Vec<Case> {
    let keep = [
        "channel tan 1/2, node reflection",
        "channel tan 1/2, moving walls, node reflection",
        "channel tan 1/2, moving walls, surfels",
        "wedge s = 4 (split cells), surfels",
        "sphere s = 1, bounce-back",
        "sphere s = 2, node reflection",
        "wedge s = 4 (split cells), node reflection",
        "wedge s = 4 (split cells), bounce-back",
    ];
    let picked = cases().into_iter().filter(|c| keep.contains(&c.name)).collect::<Vec<_>>();
    assert_eq!(picked.len(), keep.len());
    picked
}

/// Steps every case on the CPU and the GPU in `storage` and `arithmetic` and compares with
/// the reference.
fn run_cases(
    cases: Vec<Case>,
    storage: Storage,
    arithmetic: Arithmetic,
    file: &str,
    title: &str,
    tol: f64,
) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/wall");
    std::fs::create_dir_all(dir).unwrap();
    let mut out = std::fs::File::create(format!("{dir}/{file}")).unwrap();
    tee(&mut out, title);
    let steps = 200;
    let stepper = CpuStepper::new(8).unwrap();
    let mut failures = Vec::new();
    // values of the grid 2^-frac in fx64 storage
    let on_grid = |v: f64| match storage {
        Storage::Fp64 => true,
        Storage::Fx64 { frac } => {
            let x = v * (2f64).powi(i32::from(frac));
            x == x.round()
        }
    };
    for mut case in cases {
        let name = case.name;
        let (_grid, mut level, table) = level_of(&case, storage);
        let params = Params { arithmetic, ..kernel_params(&case.sim, &table) };
        let prm = wall_params(&params, table.law.kappa, table.law.b);
        let f0 = case.sim.populations().to_vec();
        for (b, &s) in table.storage.iter().enumerate() {
            if s >= 0 {
                level.set_cell_df((s as usize) / PATCH_CELLS, (s as usize) % PATCH_CELLS, &f0[b]);
            }
        }
        let ffi = ffi_table(&table);
        // SAFETY: the arrays of `ffi` are the table's, which outlives the walls.
        let mut cpu = unsafe { CpuWall::new(&ffi) }.unwrap();
        let mut gpu = unsafe { GpuWall::new(0, &ffi) }.unwrap();
        let mut glevel = GpuLevel::from_host(0, &mut level).unwrap();
        cpu.set_with(&mut level, LBM_WALL_BUF_F, &flat(&f0, &table), arithmetic).unwrap();
        gpu.set_with(&mut glevel, LBM_WALL_BUF_F, &flat(&f0, &table), arithmetic).unwrap();
        let regular = table.storage.len() - table.len();
        let vol: Vec<f64> = case.sim.geometry().nodes.iter().map(|n| n.volume).collect();
        let mass = |f: &[[f64; Q]]| -> f64 {
            let mut m = lbm_ref::Dd::ZERO;
            for (v, fb) in vol.iter().zip(f) {
                for x in fb {
                    m = m + lbm_ref::Dd::from(*v) * lbm_ref::Dd::from(*x);
                }
            }
            m.to_f64()
        };
        let m0 = mass(&f0);
        let mut gpu_diff = 0;
        let mut from_gpu = level.clone();
        for s in 1..=steps {
            cpu.step(&stepper, &mut level, &params, &prm).unwrap();
            gpu.step(&mut glevel, &params, &prm).unwrap();
            if s % 50 == 0 || s == steps {
                let wf = cpu.get(&mut level, LBM_WALL_BUF_F).unwrap();
                let fc = populations(&level, &table, &wf);
                let n_patches = from_gpu.n_patches();
                glevel.download_f(&mut from_gpu, 0..n_patches).unwrap();
                let fg = populations(&from_gpu, &table, &gpu.get(&mut glevel, LBM_WALL_BUF_F).unwrap());
                gpu_diff += diff_bits(&fg, &fc);
            }
        }
        case.sim.run(steps);
        let wf = cpu.get(&mut level, LBM_WALL_BUF_F).unwrap();
        let fc = populations(&level, &table, &wf);
        let fr = case.sim.populations();
        let scale = fr.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
        let err = fc.iter().flatten().zip(fr.iter().flatten()).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
            / scale;
        let volume = case.sim.geometry().fluid_volume();
        let (dm_kernel, dm_ref) = ((mass(&fc) - m0) / volume, (mass(fr) - m0) / volume);
        tee(
            &mut out,
            &format!(
                "{name}: {} wall nodes ({} secondary), {regular} regular cells; GPU vs CPU bits \
                 {gpu_diff}, max |f - f_ref| / max |f_ref| {err:.1e}, mass change per volume \
                 kernel {dm_kernel:.1e}, reference {dm_ref:.1e}",
                table.len(),
                table.n_secondary
            ),
        );
        if gpu_diff != 0 {
            failures.push(format!("{name}: GPU differs from CPU"));
        }
        let finite = fc.iter().flatten().chain(fr.iter().flatten()).all(|v| v.is_finite());
        // the wall elements keep mass at a moving wall only to the discretization
        // (`docs/spec/wall.md` 5.2: s~ . u_w); there the kernel changes it as the reference does
        let mass_ok = dm_kernel.abs() <= 1e-13
            || (name.contains("moving walls, surfels") && (dm_kernel - dm_ref).abs() <= 1e-13);
        if !finite || !(err <= tol && mass_ok) {
            failures.push(format!("{name}: beyond rounding ({err:.1e}, mass {dm_kernel:.1e})"));
        }
        let off_grid = wf.iter().filter(|&&v| !on_grid(v)).count();
        if off_grid != 0 {
            failures.push(format!("{name}: {off_grid} wall-node values off the storage grid"));
        }
        let (rc, rg) = (level.range_flags(), glevel.range_flags().unwrap());
        if rc != 0 || rg != 0 {
            failures.push(format!("{name}: range bits CPU {rc:#x}, GPU {rg:#x}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A mask without bits is no mask: the level steps as before, bit for bit, on both devices.
#[test]
fn empty_wall_mask_changes_nothing() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let grid = UniformBox::new([3, 2, 2], [AxisBc::Periodic, AxisBc::Walls { lo: 0, hi: 0 }, AxisBc::Periodic], true)
        .unwrap();
    let mut a = grid.build(Storage::Fp64, vec![[0.01, 0.0, 0.0]]).unwrap();
    let n = grid.n_cells().map(|v| v as f64);
    grid.init_equilibrium(&mut a, |x| {
        let s = (std::f64::consts::TAU * x[0] as f64 / n[0]).sin();
        (1.0 + 1e-3 * s, [0.03 + 0.01 * s, 0.005 * s, 0.0])
    })
    .unwrap();
    let mut b = a.clone();
    b.set_wall_mask(Some(vec![0; grid.n_patches()])).unwrap();
    assert!(b.wall_mask().is_empty());
    let params = Params::new(0.01, 0.6);
    let stepper = CpuStepper::new(4).unwrap();
    let mut ga = GpuLevel::from_host(0, &mut a).unwrap();
    let mut gb = GpuLevel::from_host(0, &mut b).unwrap();
    gb.set_wall_mask(Some(&vec![0; grid.n_patches()])).unwrap();
    for _ in 0..20 {
        stepper.step(&mut a, &params).unwrap();
        stepper.step(&mut b, &params).unwrap();
        ga.step(&params).unwrap();
        gb.step(&params).unwrap();
    }
    assert_eq!(a.f_src_bits(), b.f_src_bits());
    let (mut ha, mut hb) = (a.clone(), a.clone());
    ga.download_f(&mut ha, 0..grid.n_patches()).unwrap();
    gb.download_f(&mut hb, 0..grid.n_patches()).unwrap();
    assert_eq!(ha.f_src_bits(), hb.f_src_bits());
    assert_eq!(ha.f_src_bits(), a.f_src_bits());
}

/// W3b (spec section 7): the level and its walls stepped on one F buffer (AA) give after
/// every step the bits of two buffers: the pre-collision values of every regular cell (read
/// in the places of the next step's parity), M of every cell, and F, M, the post-collision
/// values and the carry of every wall node. The GPU gives the CPU's bits, the whole F buffer
/// included. fp64, fx64 "store only" and the integer path; an odd number of steps ends in the
/// odd layout.
#[test]
fn aa_level_with_wall_nodes_equals_two_buffers() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/wall");
    std::fs::create_dir_all(dir).unwrap();
    let mut out = std::fs::File::create(format!("{dir}/w3b_aa.txt")).unwrap();
    tee(
        &mut out,
        "W3b: one F buffer (AA) against two, the same level and wall nodes, 41 steps; \
         differing bits after every step (regular cells, M, wall nodes) and GPU vs CPU",
    );
    let steps = 41;
    let stepper = CpuStepper::new(8).unwrap();
    let mut failures = Vec::new();
    let mut checked_modes = false;
    let diff = |a: &[u64], b: &[u64]| a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len());
    let m_bits = |m: &[f64]| m.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();
    let node_bufs = [LBM_WALL_BUF_F, LBM_WALL_BUF_M, LBM_WALL_BUF_POST, LBM_WALL_BUF_CARRY];
    for (tag, storage, arithmetic) in [
        ("fp64", Storage::Fp64, Arithmetic::Fp64),
        ("fx64 store only", Storage::Fx64 { frac: 48 }, Arithmetic::Fp64),
        ("int64", Storage::Fx64 { frac: 60 }, Arithmetic::INT64),
    ] {
        for case in picked_cases() {
            let name = case.name;
            let (_grid, mut level, table) = level_of(&case, storage);
            let params = Params { arithmetic, ..kernel_params(&case.sim, &table) };
            let prm = wall_params(&params, table.law.kappa, table.law.b);
            let f0 = case.sim.populations().to_vec();
            for (b, &s) in table.storage.iter().enumerate() {
                if s >= 0 {
                    level.set_cell_df((s as usize) / PATCH_CELLS, (s as usize) % PATCH_CELLS, &f0[b]);
                }
            }
            let ffi = ffi_table(&table);
            let wall_f = flat(&f0, &table);
            // SAFETY: the arrays of `ffi` are the table's, which outlives the walls.
            let mut two = unsafe { CpuWall::new(&ffi) }.unwrap();
            two.set_with(&mut level, LBM_WALL_BUF_F, &wall_f, arithmetic).unwrap();
            let mut aa = AaLevel::from_host(&level).unwrap();
            assert_eq!(aa.wall_mask(), level.wall_mask());
            let mut cpu = unsafe { CpuWall::new(&ffi) }.unwrap();
            cpu.set_aa(true).unwrap();
            cpu.aa_set(&mut aa, LBM_WALL_BUF_F, &wall_f, arithmetic).unwrap();
            let mut gaa = GpuAaLevel::from_host(0, &mut aa).unwrap();
            let mut gpu = unsafe { GpuWall::new(0, &ffi) }.unwrap();
            gpu.set_aa(true).unwrap();
            gpu.aa_set(&mut gaa, LBM_WALL_BUF_F, &wall_f, arithmetic).unwrap();
            if !checked_modes {
                // a wall level not in AA mode refuses a one-buffer level, and one in AA mode
                // refuses a two-buffer level
                let mut plain = unsafe { CpuWall::new(&ffi) }.unwrap();
                assert!(plain.aa_stage(&mut aa, LBM_WALL_STAGE_MACRO, &params, &prm).is_err());
                assert!(cpu.stage_with(&mut level, LBM_WALL_STAGE_MACRO, &params, &prm).is_err());
                let mut glevel = GpuLevel::from_host(0, &mut level).unwrap();
                assert!(gpu.stage_with(&mut glevel, LBM_WALL_STAGE_MACRO, &params, &prm).is_err());
                checked_modes = true;
            }
            // regular cells: fluid, without a wall node
            let n_patches = level.n_patches();
            let mask = level.wall_mask().to_vec();
            let regular: Vec<(usize, usize)> = (0..n_patches)
                .flat_map(|p| (0..PATCH_CELLS).map(move |c| (p, c)))
                .filter(|&(p, c)| level.flags()[p * PATCH_CELLS + c] == 0 && (mask[p] >> c) & 1 == 0)
                .collect();
            let (mut cell_diff, mut m_diff, mut node_diff, mut gpu_diff) = (0, 0, 0, 0);
            let mut from_gpu = aa.clone();
            for s in 1..=steps {
                two.step(&stepper, &mut level, &params, &prm).unwrap();
                cpu.aa_step(&stepper, &mut aa, &params, &prm).unwrap();
                gpu.aa_step(&mut gaa, &params, &prm).unwrap();
                let bits = level.f_src_bits();
                for &(p, c) in &regular {
                    let a = aa.cell_bits(p, c);
                    cell_diff += (0..Q).filter(|&q| a[q] != bits[f_index(p, q, c)]).count();
                }
                m_diff += diff(&m_bits(level.m()), &m_bits(aa.m()));
                for buf in node_bufs {
                    node_diff += diff(&two.get_bits(&mut level, buf).unwrap(), &cpu.aa_get_bits(&mut aa, buf).unwrap());
                }
                if s <= 4 || s % 10 == 0 || s == steps {
                    gaa.download_level(&mut from_gpu).unwrap();
                    assert_eq!(from_gpu.parity(), aa.parity());
                    gpu_diff += diff(from_gpu.f_bits(), aa.f_bits());
                    gpu_diff += diff(&m_bits(from_gpu.m()), &m_bits(aa.m()));
                    for buf in node_bufs {
                        gpu_diff += diff(&gpu.aa_get_bits(&mut gaa, buf).unwrap(), &cpu.aa_get_bits(&mut aa, buf).unwrap());
                    }
                }
            }
            let ranges = (level.range_flags(), aa.range_flags(), gaa.range_flags().unwrap());
            tee(
                &mut out,
                &format!(
                    "{tag}, {name}: {} wall nodes ({} secondary), {} regular cells; AA vs two \
                     buffers: regular cells {cell_diff}, M {m_diff}, wall nodes {node_diff}; GPU vs \
                     CPU {gpu_diff}; range bits {:#x} {:#x} {:#x}",
                    table.len(),
                    table.n_secondary,
                    regular.len(),
                    ranges.0,
                    ranges.1,
                    ranges.2
                ),
            );
            if cell_diff + m_diff + node_diff + gpu_diff != 0 {
                failures.push(format!("{tag}, {name}: bits differ"));
            }
            if ranges != (0, 0, 0) {
                failures.push(format!("{tag}, {name}: range bits {ranges:x?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
