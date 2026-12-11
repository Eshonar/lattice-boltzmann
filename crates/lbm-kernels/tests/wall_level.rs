//! Wall kernels W1 (`docs/spec/wall_kernel.md` 10): a level of wall nodes (every node of a
//! periodic box with bodies in the table) stepped stage by stage on the CPU and the GPU,
//! against the reference `lbm_wall::WallSim`.
//!
//! 1. The wall stages (K2 wall function, K4 reflection, K5 mass exchange, K6 gather) on the
//!    inputs of one reference step give the reference's bits, for both wall-model
//!    reflections: the node reflection of `docs/spec/wall.md` appendix A and the wall
//!    elements of 5.2 (K4s, cases marked "surfels").
//! 2. K1 (macroscopic values) and K3 (collision, `collision.h`) agree with the reference to
//!    rounding: the kernel collision matches `lbm-ref` within tolerance, not bit for bit.
//! 3. Whole steps: the CPU and the GPU give the same bits; after many steps the populations
//!    agree with the reference to rounding, and mass is kept to rounding.

use lbm_geom::airfoil::{extrude, signed_area};
use lbm_geom::{GridFrame, Surface, SurfaceOptions, TriMesh, shapes, vec3};
use lbm_kernels::check;
use lbm_kernels::wall_ffi::*;
use lbm_ref::Params;
use lbm_wall::{
    AxisKind, Face, KernelTable, Spalding, WallGeometry, WallModelVariant, WallRule, WallSim,
};
use std::io::Write;

const Q: usize = 27;
const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

// ---------------------------------------------------------------- geometries

fn prism(poly: &[(f64, f64)], z0: f64, z1: f64) -> TriMesh {
    let mut p = poly.to_vec();
    if signed_area(&p) < 0.0 {
        p.reverse();
    }
    extrude(&p, 1.0, z0, z1).expect("valid prism")
}

fn geometry(
    mesh: &TriMesh,
    n: [usize; 3],
    s: u32,
    u_wall: impl Fn([f64; 3]) -> [f64; 3],
) -> WallGeometry {
    let surface = Surface::new(mesh, SurfaceOptions::default());
    let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
    WallGeometry::from_surface(&surface, &frame, s, n, P3, u_wall)
}

/// Periodic stack of plane channels inclined by `tan alpha = p / q` (the lbm-wall test
/// geometry): box `[q k, p k, 1]`, fluid width 3/4 of the period, lower wall at offset 0.3.
fn channel(p: u32, q: u32, k: usize, u_wall: [f64; 3]) -> (WallGeometry, [f64; 3]) {
    let r = f64::from(p * p + q * q).sqrt();
    let alpha = f64::from(p).atan2(f64::from(q));
    let n = [q as usize * k, p as usize * k, 1];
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
        mesh.append(&prism(&[pt(lo, -1.0), pt(lo, 1.0), pt(hi, 1.0), pt(hi, -1.0)], -2.0, 3.0));
    }
    (geometry(&mesh, n, 1, |_| u_wall), [t[0], t[1], 0.0])
}

/// Sphere of radius `r` in the middle of a periodic cube of edge `n`, `s` sub-cells.
fn sphere(n: usize, r: f64, s: u32) -> WallGeometry {
    let c = 0.5 * n as f64 + 0.137;
    let mesh = shapes::icosphere(vec3(c, c - 0.21, c + 0.09), r, 4);
    geometry(&mesh, [n, n, n], s, |_| [0.0; 3])
}

/// Thin wedge whose two faces fall into the same cell near the tip (the lbm-wall trailing
/// edge test, smaller): split cells with two nodes for `s = 4`.
fn wedge(s: u32) -> WallGeometry {
    let n = [48usize, 24, 1];
    let (tip, len, yc) = (32.0, 22.0, 12.3);
    let h = len * 6f64.to_radians().tan();
    let poly = [(tip - len, yc - h), (tip, yc), (tip - len, yc + h)];
    geometry(&prism(&poly, -2.0, 3.0), n, s, |_| [0.0; 3])
}

fn wall_model() -> WallRule {
    WallRule::WallModel {
        law: Spalding::default(),
        y_min: 0.75,
    }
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
    let mut sim = WallSim::new(geo, Params::new(0.01, 0.6), FP, rule);
    if let Some(v) = variant {
        sim.set_wall_model_variant(v);
    }
    sim.set_force(lbm_core::force::Force::uniform(accel));
    sim.set_equilibrium(|x| {
        let (sx, sy, sz) = ((tau * x[0] / n[0]).sin(), (tau * x[1] / n[1]).sin(), (tau * x[2] / n[2]).cos());
        (
            1e-3 * sx * sy,
            [0.04 + 0.01 * sy, 0.015 * sx + 0.005 * sz, 0.008 * sx * sy],
        )
    });
    sim.run(warm);
    sim
}

// ---------------------------------------------------------------- the kernels' level

struct Level {
    cpu: *mut LbmWallCpu,
    gpu: *mut LbmWallGpu,
    n: usize,
}

fn width(buf: i32) -> usize {
    match buf {
        LBM_WALL_BUF_F | LBM_WALL_BUF_F_DST | LBM_WALL_BUF_POST | LBM_WALL_BUF_REFL => Q,
        LBM_WALL_BUF_M => 4,
        LBM_WALL_BUF_T_DIR | LBM_WALL_BUF_X | LBM_WALL_BUF_EXCHANGE | LBM_WALL_BUF_FRICTION => 3,
        _ => 1,
    }
}

impl Level {
    fn new(t: &KernelTable) -> Level {
        let ffi = LbmWallTable {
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
        };
        let mut cpu = std::ptr::null_mut();
        let mut gpu = std::ptr::null_mut();
        unsafe {
            check(lbm_wall_cpu_create(&ffi, &mut cpu)).unwrap();
            check(lbm_wall_gpu_create(0, &ffi, &mut gpu)).unwrap();
        }
        Level { cpu, gpu, n: t.len() }
    }

    fn set(&self, buf: i32, data: &[f64]) {
        assert_eq!(data.len(), self.n * width(buf));
        unsafe {
            check(lbm_wall_cpu_set(self.cpu, buf, data.as_ptr(), data.len() as u64)).unwrap();
            check(lbm_wall_gpu_set(self.gpu, buf, data.as_ptr(), data.len() as u64)).unwrap();
        }
    }

    /// (CPU, GPU)
    fn get(&self, buf: i32) -> (Vec<f64>, Vec<f64>) {
        let len = self.n * width(buf);
        let (mut c, mut g) = (vec![0.0; len], vec![0.0; len]);
        unsafe {
            check(lbm_wall_cpu_get(self.cpu, buf, c.as_mut_ptr(), len as u64)).unwrap();
            check(lbm_wall_gpu_get(self.gpu, buf, g.as_mut_ptr(), len as u64)).unwrap();
        }
        (c, g)
    }

    fn stage(&self, stage: i32, prm: &LbmWallParams) {
        unsafe {
            check(lbm_wall_cpu_stage(self.cpu, stage, prm, 0, self.n as u64)).unwrap();
            check(lbm_wall_gpu_stage(self.gpu, stage, prm)).unwrap();
        }
    }

    fn step(&self, prm: &LbmWallParams) {
        for s in [
            LBM_WALL_STAGE_MACRO,
            LBM_WALL_STAGE_WALL_FUNCTION,
            LBM_WALL_STAGE_COLLIDE,
            LBM_WALL_STAGE_REFLECT,
            LBM_WALL_STAGE_MASS,
            LBM_WALL_STAGE_GATHER,
            LBM_WALL_STAGE_SWAP,
        ] {
            self.stage(s, prm);
        }
    }
}

impl Drop for Level {
    fn drop(&mut self) {
        unsafe {
            lbm_wall_cpu_destroy(self.cpu);
            lbm_wall_gpu_destroy(self.gpu);
        }
    }
}

fn params_of(sim: &WallSim, t: &KernelTable) -> LbmWallParams {
    let p = sim.params();
    LbmWallParams {
        nu: p.nu,
        r_zeta: p.bulk_ratio,
        omega2: p.omega2.unwrap_or(0.0),
        sigma: p.sigma,
        c_wale: p.c_wale,
        // the reference's force step of its next step (force.md 2.1, 4)
        force: sim.force_step().expect("force step"),
        use_grad: i32::from(t.use_gradient),
        kappa: t.law.kappa,
        b: t.law.b,
        ..LbmWallParams::default()
    }
}

/// Every cell its own slot, in x-fastest order (the kernels never look at patch
/// neighbours; the slots only have to be distinct).
fn slot_of(n: [usize; 3]) -> impl Fn([i64; 3]) -> i64 {
    move |c| c[0] + n[0] as i64 * (c[1] + n[1] as i64 * c[2])
}

fn flat<const K: usize>(v: &[[f64; K]], table: &KernelTable) -> Vec<f64> {
    table.node.iter().flat_map(|&b| v[b as usize]).collect()
}

/// Values whose bits differ.
fn diff_bits(a: &[f64], b: &[f64]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

fn out_file() -> std::fs::File {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/wall");
    std::fs::create_dir_all(dir).unwrap();
    std::fs::File::create(format!("{dir}/w1_level.txt")).unwrap()
}

fn tee(f: &mut std::fs::File, line: &str) {
    println!("{line}");
    let _ = writeln!(f, "{line}");
}

struct Case {
    name: &'static str,
    sim: WallSim,
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    for (p, q, label_wm, label_bb, label_sf) in [
        (1, 2, "channel tan 1/2, node reflection", "channel tan 1/2, bounce-back", "channel tan 1/2, surfels"),
        (1, 3, "channel tan 1/3, node reflection", "channel tan 1/3, bounce-back", "channel tan 1/3, surfels"),
        (1, 1, "channel 45 deg, node reflection", "channel 45 deg, bounce-back", "channel 45 deg, surfels"),
    ] {
        let (geo, t) = channel(p, q, 12 / q as usize * 2, [0.0; 3]);
        let g = 2e-5;
        v.push(Case {
            name: label_wm,
            sim: started(geo.clone(), wall_model(), t.map(|x| g * x), 20),
        });
        v.push(Case {
            name: label_sf,
            sim: started_surfel(geo.clone(), t.map(|x| g * x), 20),
        });
        v.push(Case {
            name: label_bb,
            sim: started(geo, WallRule::BounceBack, t.map(|x| g * x), 20),
        });
    }
    // walls sliding along themselves (a velocity with a normal part would push fluid through
    // the fixed geometry and change the mass, 5.2a)
    let tw = [2.0 / 5f64.sqrt(), 1.0 / 5f64.sqrt()];
    let (geo, t) = channel(1, 2, 6, [0.01 * tw[0], 0.01 * tw[1], 0.002]);
    v.push(Case {
        name: "channel tan 1/2, moving walls, bounce-back",
        sim: started(geo.clone(), WallRule::BounceBack, t.map(|x| 2e-5 * x), 20),
    });
    v.push(Case {
        name: "channel tan 1/2, moving walls, node reflection",
        sim: started(geo.clone(), wall_model(), t.map(|x| 2e-5 * x), 20),
    });
    v.push(Case {
        name: "channel tan 1/2, moving walls, surfels",
        sim: started_surfel(geo, t.map(|x| 2e-5 * x), 20),
    });
    for (s, label_wm, label_bb, label_sf) in [
        (1, "sphere s = 1, node reflection", "sphere s = 1, bounce-back", "sphere s = 1, surfels"),
        (2, "sphere s = 2, node reflection", "sphere s = 2, bounce-back", "sphere s = 2, surfels"),
    ] {
        let geo = sphere(16, 4.3, s);
        v.push(Case { name: label_wm, sim: started(geo.clone(), wall_model(), [1e-5, 0.0, 0.0], 15) });
        v.push(Case { name: label_sf, sim: started_surfel(geo.clone(), [1e-5, 0.0, 0.0], 15) });
        v.push(Case { name: label_bb, sim: started(geo, WallRule::BounceBack, [1e-5, 0.0, 0.0], 15) });
    }
    let geo = wedge(4);
    assert!(geo.split_cells > 0, "the wedge must have split cells");
    v.push(Case {
        name: "wedge s = 4 (split cells), node reflection",
        sim: started(geo.clone(), wall_model(), [2e-5, 0.0, 0.0], 20),
    });
    v.push(Case {
        name: "wedge s = 4 (split cells), surfels",
        sim: started_surfel(geo.clone(), [2e-5, 0.0, 0.0], 20),
    });
    v.push(Case {
        name: "wedge s = 4 (split cells), bounce-back",
        sim: started(geo, WallRule::BounceBack, [2e-5, 0.0, 0.0], 20),
    });
    v
}

#[test]
fn wall_stages_match_the_reference() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let mut out = out_file();
    tee(
        &mut out,
        "W1: wall-node level (every node in the table), stage by stage against lbm-wall; \
         'bits' = values whose bits differ, CPU vs reference and GPU vs CPU",
    );
    let mut failures = Vec::new();
    for Case { name, mut sim } in cases() {
        let n = sim.geometry().n;
        let table = sim.kernel_table(slot_of(n), true).expect("table");
        let nn = sim.geometry().nodes.len();
        assert_eq!(table.len(), nn);
        let prm = params_of(&sim, &table);
        // one reference step and its stage values
        let f0 = sim.populations().to_vec();
        sim.step();
        let mac: Vec<[f64; 4]> = (0..nn).map(|b| sim.stored_macro(b)).collect();
        let post = sim.last_post_collision().to_vec();
        let refl = sim.last_reflection().to_vec();
        let dr: Vec<f64> = sim.last_mass_increment().to_vec();
        let f1 = sim.populations().to_vec();
        let walls = sim.node_walls().to_vec();
        let nu_t = sim.eddy_viscosity().to_vec();
        let ut_ref: Vec<f64> = walls.iter().map(|w| w.u_tau).collect();
        let td_ref: Vec<[f64; 3]> = walls.iter().map(|w| w.t_dir).collect();
        let ex_ref: Vec<[f64; 3]> = walls.iter().map(|w| w.exchange).collect();
        let fr_ref: Vec<[f64; 3]> = walls.iter().map(|w| w.friction).collect();

        let lv = Level::new(&table);
        lv.set(LBM_WALL_BUF_F, &flat(&f0, &table));
        lv.set(LBM_WALL_BUF_M, &flat(&mac, &table));
        let mut line = format!(
            "{name}: {nn} nodes, {} split cells, {} secondary, {} surfels",
            sim.geometry().split_cells,
            table.n_secondary,
            table.n_surfels()
        );
        let mut cmp = |label: &str, (c, g): (Vec<f64>, Vec<f64>), reference: &[f64]| {
            let (dc, dg) = (diff_bits(&c, reference), diff_bits(&g, &c));
            line += &format!(", {label} {dc}/{dg}");
            if !reference.iter().all(|v| v.is_finite()) {
                failures.push(format!("{name}: {label}: the reference is not finite"));
            }
            if dc != 0 || dg != 0 {
                failures.push(format!("{name}: {label} differs ({dc} vs reference, {dg} GPU vs CPU)"));
            }
        };
        // K2
        lv.stage(LBM_WALL_STAGE_WALL_FUNCTION, &prm);
        cmp("u_tau", lv.get(LBM_WALL_BUF_U_TAU), &ut_ref);
        cmp("t_dir", lv.get(LBM_WALL_BUF_T_DIR), &flat(&td_ref, &table));
        // K3 (to rounding): kept aside, the reference's values go on
        lv.stage(LBM_WALL_STAGE_COLLIDE, &prm);
        let (pc, pg) = lv.get(LBM_WALL_BUF_POST);
        let (nc, ng) = lv.get(LBM_WALL_BUF_NU_T);
        let post_ref = flat(&post, &table);
        let post_err = max_abs_diff(&pc, &post_ref) / max_abs(&post_ref);
        let nut_err = max_abs_diff(&nc, &nu_t) / max_abs(&nu_t).max(1e-300);
        let collide_gpu = diff_bits(&pg, &pc) + diff_bits(&ng, &nc);
        // K4 on the reference's post-collision values
        lv.set(LBM_WALL_BUF_POST, &post_ref);
        lv.stage(LBM_WALL_STAGE_REFLECT, &prm);
        cmp("refl", lv.get(LBM_WALL_BUF_REFL), &flat(&refl, &table));
        cmp("exchange", lv.get(LBM_WALL_BUF_EXCHANGE), &flat(&ex_ref, &table));
        cmp("friction", lv.get(LBM_WALL_BUF_FRICTION), &flat(&fr_ref, &table));
        // K5, K6
        lv.stage(LBM_WALL_STAGE_MASS, &prm);
        lv.stage(LBM_WALL_STAGE_GATHER, &prm);
        cmp("drho", lv.get(LBM_WALL_BUF_DRHO), &dr);
        cmp("F(t+1)", lv.get(LBM_WALL_BUF_F_DST), &flat(&f1, &table));
        // K1 (to rounding)
        lv.stage(LBM_WALL_STAGE_MACRO, &prm);
        let (mc, mg) = lv.get(LBM_WALL_BUF_M);
        let mac_ref = flat(&mac, &table);
        let mac_err = max_abs_diff(&mc, &mac_ref);
        let macro_gpu = diff_bits(&mg, &mc);
        line += &format!(
            "; K1 max |dM| {mac_err:.1e} (GPU vs CPU {macro_gpu}), K3 max |df*|/max|f*| {post_err:.1e}, \
             nu_t {nut_err:.1e} (GPU vs CPU {collide_gpu})"
        );
        if macro_gpu != 0 || collide_gpu != 0 {
            failures.push(format!("{name}: K1 or K3 GPU differs from CPU"));
        }
        if !(mac_err <= 1e-15 && post_err <= 1e-12 && nut_err <= 1e-9) {
            failures.push(format!("{name}: K1 or K3 beyond rounding"));
        }
        tee(&mut out, &line);
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn whole_steps_cpu_equals_gpu_and_follow_the_reference() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/wall/w1_steps.txt"))
        .unwrap();
    tee(
        &mut out,
        "W1: 200 whole steps of the wall-node level (K1..K6, swap) from the same state as lbm-wall",
    );
    let steps = 200;
    let mut failures = Vec::new();
    for Case { name, mut sim } in cases() {
        let n = sim.geometry().n;
        let table = sim.kernel_table(slot_of(n), true).expect("table");
        let prm = params_of(&sim, &table);
        let lv = Level::new(&table);
        lv.set(LBM_WALL_BUF_F, &flat(sim.populations(), &table));
        let vol: Vec<f64> = table.volume.clone();
        let mass = |f: &[f64]| -> f64 {
            let mut m = lbm_ref::Dd::ZERO;
            for (i, v) in vol.iter().enumerate() {
                for q in 0..Q {
                    m = m + lbm_ref::Dd::from(*v) * lbm_ref::Dd::from(f[i * Q + q]);
                }
            }
            m.to_f64()
        };
        let m0 = mass(&lv.get(LBM_WALL_BUF_F).0);
        let mut gpu_diff = 0;
        for _ in 0..steps {
            lv.step(&prm);
            let (c, g) = lv.get(LBM_WALL_BUF_F);
            gpu_diff += diff_bits(&g, &c);
        }
        sim.run(steps);
        let (fc, _) = lv.get(LBM_WALL_BUF_F);
        let fr = flat(sim.populations(), &table);
        let err = max_abs_diff(&fc, &fr) / max_abs(&fr);
        let dm_kernel = (mass(&fc) - m0) / sim.geometry().fluid_volume();
        let dm_ref = (mass(&fr) - m0) / sim.geometry().fluid_volume();
        tee(
            &mut out,
            &format!(
                "{name}: GPU vs CPU bits {gpu_diff}, max |f - f_ref| / max |f_ref| {err:.1e}, \
                 mass change per volume kernel {dm_kernel:.1e}, reference {dm_ref:.1e}"
            ),
        );
        if gpu_diff != 0 {
            failures.push(format!("{name}: GPU differs from CPU"));
        }
        let finite = fc.iter().chain(&fr).all(|v| v.is_finite());
        // the wall elements keep mass at a moving wall only to the discretization
        // (`docs/spec/wall.md` 5.2: s~ . u_w); there the kernel changes it as the reference does
        let mass_ok = dm_kernel.abs() <= 1e-13
            || (name.contains("moving walls, surfels") && (dm_kernel - dm_ref).abs() <= 1e-13);
        if !finite || !(err <= 1e-9 && mass_ok) {
            failures.push(format!("{name}: beyond rounding ({err:.1e}, mass {dm_kernel:.1e})"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
