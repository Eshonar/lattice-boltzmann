//! The wall stages of the compressible kernels on the step on the pool (`docs/spec/amr_pool.md`
//! 14.21, tests W4a to W4d). One level with a body is the single-level kernels with their wall
//! stages bit for bit, with two buffers and with AA (W4a). On two levels with the body inside
//! the fine one the CPU with any split and the GPU give the same bits in every slot and table
//! node, AA gives those of two buffers, the total energy stays exact and the mass to rounding
//! (W4b). Regrid chains that lock the wall patches keep them in their slots, keep the energy
//! exact and the CPU, the GPU and AA together (W4c). W4a to W4c run on the integer path too
//! (Fx64(60) slots and the integer passes, `wall_kernel.md` 8.10; 14.30). What 14.21 leaves out
//! is refused (W4d).
//! With the open boundaries of a farfield box around the mesh (14.23, test O4) the CPU, the
//! GPU and AA still agree and the total energy follows the open boundaries' counters exactly.
//! With the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.4, 9.9 K6) one level is still the
//! level kernels bit for bit, `nu~` among the values, and on two levels with the body in a box
//! that is a part of level 1 the CPU, the GPU and AA agree. The same two tests run with the
//! k-omega SST model (`docs/spec/turbulence.md` 14.8), whose `k`, `omega`, `S F2` and copies of
//! the step are among the values.
//!
//! Bodies: a sphere of radius 4.3 with bounce-back (s = 1) and with wall elements and WALE
//! (s = 2), as in `lbm-kernels`' `tests/wall_comp.rs`.

use std::collections::HashMap;

use lbm_comp::{CompParams as RefParams, DefectScheme, EnergyScheme, ViscLaw};
use lbm_geom::{GridFrame, Surface, SurfaceOptions, TriMesh, shapes, vec3};
use lbm_kernels::comp::{self, CompCellState, CompLayout, CompLevel, CompParams, ENERGY_NONE, flag, level};
use lbm_kernels::wall_comp::{
    CpuCompWall, LBM_WALL_COMP_BUF_A, LBM_WALL_COMP_BUF_E, LBM_WALL_COMP_BUF_F, LBM_WALL_COMP_BUF_M,
    LBM_WALL_COMP_BUF_NT, LBM_WALL_COMP_BUF_OMEGA, LBM_WALL_COMP_BUF_SF, LbmWallCompParams, LbmWallCompTable,
};
use lbm_kernels::wall_ffi::LbmWallTable;
use lbm_kernels::{KernelError, Storage, cell};
use lbm_mesh::{Domain, PatchKey, Topology};
use lbm_kernels::comp_open::target;
use lbm_pool::comp_open::{CompOpen, CompOpenExec, Counters, Face as OpenFace, Layer, OpenParams, OpenSnapshot};
use lbm_pool::comp_step::{CompHook, CompMultiStep, CompStepFields, GpuCompStepFields, M_ROWS, comp_level_params};
use lbm_pool::comp_wall::{CompWallExec, CompWalls};
use lbm_pool::data_move::Moved;
use lbm_pool::multi::{Cuts, Placement};
use lbm_pool::step::Reflux;
use lbm_pool::tree::{
    self, DecideOptions, Forest, Pool, Snapshot, TreeBox, TreeExec, decide, derive, finish, load, restructure,
    snapshot,
};
use lbm_pool::{CpuTree, GpuTree, Split};
use lbm_wall::sim::comp::CompKernelTable;
use lbm_wall::{
    AxisKind, CompWallSim, Face, KernelTable, MenterSst, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallGeometry,
    WallModelVariant, WallRule, WallSim,
};

const CELLS: usize = 64;
const Q: usize = 27;

fn gpu_ok() -> bool {
    if lbm_kernels::gpu_count().map(|n| n < 1).unwrap_or(true) {
        println!("no CUDA device: GPU part skipped");
        return false;
    }
    if lbm_kernels::gpu_fmad_enabled() {
        println!("GPU built with FMA contraction: bit comparison skipped");
        return false;
    }
    true
}

// ------------------------------------------------------------------ bodies (wall_comp.rs's)

fn geometry(mesh: &TriMesh, n: [usize; 3], s: u32, axes: [AxisKind; 3]) -> WallGeometry {
    let surface = Surface::new(mesh, SurfaceOptions::default());
    let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
    WallGeometry::from_surface(&surface, &frame, s, n, axes, |_| [0.0; 3])
}

fn wall_model() -> WallRule {
    WallRule::WallModel { law: Spalding::default(), y_min: 0.75 }
}

/// Air with the defaults of the proposal and WALE constant `c_wale`.
fn ref_params(c_wale: f64) -> RefParams {
    let mut p = RefParams::air(0.02, 0.6);
    p.base.c_wale = c_wale;
    p
}

#[derive(Clone, Copy)]
struct Body {
    name: &'static str,
    s: u32,
    wall_model: bool,
}

const BODIES: [Body; 2] = [
    Body { name: "sphere s = 1, bounce-back", s: 1, wall_model: false },
    Body { name: "sphere s = 2, wall elements, WALE", s: 2, wall_model: true },
];

/// The stepper of a sphere of radius 4.3 off the middle of the box `n`^3 (cells of its level).
/// Open axes make it a part of the level (its kernel table only).
fn body_sim(b: Body, n: usize, axes: [AxisKind; 3]) -> CompWallSim {
    let c = 0.5 * n as f64 + 0.137;
    let mesh = shapes::icosphere(vec3(c, c - 0.21, c + 0.09), 4.3, 4);
    let geo = geometry(&mesh, [n; 3], b.s, axes);
    let (rule, c_wale) = if b.wall_model { (wall_model(), 0.5) } else { (WallRule::BounceBack, 0.0) };
    let par = ref_params(c_wale);
    let faces = axes.map(|k| if k == AxisKind::Periodic { [Face::Periodic; 2] } else { [Face::Outflow; 2] });
    let mut sim = WallSim::new(geo, par.base, faces, rule);
    if b.wall_model {
        sim.set_wall_model_variant(WallModelVariant::SURFEL);
    }
    CompWallSim::new(sim, par)
}

/// The periodic 16^3 case of W4a with a smooth non-uniform start and four steps behind it.
fn started(b: Body, accel: [f64; 3]) -> CompWallSim {
    warmed(body_sim(b, 16, [AxisKind::Periodic; 3]), accel)
}

/// The distance of `x` to the sphere of radius 4.3 around `centre`, never below a quarter cell.
fn sphere_distance(x: [f64; 3], centre: [f64; 3]) -> f64 {
    let r = (0..3).map(|a| (x[a] - centre[a]).powi(2)).sum::<f64>().sqrt();
    (r - 4.3).abs().max(0.25)
}

/// The stepper of the sphere of [`body_sim`] with wall elements and the Spalart-Allmaras model
/// (no shielding, the solved wall condition; `docs/spec/turbulence.md` 4.1) in the box `n`^3.
/// The model's distance is that to the sphere (not to its copies beyond periodic faces: the
/// bits do not need the true distance); `nu~` starts away from what the model would settle at.
fn sa_sim(n: usize, axes: [AxisKind; 3]) -> CompWallSim {
    let c = 0.5 * n as f64 + 0.137;
    let centre = [c, c - 0.21, c + 0.09];
    let mesh = shapes::icosphere(vec3(centre[0], centre[1], centre[2]), 4.3, 4);
    let par = ref_params(0.0);
    let faces = axes.map(|k| if k == AxisKind::Periodic { [Face::Periodic; 2] } else { [Face::Outflow; 2] });
    let mut sim = WallSim::new(geometry(&mesh, [n; 3], 2, axes), par.base, faces, wall_model());
    sim.set_wall_model_variant(WallModelVariant::SURFEL);
    let dist = move |x: [f64; 3]| sphere_distance(x, centre);
    sim.set_spalart_allmaras(Some(SpalartAllmaras {
            distance: Box::new(dist),
            free_stream: 3.0,
            outer: SaOuter::Rans,
            wall_nodes: SaWallNodes::Solved { model_eddy: false },
        }));
    let (tau, nf, nu) = (std::f64::consts::TAU, n as f64, par.base.nu);
    sim.set_nu_tilde(move |x| {
        let wave = (tau * x[0] / nf).sin() * (tau * x[1] / nf).cos();
        nu * (0.3 + 0.25 * dist(x).min(6.0)) * (1.0 + 0.3 * wave)
    });
    CompWallSim::new(sim, par)
}

/// [`started`] for the sphere with the Spalart-Allmaras model ([`sa_sim`]).
fn started_sa(accel: [f64; 3]) -> CompWallSim {
    warmed(sa_sim(16, [AxisKind::Periodic; 3]), accel)
}

/// `prm` with the Spalart-Allmaras model of a one-level run (`docs/spec/turbulence.md` 9.1).
fn with_model(mut prm: CompParams) -> CompParams {
    prm.sa = comp::SA_RANS;
    prm.sa_scale = 1.0;
    prm.sa_far = 3.0 * prm.nu;
    prm
}

// ==================== k-omega SST: begin (docs/spec/turbulence.md 14.8)
/// The stream of the k-omega SST model of the tests, in the lattice units of the walls' level.
const SST_STREAM: lbm_wall::sst::Ambient = lbm_wall::sst::Ambient { k: 1.0e-7, omega: 2.0e-3, cd_min: 1.0e-12 };

/// `[k, omega]` of the tests' start at the wall distance `d` (cells of the walls' level): a log
/// layer with the friction velocity 0.02, up to eight cells from the wall (its eddy viscosity
/// grows with the distance, and with the viscosity must stay below 3/16, R4).
fn sst_start(nu: f64, d: f64) -> [f64; 2] {
    lbm_wall::sst::wall_values(nu, 4.0e-4, d.min(8.0))
}

/// The stepper of [`sa_sim`] with the k-omega SST model in the place of the Spalart-Allmaras
/// model: `k` and `omega` start from [`sst_start`] with a wave on them.
fn sst_sim(n: usize, axes: [AxisKind; 3]) -> CompWallSim {
    let c = 0.5 * n as f64 + 0.137;
    let centre = [c, c - 0.21, c + 0.09];
    let mesh = shapes::icosphere(vec3(centre[0], centre[1], centre[2]), 4.3, 4);
    let par = ref_params(0.0);
    let faces = axes.map(|k| if k == AxisKind::Periodic { [Face::Periodic; 2] } else { [Face::Outflow; 2] });
    let mut sim = WallSim::new(geometry(&mesh, [n; 3], 2, axes), par.base, faces, wall_model());
    sim.set_wall_model_variant(WallModelVariant::SURFEL);
    let dist = move |x: [f64; 3]| sphere_distance(x, centre);
    sim.set_sst(Some(MenterSst { distance: Box::new(dist), ambient: SST_STREAM, shield: None }));
    let (tau, nf, nu) = (std::f64::consts::TAU, n as f64, par.base.nu);
    sim.set_sst_values(move |x| {
        let wave = (tau * x[0] / nf).sin() * (tau * x[1] / nf).cos();
        let [k, w] = sst_start(nu, dist(x));
        [k * (1.0 + 0.3 * wave), w * (1.0 - 0.2 * wave)]
    });
    CompWallSim::new(sim, par)
}

/// [`started`] for the sphere with the k-omega SST model ([`sst_sim`]).
fn started_sst(accel: [f64; 3]) -> CompWallSim {
    warmed(sst_sim(16, [AxisKind::Periodic; 3]), accel)
}

/// `prm` with the k-omega SST model of a one-level run.
fn with_sst_model(mut prm: CompParams) -> CompParams {
    prm.sa = comp::SA_SST;
    prm.sa_scale = 1.0;
    (prm.sst_k, prm.sst_omega, prm.sst_cd) = (SST_STREAM.k, SST_STREAM.omega, SST_STREAM.cd_min);
    prm
}
// ==================== k-omega SST: end

/// `comp` (periodic 16^3) with a smooth non-uniform start and four steps behind it.
fn warmed(mut comp: CompWallSim, accel: [f64; 3]) -> CompWallSim {
    comp.set_force(lbm_kernels::force::Force::uniform(accel));
    let tau = std::f64::consts::TAU;
    let n = 16.0;
    comp.set_state(|x| {
        let (sx, sy, cz) = ((tau * x[0] / n).sin(), (tau * x[1] / n).sin(), (tau * x[2] / n).cos());
        (
            1.0 + 0.01 * sx * sy,
            [0.05 + 0.015 * sy, 0.015 * sx + 0.005 * cz, 0.008 * sx * sy],
            1.0 + 0.03 * sx * cz - 0.02 * sy,
        )
    });
    comp.run(4);
    comp
}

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

fn ffi_comp_table(t: &KernelTable, ct: &CompKernelTable) -> LbmWallCompTable {
    LbmWallCompTable {
        n_ring: ct.ring_slot.len() as i64,
        n_mixed: ct.mf_keep.len() as i64,
        n_links: ct.lk_a.len() as i64,
        n_behind: ct.lk_bh_ref.len() as i64,
        n_ahead: ct.lk_ah_ref.len() as i64,
        n_slots: ct.mx_node.len() as i64,
        n_items: ct.eg_item.len() as i64,
        volume: t.volume.as_ptr(),
        ring_slot: ct.ring_slot.as_ptr(),
        ring_face: ct.ring_face.as_ptr().cast(),
        mf_keep: ct.mf_keep.as_ptr(),
        mf_excl: ct.mf_excl.as_ptr().cast(),
        lk_a: ct.lk_a.as_ptr(),
        lk_b: ct.lk_b.as_ptr(),
        lk_q: ct.lk_q.as_ptr(),
        lk_o: ct.lk_o.as_ptr(),
        lk_bh_start: ct.lk_bh_start.as_ptr(),
        lk_bh_ref: ct.lk_bh_ref.as_ptr(),
        lk_bh_w: ct.lk_bh_w.as_ptr(),
        lk_ah_start: ct.lk_ah_start.as_ptr(),
        lk_ah_ref: ct.lk_ah_ref.as_ptr(),
        lk_ah_w: ct.lk_ah_w.as_ptr(),
        mx_start: ct.mx_start.as_ptr(),
        mx_node: ct.mx_node.as_ptr(),
        sf_slot: ct.sf_slot.as_ptr(),
        eg_start: ct.eg_start.as_ptr(),
        eg_item: ct.eg_item.as_ptr(),
        sa: ct.model_kind(),
        sa_class: ct.sa_class.as_ptr(),
        sa_ring: ct.sa_ring.as_ptr(),
        sa_dist: ct.sa_dist.as_ptr(),
        sa_full: ct.sa_full.as_ptr(),
    }
}

/// The format of the F slots of a level with parameters `prm`: Fx64(60) on the integer path.
fn storage_of(prm: &CompParams) -> Storage {
    if prm.int_arithmetic() {
        Storage::Fx64 { frac: comp::INT_BITS as u8 }
    } else if prm.storage == lbm_kernels::ffi::LBM_STORAGE_FX64 {
        Storage::Fx64 { frac: prm.frac as u8 }
    } else {
        Storage::Fp64
    }
}

/// The value of an F slot of format `st` (`cell::decode` of one slot).
fn value_of(st: Storage, bits: u64) -> f64 {
    let mut v = [0.0];
    cell::decode(st, &[bits], &mut v).unwrap();
    v[0]
}

/// `prm` on the integer path when `int`.
fn arith(prm: CompParams, int: bool) -> CompParams {
    if int { prm.with_int_arithmetic() } else { prm }
}

/// The name of the arithmetic.
fn arith_name(int: bool) -> &'static str {
    if int { "integer path" } else { "fp64" }
}

/// The kernel parameters of the reference's, fp64 slots, with the body force.
fn kernel_params(par: &RefParams, accel: [f64; 3]) -> CompParams {
    let b = &par.base;
    let (pow_p, pow_q) = lbm_comp::thermo::rational_exponent(par.gamma).expect("gamma - 1 = p / q");
    let (visc, theta_ref, suth_s) = match par.visc {
        ViscLaw::Kinematic => (comp::VISC_KINEMATIC, 0.0, 0.0),
        ViscLaw::Dynamic => (comp::VISC_DYNAMIC, 0.0, 0.0),
        ViscLaw::Sutherland { theta_ref, s } => (comp::VISC_SUTHERLAND, theta_ref, s),
    };
    let defect = match par.defect {
        DefectScheme::Off => comp::DEFECT_OFF,
        DefectScheme::Central => comp::DEFECT_CENTRAL,
        DefectScheme::Upwind => comp::DEFECT_UPWIND,
        DefectScheme::Characteristic => comp::DEFECT_CHARACTERISTIC,
    };
    assert_eq!(par.energy, EnergyScheme::Total);
    let mut flags = flag::USE_GRAD;
    for (on, bit) in [
        (b.galilean_correction, flag::GALILEAN),
        (b.fd_defect, flag::FD_DEFECT),
        (b.post_correction, flag::POST_CORRECTION),
        (par.cubic_fd, flag::CUBIC_FD),
        (par.sensor.on, flag::SENSOR),
        (par.sensor.ducros, flag::DUCROS),
        (par.sigma_schedule.is_some(), flag::SCHEDULE),
        (par.entropy, flag::ENTROPY),
        (par.second_order_departure, flag::SECOND_ORDER),
        (par.clip, flag::CLIP),
        (par.heat_sources, flag::HEAT),
    ] {
        if on {
            flags |= bit;
        }
    }
    let sch = par.sigma_schedule.unwrap_or(lbm_comp::SigmaSchedule { s0: 0.0, m1: 0.0, s1: 0.0, m2: 0.0, m3: 0.0 });
    CompParams {
        nu: b.nu,
        r_zeta: b.bulk_ratio,
        omega2: b.omega2.unwrap_or(0.0),
        sigma: b.sigma,
        c_wale: b.c_wale,
        // the reference has stepped with the force before (`started`): the kick is accel
        force: lbm_kernels::force::ForceStep::uniform(accel, accel),
        gamma: par.gamma,
        prandtl: par.prandtl,
        prandtl_t: par.prandtl_t,
        theta_ref,
        suth_s,
        upwind_lo: par.upwind_mach[0],
        upwind_hi: par.upwind_mach[1],
        sensor_s0: par.sensor.s0,
        sensor_s1: par.sensor.s1,
        c_beta: par.sensor.c_beta,
        sigma_shock: par.sensor.sigma_shock,
        sched_s0: sch.s0,
        sched_m1: sch.m1,
        sched_s1: sch.s1,
        sched_m2: sch.m2,
        sched_m3: sch.m3,
        visc,
        defect,
        energy: comp::ENERGY_TOTAL,
        pow_p: pow_p as i32,
        pow_q: pow_q as i32,
        flags,
        storage: 0,
        frac: 0,
        sa_scale: 1.0,
        sa_far: 0.0,
        sigma_dist: 0.0,
        sst_k: 0.0,
        sst_omega: 0.0,
        sst_cd: 0.0,
        sa: 0,
        reserved: 0,
    }
    .with_storage(Storage::Fp64)
}

// ------------------------------------------------------------------ meshes and states

/// Level-0 patches `n0`, periodic; `boxes[l]` (patch coordinates of level `l`) is refined.
fn nested(n0: [u32; 3], boxes: &[([u32; 3], [u32; 3])]) -> Topology {
    nested_in(n0, [true; 3], boxes)
}

/// `nested` on a domain whose periodic axes are `periodic`.
fn nested_in(n0: [u32; 3], periodic: [bool; 3], boxes: &[([u32; 3], [u32; 3])]) -> Topology {
    let domain = Domain::new(n0, periodic).unwrap();
    let mut leaves = Vec::new();
    fn walk(k: PatchKey, boxes: &[([u32; 3], [u32; 3])], out: &mut Vec<PatchKey>) {
        let l = k.level as usize;
        let inside = l < boxes.len() && (0..3).all(|a| k.coords[a] >= boxes[l].0[a] && k.coords[a] < boxes[l].1[a]);
        if inside {
            for o in 0..8u32 {
                let c = [0, 1, 2].map(|a| 2 * k.coords[a] + ((o >> a) & 1));
                walk(PatchKey::new(k.level + 1, c[0], c[1], c[2]), boxes, out);
            }
        } else {
            out.push(k);
        }
    }
    for z in 0..n0[2] {
        for y in 0..n0[1] {
            for x in 0..n0[0] {
                walk(PatchKey::new(0, x, y, z), boxes, &mut leaves);
            }
        }
    }
    Topology::from_leaves(domain, &leaves).unwrap()
}

fn forest_of(t: &Topology) -> Forest {
    let d = t.domain();
    let mut leaves: Vec<Vec<u64>> = vec![Vec::new(); t.num_levels()];
    for k in t.leaves() {
        leaves[k.level as usize].push(k.morton());
    }
    for l in &mut leaves {
        l.sort_unstable();
    }
    let holes: Vec<Vec<u64>> = (0..t.num_levels()).map(|l| t.hole_codes(l).to_vec()).collect();
    let tbox = TreeBox {
        n0: d.n0,
        periodic: d.periodic,
    };
    Forest::from_leaves(tbox, &leaves, &holes).unwrap()
}

/// The state of a point in level-0 cell units; gradients per level-0 cell.
#[derive(Clone, Copy, Default)]
struct Point {
    drho: f64,
    u: [f64; 3],
    theta: f64,
    grad: [f64; 9],
    grho: [f64; 3],
    gtheta: [f64; 3],
}

/// A smooth periodic bump of density and temperature in a sheared flow, on a box of `len`
/// level-0 cells (comp_step.rs's).
fn pulse(len: [f64; 3]) -> impl Fn([f64; 3]) -> Point {
    move |x| {
        let k: [f64; 3] = std::array::from_fn(|a| 2.0 * std::f64::consts::PI / len[a]);
        let c = [0.37 * len[0], 0.52 * len[1], 0.45 * len[2]];
        let h: [f64; 3] = std::array::from_fn(|a| 0.5 + 0.5 * (k[a] * (x[a] - c[a])).cos());
        let dh: [f64; 3] = std::array::from_fn(|a| -0.5 * k[a] * (k[a] * (x[a] - c[a])).sin());
        let g = h[0] * h[1] * h[2];
        let dg = [dh[0] * h[1] * h[2], h[0] * dh[1] * h[2], h[0] * h[1] * dh[2]];
        let (sy, cy) = (k[1] * x[1]).sin_cos();
        let (sz, cz) = (k[2] * x[2]).sin_cos();
        let (sx, cx) = (k[0] * x[0]).sin_cos();
        let mut grad = [0.0; 9];
        grad[3] = 0.02 * k[1] * cy;
        grad[7] = 0.01 * k[2] * cz;
        grad[2] = 0.01 * k[0] * cx;
        Point {
            drho: 0.02 * g,
            u: [0.05 + 0.02 * sy, 0.01 * sz, -0.02 + 0.01 * sx],
            theta: 1.0 + 0.01 * g,
            grad,
            grho: dg.map(|v| 0.02 * v),
            gtheta: dg.map(|v| 0.01 * v),
        }
    }
}

/// Cell centre in level-0 cell units.
fn centre(key: PatchKey, c: usize) -> [f64; 3] {
    let h = 1.0 / (1u64 << key.level) as f64;
    let ijk = [c & 3, (c >> 2) & 3, c >> 4];
    std::array::from_fn(|a| (4.0 * key.coords[a] as f64 + ijk[a] as f64 + 0.5) * h)
}

/// Every patch of the snapshot: (level, slot, key).
fn patches_of(s: &Snapshot) -> Vec<(usize, usize, PatchKey)> {
    (0..s.patches.len())
        .map(|k| {
            let node = s.patches[k] as usize;
            let level = s.nodes.level[node];
            (level as usize, s.patch_slots[k] as usize, PatchKey::from_morton(level, s.nodes.key[node]))
        })
        .collect()
}

/// The real slots of level `l`.
fn real_slots(s: &Snapshot, l: usize) -> Vec<usize> {
    let r = s.derived.ranges[l];
    (r[0]..r[1]).map(|k| s.patch_slots[k as usize] as usize).collect()
}

/// Every slot from `init`: F of parity 0 rebuilt from the state with the level's parameters,
/// A of the state, E none (comp_step.rs's `fill`).
fn fill(s: &Snapshot, params: &[CompParams], init: &dyn Fn([f64; 3]) -> Point, f: &mut CompStepFields) {
    for (l, slot, key) in patches_of(s) {
        let prm = &params[l];
        let h = 1.0 / (1u64 << l) as f64;
        for c in 0..CELLS {
            let p = init(centre(key, c));
            let state = CompCellState {
                drho: p.drho,
                u: p.u,
                theta: p.theta,
                grad: p.grad.map(|v| v * h),
                grho: p.grho.map(|v| v * h),
                gtheta: p.gtheta.map(|v| v * h),
            };
            let src = level::defect_source(prm, &state).unwrap();
            let df = level::rebuild_cell_at(prm, &state, &[0.0; 3], &src).unwrap();
            let mut bits = [0u64; Q];
            cell::encode(storage_of(prm), &df, &mut bits).unwrap();
            for q in 0..Q {
                f.f[0][(slot * Q + q) * CELLS + c] = bits[q];
            }
            let rho = 1.0 + p.drho;
            let i = slot * CELLS + c;
            f.comp.a[i] = p.theta / rho.powf(prm.gamma - 1.0);
            f.comp.e[i] = ENERGY_NONE;
            f.comp.r[i] = 0;
            f.comp.flags[i] = 0;
        }
    }
}

/// The slot of every real patch by (level, Morton code).
fn real_slot_map(s: &Snapshot) -> HashMap<(u8, u64), usize> {
    let mut map = HashMap::new();
    for (l, r) in s.derived.ranges.iter().enumerate() {
        for k in r[0]..r[1] {
            let node = s.patches[k as usize] as usize;
            map.insert((l as u8, s.nodes.key[node]), s.patch_slots[k as usize] as usize);
        }
    }
    map
}

/// `slot * 64 + cell` of cell `x` of level `l` (cells of the level from the domain's corner),
/// None outside the real patches of the level.
fn pool_cell(map: &HashMap<(u8, u64), usize>, l: u8, x: [i64; 3]) -> Option<usize> {
    if x.iter().any(|&v| v < 0) {
        return None;
    }
    let p = x.map(|v| (v / 4) as u32);
    let slot = *map.get(&(l, PatchKey::new(l, p[0], p[1], p[2]).morton()))?;
    Some(slot * CELLS + (x[0] % 4 + 4 * (x[1] % 4) + 16 * (x[2] % 4)) as usize)
}

// ------------------------------------------------------------------ runs

/// A device the tests run on: how its fields are made and read back.
trait Dev: CompWallExec + Sized {
    fn make(&self, host: &CompStepFields) -> Self::CompStepFields;
    fn host(f: &Self::CompStepFields) -> CompStepFields;
}

impl Dev for CpuTree {
    fn make(&self, host: &CompStepFields) -> CompStepFields {
        host.clone()
    }
    fn host(f: &CompStepFields) -> CompStepFields {
        f.clone()
    }
}

impl Dev for GpuTree {
    fn make(&self, host: &CompStepFields) -> GpuCompStepFields {
        GpuCompStepFields::upload(0, host).unwrap()
    }
    fn host(f: &GpuCompStepFields) -> CompStepFields {
        f.download().unwrap()
    }
}

/// A pool with its step and the kernel table of the walls on pool slots, before the walls.
struct Pre<E: Dev> {
    ex: E,
    f: E::CompStepFields,
    ms: CompMultiStep,
    s: Snapshot,
    table: KernelTable,
    comp: CompKernelTable,
    /// `slot * 64 + cell` of the cell of every table node.
    node_cell: Vec<usize>,
    level: usize,
    aa: bool,
}

/// A pool on `topo` with the parameters `params` of its levels (finest level `finest`) and
/// the table of `sim` on level `lw`, box cell `c` at cell `lo + c` of that level; `cells` fills
/// the host fields (from the snapshot and the table) before they go to the device.
#[allow(clippy::too_many_arguments)]
fn prepare<E: Dev>(
    mut ex: E,
    topo: &Topology,
    params: &[CompParams],
    finest: usize,
    aa: bool,
    sim: &CompWallSim,
    lw: usize,
    lo: [i64; 3],
    cells: impl FnOnce(&Snapshot, &KernelTable, &mut CompStepFields),
) -> Pre<E> {
    let forest = forest_of(topo);
    load(&mut ex, &forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    let cap = ex.capacity(Pool::Slots).unwrap() as usize;
    let map = real_slot_map(&s);
    let at = |c: [i64; 3]| pool_cell(&map, lw as u8, [0, 1, 2].map(|a| lo[a] + c[a]));
    let (mut table, mut comp) = sim.kernel_table(|c| at(c).map_or(-1, |x| x as i64)).expect("kernel table");
    assert!(comp.mask.len() <= cap, "a mask past the slots");
    table.n_patches = cap;
    comp.mask.resize(cap, 0);
    let geo = sim.wall_sim().geometry();
    let node_cell = table.node.iter().map(|&b| at(geo.nodes[b as usize].cell).expect("node cell")).collect();
    let mut host = if aa { CompStepFields::new_aa(cap as u64) } else { CompStepFields::new(cap as u64) };
    cells(&s, &table, &mut host);
    let mut f = ex.make(&host);
    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, params, finest as u8).unwrap();
    ms.set_reflux(Reflux::MassMomentum);
    ms.restrict_all(&mut ex, &mut f).unwrap();
    Pre { ex, f, ms, s, table, comp, node_cell, level: lw, aa }
}

impl<E: Dev> Pre<E> {
    /// The walls with the table's mask, or `mask` instead.
    fn walls(&mut self, mask: Option<&[u64]>) -> Result<CompWalls<E::CompWall>, KernelError> {
        let ffi = ffi_table(&self.table);
        let cffi = ffi_comp_table(&self.table, &self.comp);
        let mask = mask.unwrap_or(&self.comp.mask);
        let law = self.table.law;
        // SAFETY: the arrays of both tables are those of `self`, alive during the call.
        unsafe { CompWalls::new(&mut self.ex, &mut self.f, &self.ms, self.level, &ffi, &cffi, mask, law.kappa, law.b) }
    }
}

/// The values of every table node.
struct NodeVals {
    f: Vec<f64>,
    m: Vec<f64>,
    a: Vec<f64>,
    e: Vec<i64>,
    /// `nu~` of the Spalart-Allmaras model, `k` of the k-omega SST model (empty without a model).
    nt: Vec<f64>,
    /// `omega` and `S F2` of the k-omega SST model (empty without the model).
    sst: [Vec<f64>; 2],
}

/// The wall buffers of `omega` and `S F2`.
const SST_BUFS: [i32; 2] = [LBM_WALL_COMP_BUF_OMEGA, LBM_WALL_COMP_BUF_SF];

struct Run<E: Dev> {
    ex: E,
    f: E::CompStepFields,
    ms: CompMultiStep,
    walls: CompWalls<E::CompWall>,
    s: Snapshot,
    table: KernelTable,
    aa: bool,
}

/// The walls of `pre`, the table nodes at F, E and A of `nodes` (table order).
fn attach<E: Dev>(mut pre: Pre<E>, nodes: (Vec<f64>, Vec<i64>, Vec<f64>)) -> Run<E> {
    let mut walls = pre.walls(None).unwrap();
    let (ex, f, ms) = (&mut pre.ex, &mut pre.f, &pre.ms);
    walls.set(ex, f, ms, LBM_WALL_COMP_BUF_F, &nodes.0).unwrap();
    walls.set_i64(ex, f, ms, LBM_WALL_COMP_BUF_E, &nodes.1).unwrap();
    walls.set(ex, f, ms, LBM_WALL_COMP_BUF_A, &nodes.2).unwrap();
    Run { ex: pre.ex, f: pre.f, ms: pre.ms, walls, s: pre.s, table: pre.table, aa: pre.aa }
}

impl<E: Dev> Run<E> {
    fn step(&mut self) {
        self.ms.step_walls(&mut self.ex, &mut self.f, &mut self.walls).unwrap();
    }

    fn host(&self) -> CompStepFields {
        E::host(&self.f)
    }

    fn parities(&self) -> Vec<u8> {
        (0..self.s.derived.n_levels()).map(|l| self.ms.parity(l)).collect()
    }

    fn nodes(&mut self) -> NodeVals {
        let (ex, f, ms, w) = (&mut self.ex, &mut self.f, &self.ms, &mut self.walls);
        NodeVals {
            f: w.get(ex, f, ms, LBM_WALL_COMP_BUF_F).unwrap(),
            m: w.get(ex, f, ms, LBM_WALL_COMP_BUF_M).unwrap(),
            a: w.get(ex, f, ms, LBM_WALL_COMP_BUF_A).unwrap(),
            e: w.get_i64(ex, f, ms, LBM_WALL_COMP_BUF_E).unwrap(),
            nt: if ms.sa() { w.get(ex, f, ms, LBM_WALL_COMP_BUF_NT).unwrap() } else { Vec::new() },
            sst: if ms.sst() { SST_BUFS.map(|b| w.get(ex, f, ms, b).unwrap()) } else { [Vec::new(), Vec::new()] },
        }
    }

    /// `nu~` of the table nodes (table order); nothing without the model.
    fn set_node_nt(&mut self, nt: &[f64]) {
        if !nt.is_empty() {
            self.walls.set(&mut self.ex, &mut self.f, &self.ms, LBM_WALL_COMP_BUF_NT, nt).unwrap();
        }
    }

    /// `omega` and `S F2` of the table nodes (table order); nothing without the SST model.
    fn set_node_sst(&mut self, two: &[Vec<f64>; 2]) {
        for (buf, v) in SST_BUFS.into_iter().zip(two) {
            if !v.is_empty() {
                self.walls.set(&mut self.ex, &mut self.f, &self.ms, buf, v).unwrap();
            }
        }
    }
}

fn first_diff<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    (0..a.len()).find(|&i| a[i] != b[i])
}

fn same_f64(a: &[f64], b: &[f64], what: &str) {
    let (x, y): (Vec<u64>, Vec<u64>) = (a.iter().map(|v| v.to_bits()).collect(), b.iter().map(|v| v.to_bits()).collect());
    if let Some(i) = first_diff(&x, &y) {
        panic!("{what}: entry {i} of {}: {:?} vs {:?}", a.len(), a.get(i), b.get(i));
    }
}

fn same_nodes(a: &NodeVals, b: &NodeVals, what: &str) {
    same_f64(&a.f, &b.f, &format!("{what}: table node F"));
    same_f64(&a.m, &b.m, &format!("{what}: table node M"));
    same_f64(&a.a, &b.a, &format!("{what}: table node A"));
    same_f64(&a.nt, &b.nt, &format!("{what}: table node nu~"));
    same_f64(&a.sst[0], &b.sst[0], &format!("{what}: table node omega"));
    same_f64(&a.sst[1], &b.sst[1], &format!("{what}: table node S F2"));
    if let Some(i) = first_diff(&a.e, &b.e) {
        panic!("{what}: table node {i} E: {} vs {}", a.e[i], b.e[i]);
    }
}

/// Every buffer of every slot is the same.
fn same_all(a: &CompStepFields, b: &CompStepFields, what: &str) {
    for k in 0..2 {
        if let Some(i) = first_diff(&a.f[k], &b.f[k]) {
            panic!("{what}: F{k} slot {} q {} cell {}", i / (Q * CELLS), (i / CELLS) % Q, i % CELLS);
        }
    }
    same_f64(&a.comp.m, &b.comp.m, &format!("{what}: M"));
    same_f64(&a.comp.a, &b.comp.a, &format!("{what}: A"));
    same_f64(&a.comp.nt, &b.comp.nt, &format!("{what}: nu~"));
    same_f64(&a.comp.sst, &b.comp.sst, &format!("{what}: omega and S F2"));
    same_f64(&a.comp.mt, &b.comp.mt, &format!("{what}: the copies of omega and of the eddy viscosity"));
    for (name, x, y) in [("E", &a.comp.e, &b.comp.e), ("flux", &a.flux, &b.flux)] {
        if let Some(i) = first_diff(x, y) {
            panic!("{what}: {name} entry {i}: {} vs {}", x[i], y[i]);
        }
    }
    if let Some(i) = first_diff(&a.comp.r, &b.comp.r) {
        panic!("{what}: r entry {i}");
    }
    if let Some(i) = first_diff(&a.comp.flags, &b.comp.flags) {
        panic!("{what}: flags entry {i}");
    }
    assert_eq!(a.wall_mask(), b.wall_mask(), "{what}: wall masks");
}

/// The element of the F buffer that holds f_q of cell `c` of slot `s` between steps (14.16).
fn state_elem(nbr: &[i64], aa: bool, parity: u8, s: usize, c: usize, q: usize) -> usize {
    if !aa || parity == 0 {
        return (s * Q + q) * CELLS + c;
    }
    let e = [(q % 3) as i32 - 1, ((q / 3) % 3) as i32 - 1, (q / 9) as i32 - 1];
    let x = (c & 3) as i32 - e[0];
    let y = ((c >> 2) & 3) as i32 - e[1];
    let z = (c >> 4) as i32 - e[2];
    let k = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    let p = nbr[s * Q + k as usize];
    assert!(p >= 0, "slot {s} cell {c} q {q}: the cell at -c_q has no patch");
    let cn = ((x & 3) + 4 * (y & 3) + 16 * (z & 3)) as usize;
    (p as usize * Q + (Q - 1 - q)) * CELLS + cn
}

/// The real cells of `b` (AA) hold the state of `a` (two buffers): the logical F of the cells
/// outside the wall mask (the populations of the table nodes are in the node buffers with AA),
/// M, A, E, r and the fluxes of all.
fn same_real_aa(s: &Snapshot, a: &CompStepFields, pa: &[u8], b: &CompStepFields, pb: &[u8], what: &str) {
    for l in 0..s.derived.n_levels() {
        for slot in real_slots(s, l) {
            let mask = a.wall_mask().get(slot).copied().unwrap_or(0);
            for c in 0..CELLS {
                let i = slot * CELLS + c;
                if (mask >> c) & 1 == 0 {
                    for q in 0..Q {
                        let x = a.f(pa[l])[state_elem(&s.nbr, false, pa[l], slot, c, q)];
                        let y = b.f(pb[l])[state_elem(&s.nbr, true, pb[l], slot, c, q)];
                        assert!(x == y, "{what}: level {l} slot {slot} cell {c} F[{q}]: {} vs {}", f64::from_bits(x), f64::from_bits(y));
                    }
                }
                for k in 0..M_ROWS {
                    let j = (slot * M_ROWS + k) * CELLS + c;
                    assert!(a.comp.m[j].to_bits() == b.comp.m[j].to_bits(), "{what}: level {l} slot {slot} cell {c} M[{k}]");
                }
                assert!(a.comp.a[i].to_bits() == b.comp.a[i].to_bits(), "{what}: level {l} slot {slot} cell {c} A");
                assert!(a.comp.e[i] == b.comp.e[i], "{what}: level {l} slot {slot} cell {c} E");
                assert!(a.comp.r[i] == b.comp.r[i], "{what}: level {l} slot {slot} cell {c} r");
                if !a.comp.nt.is_empty() {
                    assert!(a.comp.nt[i].to_bits() == b.comp.nt[i].to_bits(), "{what}: level {l} slot {slot} cell {c} nu~");
                }
                if !a.comp.sst.is_empty() {
                    // the k-omega SST model: omega, S F2 and the copies of the step
                    for k in 0..2 {
                        let j = (slot * 2 + k) * CELLS + c;
                        assert!(a.comp.sst[j].to_bits() == b.comp.sst[j].to_bits(), "{what}: level {l} slot {slot} cell {c} sst[{k}]");
                        assert!(a.comp.mt[j].to_bits() == b.comp.mt[j].to_bits(), "{what}: level {l} slot {slot} cell {c} mt[{k}]");
                    }
                }
                for k in 0..3 {
                    let j = (slot * 3 + k) * CELLS + c;
                    assert!(a.flux[j] == b.flux[j], "{what}: level {l} slot {slot} cell {c} flux {k}");
                }
            }
        }
    }
}

/// Neumaier's compensated sum.
#[derive(Clone, Copy, Default)]
struct Sum {
    s: f64,
    c: f64,
}

impl Sum {
    fn add(&mut self, v: f64) {
        let t = self.s + v;
        if self.s.abs() >= v.abs() {
            self.c += (self.s - t) + v;
        } else {
            self.c += (v - t) + self.s;
        }
        self.s = t;
    }

    fn value(&self) -> f64 {
        self.s + self.c
    }
}

/// The mass deviation of the real fluid cells and the table nodes (`V sum f`) in level-0 cell
/// volumes, and the total energy: `sum (E N_l + r)` of the real fluid cells (flags 0, the ring
/// cells among them) and `N_lw sum V E` of the table nodes (None while one has none).
fn totals<E: Dev>(run: &mut Run<E>) -> (f64, Option<i128>) {
    let host = run.host();
    let nodes = run.nodes();
    let finest = run.ms.finest() as usize;
    let mut mass = Sum::default();
    let mut energy = Some(0i128);
    for l in 0..run.s.derived.n_levels() {
        let vol = 1.0 / (1u64 << (3 * l)) as f64;
        let n = level::energy_subunits((finest - l) as u32) as i128;
        let p = run.ms.parity(l);
        let st = storage_of(run.ms.params(l));
        for slot in real_slots(&run.s, l) {
            for c in 0..CELLS {
                let i = slot * CELLS + c;
                if host.comp.flags[i] != 0 {
                    continue;
                }
                let mut m = Sum::default();
                for q in 0..Q {
                    m.add(value_of(st, host.f(p)[state_elem(&run.s.nbr, run.aa, p, slot, c, q)]));
                }
                mass.add(vol * m.value());
                energy = match energy {
                    Some(s) if host.comp.e[i] != ENERGY_NONE => Some(s + host.comp.e[i] as i128 * n + host.comp.r[i] as i128),
                    _ => None,
                };
            }
        }
    }
    let lw = run.walls.level();
    let vol = 1.0 / (1u64 << (3 * lw)) as f64;
    let n = level::energy_subunits((finest - lw) as u32) as i128;
    let st = storage_of(run.ms.params(lw));
    for (k, &v) in run.table.volume.iter().enumerate() {
        let mut m = Sum::default();
        for q in 0..Q {
            m.add(value_of(st, nodes.f[k * Q + q].to_bits()));
        }
        mass.add(vol * v * m.value());
        energy = match energy {
            Some(s) if nodes.e[k] != ENERGY_NONE => Some(s + nodes.e[k] as i128 * n),
            _ => None,
        };
    }
    (mass.value(), energy)
}

// ------------------------------------------------------------------ W4a

/// The single-level kernels with their wall stages on the patches of the real slots of a
/// one-level pool (the reference of W4a).
struct Reference {
    lv: CompLevel,
    wall: CpuCompWall,
    prm: LbmWallCompParams,
    slots: Vec<usize>,
}

fn reference(s: &Snapshot, host: &CompStepFields, sim: &CompWallSim, prm: &CompParams, aa: bool, nodes: &(Vec<f64>, Vec<i64>, Vec<f64>)) -> Reference {
    let slots = real_slots(s, 0);
    let np = slots.len();
    let of_slot: HashMap<usize, usize> = slots.iter().enumerate().map(|(p, &s)| (s, p)).collect();
    let mut lv = CompLevel::new(np, storage_of(prm), if aa { CompLayout::Aa } else { CompLayout::TwoBuffers }).unwrap();
    for (p, &slot) in slots.iter().enumerate() {
        for q in 0..Q {
            lv.nbr_mut()[p * Q + q] = of_slot[&(s.nbr[slot * Q + q] as usize)] as _;
        }
        lv.f_src_bits_mut()[p * Q * CELLS..(p + 1) * Q * CELLS].copy_from_slice(&host.f[0][slot * Q * CELLS..(slot + 1) * Q * CELLS]);
        lv.a_mut()[p * CELLS..(p + 1) * CELLS].copy_from_slice(&host.comp.a[slot * CELLS..(slot + 1) * CELLS]);
        lv.e_mut()[p * CELLS..(p + 1) * CELLS].copy_from_slice(&host.comp.e[slot * CELLS..(slot + 1) * CELLS]);
    }
    if prm.sa != 0 {
        // the Spalart-Allmaras model: nu~ and the wall distance of the pool's rows
        let (mut nt, mut dist) = (vec![0.0f64; np * CELLS], vec![0.0f32; np * CELLS]);
        for (p, &slot) in slots.iter().enumerate() {
            nt[p * CELLS..(p + 1) * CELLS].copy_from_slice(&host.comp.nt[slot * CELLS..(slot + 1) * CELLS]);
            dist[p * CELLS..(p + 1) * CELLS].copy_from_slice(&host.comp.dist[slot * CELLS..(slot + 1) * CELLS]);
        }
        lv.set_sa(Some((nt, dist))).unwrap();
    }
    if prm.sa == comp::SA_SST {
        // the k-omega SST model: omega and S F2 of the pool's rows too
        let mut two = vec![0.0f64; 2 * np * CELLS];
        for (p, &slot) in slots.iter().enumerate() {
            two[2 * p * CELLS..(2 * p + 2) * CELLS].copy_from_slice(&host.comp.sst[2 * slot * CELLS..(2 * slot + 2) * CELLS]);
        }
        lv.set_sst(Some(two)).unwrap();
    }
    let map = real_slot_map(s);
    let at = |c: [i64; 3]| pool_cell(&map, 0, c).map(|x| of_slot[&(x / CELLS)] * CELLS + x % CELLS);
    let (mut t, mut ct) = sim.kernel_table(|c| at(c).map_or(-1, |x| x as i64)).expect("kernel table");
    t.n_patches = np;
    ct.mask.resize(np, 0);
    lv.set_wall_mask(Some(ct.mask.clone())).unwrap();
    let wp = LbmWallCompParams { comp: *prm, kappa: t.law.kappa, b: t.law.b };
    let (ffi, cffi) = (ffi_table(&t), ffi_comp_table(&t, &ct));
    // SAFETY: the arrays of both tables are alive during the call (it copies them).
    let mut wall = unsafe { CpuCompWall::new(&ffi, &cffi, aa) }.unwrap();
    wall.set(&mut lv, &wp, LBM_WALL_COMP_BUF_F, &nodes.0).unwrap();
    wall.set_i64(&mut lv, &wp, LBM_WALL_COMP_BUF_E, &nodes.1).unwrap();
    wall.set(&mut lv, &wp, LBM_WALL_COMP_BUF_A, &nodes.2).unwrap();
    if prm.sa != 0 {
        wall.set(&mut lv, &wp, LBM_WALL_COMP_BUF_NT, &node_nt_of_sim(&t, sim)).unwrap();
    }
    for (buf, v) in SST_BUFS.into_iter().zip(node_sst_of_sim(&t, sim)) {
        if !v.is_empty() {
            wall.set(&mut lv, &wp, buf, &v).unwrap();
        }
    }
    Reference { lv, wall, prm: wp, slots }
}

fn same_as_reference(r: &mut Reference, host: &CompStepFields, parity: u8, nodes: &NodeVals, what: &str) {
    let fp = host.f(parity);
    for (p, &slot) in r.slots.iter().enumerate() {
        let a = &r.lv.f_src_bits()[p * Q * CELLS..(p + 1) * Q * CELLS];
        let b = &fp[slot * Q * CELLS..(slot + 1) * Q * CELLS];
        if let Some(i) = first_diff(a, b) {
            panic!("{what}: patch {p} F[{}] cell {}: level {} pool {}", i / CELLS, i % CELLS, f64::from_bits(a[i]), f64::from_bits(b[i]));
        }
        same_f64(&r.lv.m()[p * M_ROWS * CELLS..(p + 1) * M_ROWS * CELLS], &host.comp.m[slot * M_ROWS * CELLS..(slot + 1) * M_ROWS * CELLS], &format!("{what}: patch {p} M"));
        same_f64(&r.lv.a()[p * CELLS..(p + 1) * CELLS], &host.comp.a[slot * CELLS..(slot + 1) * CELLS], &format!("{what}: patch {p} A"));
        assert!(r.lv.e()[p * CELLS..(p + 1) * CELLS] == host.comp.e[slot * CELLS..(slot + 1) * CELLS], "{what}: patch {p} E");
        assert!(r.lv.flux()[p * 3 * CELLS..(p + 1) * 3 * CELLS] == host.flux[slot * 3 * CELLS..(slot + 1) * 3 * CELLS], "{what}: patch {p} fluxes");
        if let Some(nt) = r.lv.nu_tilde() {
            same_f64(&nt[p * CELLS..(p + 1) * CELLS], &host.comp.nt[slot * CELLS..(slot + 1) * CELLS], &format!("{what}: patch {p} nu~"));
        }
        if let (Some(two), Some(copies)) = (r.lv.sst_fields(), r.lv.sst_copies()) {
            let (of_level, of_pool) = (2 * p * CELLS..(2 * p + 2) * CELLS, 2 * slot * CELLS..(2 * slot + 2) * CELLS);
            same_f64(&two[of_level.clone()], &host.comp.sst[of_pool.clone()], &format!("{what}: patch {p} omega and S F2"));
            same_f64(&copies[of_level], &host.comp.mt[of_pool], &format!("{what}: patch {p} copies of omega and nu_t"));
        }
    }
    let wl = NodeVals {
        f: r.wall.get(&mut r.lv, &r.prm, LBM_WALL_COMP_BUF_F).unwrap(),
        m: r.wall.get(&mut r.lv, &r.prm, LBM_WALL_COMP_BUF_M).unwrap(),
        a: r.wall.get(&mut r.lv, &r.prm, LBM_WALL_COMP_BUF_A).unwrap(),
        e: r.wall.get_i64(&mut r.lv, &r.prm, LBM_WALL_COMP_BUF_E).unwrap(),
        nt: if r.prm.comp.sa != 0 { r.wall.get(&mut r.lv, &r.prm, LBM_WALL_COMP_BUF_NT).unwrap() } else { Vec::new() },
        sst: if r.prm.comp.sa == comp::SA_SST {
            SST_BUFS.map(|b| r.wall.get(&mut r.lv, &r.prm, b).unwrap())
        } else {
            [Vec::new(), Vec::new()]
        },
    };
    same_nodes(&wl, nodes, what);
}

/// The one-level pool of W4a on 4^3 periodic patches with the walls of `sim`, the cells and
/// table nodes at the state of `sim`.
fn w4a_run<E: Dev>(ex: E, sim: &CompWallSim, prm: &CompParams, aa: bool) -> Run<E> {
    let topo = Topology::uniform(Domain::new([4, 4, 4], [true; 3]).unwrap()).unwrap();
    let st = storage_of(prm);
    let pre = prepare(ex, &topo, &[*prm], 0, aa, sim, 0, [0; 3], |_, t, host| fill_from_sim(sim, t, host, st));
    let nodes = node_state_of_sim(&pre.table, sim, st);
    let nt = node_nt_of_sim(&pre.table, sim);
    let two = node_sst_of_sim(&pre.table, sim);
    let mut run = attach(pre, nodes);
    run.set_node_nt(&nt);
    run.set_node_sst(&two);
    run
}

/// The first node of every cell at the state of `sim` (F in slots of format `st`, E, A; the
/// table's slots).
fn fill_from_sim(sim: &CompWallSim, t: &KernelTable, host: &mut CompStepFields, st: Storage) {
    let (f, e, a) = (sim.populations(), sim.stored_energy(), sim.entropy_variable());
    for (b, &x) in t.storage.iter().enumerate() {
        if x >= 0 {
            let (slot, c) = (x as usize / CELLS, x as usize % CELLS);
            let mut bits = [0u64; Q];
            cell::encode(st, &f[b], &mut bits).unwrap();
            for q in 0..Q {
                host.f[0][(slot * Q + q) * CELLS + c] = bits[q];
            }
            host.comp.e[x as usize] = e[b];
            host.comp.a[x as usize] = a[b];
        }
    }
    // the Spalart-Allmaras model: nu~ and the wall distance of the first node of every cell
    if sim.wall_sim().spalart_allmaras().is_some() {
        host.comp.enable_sa();
        let (nt, d) = (sim.wall_sim().nu_tilde(), sim.wall_sim().sa_distances());
        for (b, &x) in t.storage.iter().enumerate() {
            if x >= 0 {
                host.comp.nt[x as usize] = nt[b];
                host.comp.dist[x as usize] = d[b] as f32;
            }
        }
    }
    // the k-omega SST model: k, omega, S F2 and the wall distance of the first node of every cell
    if sim.wall_sim().sst().is_some() {
        host.comp.enable_sst();
        let ws = sim.wall_sim();
        let (k, w, sf, d) = (ws.turbulent_energy(), ws.specific_dissipation(), ws.sst_limit(), ws.sa_distances());
        for (b, &x) in t.storage.iter().enumerate() {
            if x >= 0 {
                let (slot, c) = (x as usize / CELLS, x as usize % CELLS);
                host.comp.nt[x as usize] = k[b];
                host.comp.dist[x as usize] = d[b] as f32;
                host.comp.sst[(2 * slot + comp::SST_OMEGA) * CELLS + c] = w[b];
                host.comp.sst[(2 * slot + comp::SST_SF) * CELLS + c] = sf[b];
            }
        }
    }
}

/// `nu~` of every table node at the state of `sim` (table order), with the k-omega SST model
/// `k`; empty without a model.
fn node_nt_of_sim(t: &KernelTable, sim: &CompWallSim) -> Vec<f64> {
    let ws = sim.wall_sim();
    let nt = if ws.sst().is_some() {
        ws.turbulent_energy()
    } else if ws.spalart_allmaras().is_some() {
        ws.nu_tilde()
    } else {
        return Vec::new();
    };
    t.node.iter().map(|&b| nt[b as usize]).collect()
}

/// `omega` and `S F2` of every table node at the state of `sim` (table order); empty without
/// the k-omega SST model.
fn node_sst_of_sim(t: &KernelTable, sim: &CompWallSim) -> [Vec<f64>; 2] {
    let ws = sim.wall_sim();
    if ws.sst().is_none() {
        return [Vec::new(), Vec::new()];
    }
    [ws.specific_dissipation(), ws.sst_limit()].map(|v| t.node.iter().map(|&b| v[b as usize]).collect())
}

/// Every table node at the state of `sim`: F (raw slots of format `st` in f64 containers, as
/// the wall buffers move them), E, A.
fn node_state_of_sim(t: &KernelTable, sim: &CompWallSim, st: Storage) -> (Vec<f64>, Vec<i64>, Vec<f64>) {
    let (f, e, a) = (sim.populations(), sim.stored_energy(), sim.entropy_variable());
    let raw = |v: &[f64; Q]| {
        let mut bits = [0u64; Q];
        cell::encode(st, v, &mut bits).unwrap();
        bits.map(f64::from_bits)
    };
    (
        t.node.iter().flat_map(|&b| raw(&f[b as usize])).collect(),
        t.node.iter().map(|&b| e[b as usize]).collect(),
        t.node.iter().map(|&b| a[b as usize]).collect(),
    )
}

fn w4a_case<E: Dev>(ex: E, sim: &CompWallSim, prm: &CompParams, aa: bool, steps: usize, what: &str) {
    let mut run = w4a_run(ex, sim, prm, aa);
    let host = run.host();
    let start_nt = host.comp.nt.clone();
    let mut r = reference(&run.s, &host, sim, prm, aa, &node_state_of_sim(&run.table, sim, storage_of(prm)));
    let nodes = run.nodes();
    same_as_reference(&mut r, &host, 0, &nodes, &format!("{what}, start"));
    for k in 0..steps {
        r.wall.step(&mut r.lv, &r.prm, 1).unwrap();
        run.step();
        let host = run.host();
        let nodes = run.nodes();
        let p = run.ms.parity(0);
        if aa {
            assert_eq!(r.lv.odd(), p == 1, "{what}: parities");
        }
        same_as_reference(&mut r, &host, p, &nodes, &format!("{what}, step {}", k + 1));
        assert_eq!(r.lv.range_record(), 0, "{what}, step {}: range record of the level", k + 1);
        assert_eq!(run.ms.range_record(&mut run.ex, &mut run.f).unwrap(), 0, "{what}, step {}: range record of the pool", k + 1);
    }
    if prm.sa != 0 {
        // the comparison is not empty: nu~ is finite and has moved in most cells
        let end = run.host().comp.nt;
        assert!(end.iter().all(|v| v.is_finite() && *v >= 0.0), "{what}: nu~ not finite");
        let moved = start_nt.iter().zip(&end).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert!(2 * moved > r.slots.len() * CELLS, "{what}: nu~ moved in {moved} cells");
    }
    println!(
        "{what}: {} patches, {} table nodes, {steps} steps: bits of the level kernels with walls",
        r.slots.len(),
        run.table.node.len()
    );
}

/// W4a: one level with a body is the single-level kernels and their wall stages (with a body
/// force), on the integer path and in fp64, two buffers and AA, CPU with 1 and 5 threads and
/// GPU.
#[test]
fn one_level_is_the_level_kernels_with_walls() {
    const STEPS: usize = 4;
    let accel = [1e-5, 0.0, 0.0];
    let gpu = gpu_ok();
    for int in [true, false] {
        for b in BODIES {
            let sim = started(b, accel);
            let prm = arith(kernel_params(sim.params(), accel), int);
            for aa in [false, true] {
                let layout = if aa { "AA" } else { "two buffers" };
                let name = format!("{}, {}, {layout}", b.name, arith_name(int));
                for threads in [1usize, 5] {
                    let split = if threads == 1 { Split::serial() } else { Split { threads, grain: 1 } };
                    let what = format!("{name}, CPU {threads} threads");
                    w4a_case(CpuTree::new(1, 1, split).unwrap(), &sim, &prm, aa, STEPS, &what);
                }
                if gpu {
                    w4a_case(GpuTree::new(0, 1, 1).unwrap(), &sim, &prm, aa, STEPS, &format!("{name}, GPU"));
                }
            }
        }
    }
}

/// W4a with the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.9, K6): one level with the
/// sphere of [`sa_sim`] is the single-level kernels and their wall stages, `nu~` of every cell
/// and table node among the values, on the integer path and in fp64, two buffers and AA, CPU
/// with 1 and 5 threads and GPU.
#[test]
fn one_level_with_the_model_is_the_level_kernels_with_walls() {
    const STEPS: usize = 4;
    let accel = [1e-5, 0.0, 0.0];
    let gpu = gpu_ok();
    let sim = started_sa(accel);
    for int in [true, false] {
        let prm = arith(with_model(kernel_params(sim.params(), accel)), int);
        for aa in [false, true] {
            let layout = if aa { "AA" } else { "two buffers" };
            let name = format!("sphere s = 2, Spalart-Allmaras, {}, {layout}", arith_name(int));
            for threads in [1usize, 5] {
                let split = if threads == 1 { Split::serial() } else { Split { threads, grain: 1 } };
                let what = format!("{name}, CPU {threads} threads");
                w4a_case(CpuTree::new(1, 1, split).unwrap(), &sim, &prm, aa, STEPS, &what);
            }
            if gpu {
                w4a_case(GpuTree::new(0, 1, 1).unwrap(), &sim, &prm, aa, STEPS, &format!("{name}, GPU"));
            }
        }
    }
}

/// W4a with the k-omega SST model (`docs/spec/turbulence.md` 14.8): one level with the sphere is
/// the single-level kernels and their wall stages bit for bit, `k`, `omega`, `S F2` and the
/// copies of the step among the values, on the integer path and in fp64, two buffers and AA,
/// CPU with 1 and 5 threads and GPU.
#[test]
fn one_level_with_the_sst_model_is_the_level_kernels_with_walls() {
    const STEPS: usize = 4;
    let accel = [1e-5, 0.0, 0.0];
    let gpu = gpu_ok();
    let sim = started_sst(accel);
    for int in [true, false] {
        let prm = arith(with_sst_model(kernel_params(sim.params(), accel)), int);
        for aa in [false, true] {
            let layout = if aa { "AA" } else { "two buffers" };
            let name = format!("sphere s = 2, k-omega SST, {}, {layout}", arith_name(int));
            for threads in [1usize, 5] {
                let split = if threads == 1 { Split::serial() } else { Split { threads, grain: 1 } };
                let what = format!("{name}, CPU {threads} threads");
                w4a_case(CpuTree::new(1, 1, split).unwrap(), &sim, &prm, aa, STEPS, &what);
            }
            if gpu {
                w4a_case(GpuTree::new(0, 1, 1).unwrap(), &sim, &prm, aa, STEPS, &format!("{name}, GPU"));
            }
        }
    }
}

// ------------------------------------------------------------------ W4b

/// Level-0 patches 6^3, level 1 in level-0 patches [1, 5)^3: level-1 cells [8, 40)^3.
fn w4b_topo() -> Topology {
    nested([6, 6, 6], &[([1, 1, 1], [5, 5, 5])])
}

/// The box of wall nodes: level-1 cells [12, 36)^3, the sphere in its middle.
const W4B_LO: [i64; 3] = [12; 3];
const W4B_BOX: usize = 24;

/// The parameters of levels `0 ..= finest` with level 1 that of the walls' stepper (on the
/// integer path when `int`).
fn w4b_params(sim: &CompWallSim, finest: usize, int: bool) -> Vec<CompParams> {
    let p1 = arith(kernel_params(sim.params(), [0.0; 3]), int);
    let mut p0 = p1;
    p0.nu = 0.5 * p1.nu;
    // (and the factor of the Spalart-Allmaras model's nu~, which doubles with the viscosity)
    p0.sa_scale = 0.5 * p1.sa_scale;
    let ps: Vec<CompParams> = (0..=finest).map(|l| comp_level_params(&p0, l).unwrap()).collect();
    // but the body force: level 1 has its own step of the force (cell 2^-1, force.md 5.2), the
    // stepper's reference none; without a force the two make the same bits (kind 0, a0 = 0)
    let mut want = p1;
    want.force = ps[1].force;
    assert!(ps[1] == want, "level 1 takes the stepper's parameters");
    ps
}

/// The two-level pool of W4b (`finest` the finest level of the run) with the walls of body `b`
/// on level 1: every cell from the pulse, every table node at its cell's F and A, E none.
fn w4b_run<E: Dev>(ex: E, b: Body, aa: bool, int: bool, finest: usize) -> Run<E> {
    let sim = body_sim(b, W4B_BOX, [AxisKind::Open; 3]);
    let params = w4b_params(&sim, finest, int);
    let init = pulse([24.0; 3]);
    let pre = prepare(ex, &w4b_topo(), &params, finest, aa, &sim, 1, W4B_LO, |s, _, host| fill(s, &params, &init, host));
    let host = E::host(&pre.f);
    let mut nf = Vec::new();
    let mut na = Vec::new();
    for &x in &pre.node_cell {
        let (slot, c) = (x / CELLS, x % CELLS);
        nf.extend((0..Q).map(|q| f64::from_bits(host.f[0][(slot * Q + q) * CELLS + c])));
        na.push(host.comp.a[x]);
    }
    let ne = vec![ENERGY_NONE; pre.node_cell.len()];
    attach(pre, (nf, ne, na))
}

/// What a run gives after each step: the fields, the table nodes, the parities, the totals.
struct Record {
    host: CompStepFields,
    nodes: NodeVals,
    parity: Vec<u8>,
    totals: (f64, Option<i128>),
}

fn record<E: Dev>(run: &mut Run<E>) -> Record {
    Record {
        host: run.host(),
        nodes: run.nodes(),
        parity: run.parities(),
        totals: totals(run),
    }
}

fn w4b_steps<E: Dev>(ex: E, b: Body, aa: bool, int: bool, steps: usize) -> (Run<E>, Vec<Record>) {
    let mut run = w4b_run(ex, b, aa, int, 1);
    let mut out = Vec::new();
    for _ in 0..steps {
        run.step();
        out.push(record(&mut run));
    }
    assert_eq!(run.ms.range_record(&mut run.ex, &mut run.f).unwrap(), 0, "{}: range record", b.name);
    (run, out)
}

/// W4b: two levels, the body inside level 1, on the integer path and in fp64: CPU 1, 5, 64
/// threads and GPU give the same bits in every slot and table node, AA those of two buffers in
/// the real cells and table nodes, the total energy is exact and the mass keeps to rounding.
#[test]
fn two_levels_agree_and_conserve() {
    const STEPS: usize = 4;
    let gpu = gpu_ok();
    for int in [true, false] {
        for b in BODIES {
            let name = format!("{}, {}", b.name, arith_name(int));
            let (run, serial) = w4b_steps(CpuTree::new(1, 1, Split::serial()).unwrap(), b, false, int, STEPS);
            let n_wall = run.walls.guarded_slots().len();
            for threads in [5usize, 64] {
                let (_, r) = w4b_steps(CpuTree::new(1, 1, Split { threads, grain: 1 }).unwrap(), b, false, int, STEPS);
                for (k, (x, y)) in serial.iter().zip(&r).enumerate() {
                    let what = format!("{name}: CPU {threads} threads, step {}", k + 1);
                    assert_eq!(x.parity, y.parity);
                    same_all(&x.host, &y.host, &what);
                    same_nodes(&x.nodes, &y.nodes, &what);
                }
            }
            if gpu {
                let (_, r) = w4b_steps(GpuTree::new(0, 1, 1).unwrap(), b, false, int, STEPS);
                for (k, (x, y)) in serial.iter().zip(&r).enumerate() {
                    let what = format!("{name}: GPU, step {}", k + 1);
                    same_all(&x.host, &y.host, &what);
                    same_nodes(&x.nodes, &y.nodes, &what);
                }
                println!("{name}: GPU same bits");
            }
            let mut aa_runs = vec![("CPU", w4b_steps(CpuTree::new(1, 1, Split::serial()).unwrap(), b, true, int, STEPS).1)];
            if gpu {
                aa_runs.push(("GPU", w4b_steps(GpuTree::new(0, 1, 1).unwrap(), b, true, int, STEPS).1));
            }
            for (dev, r) in &aa_runs {
                for (k, (x, y)) in serial.iter().zip(r).enumerate() {
                    let what = format!("{name}: AA {dev}, step {}", k + 1);
                    same_real_aa(&run.s, &x.host, &x.parity, &y.host, &y.parity, &what);
                    same_nodes(&x.nodes, &y.nodes, &what);
                    assert_eq!(x.totals.1, y.totals.1, "{what}: total energy");
                }
            }
            let e1 = serial[0].totals.1.expect("energy after a step");
            let m1 = serial[0].totals.0;
            let mut drift = 0f64;
            for (k, x) in serial.iter().enumerate() {
                assert_eq!(x.totals.1, Some(e1), "{name}: total energy after step {}", k + 1);
                drift = drift.max((x.totals.0 - m1).abs());
            }
            let level1_cells = (32usize * 32 * 32) as f64 / 8.0;
            println!(
                "{name}: {} table nodes, {n_wall} wall and neighbour patches, {STEPS} steps: CPU 1/5/64{} same bits, AA = two buffers, \
                 energy {e1} exact, mass drift {drift:.3e} ({:.1e} of the level-1 volume)",
                run.table.node.len(),
                if gpu { " and GPU" } else { "" },
                drift / level1_cells
            );
            assert!(drift < 1e-10, "{name}: mass drift {drift:e}");
        }
    }
}

/// The two-level pool of W4b with the sphere of [`sa_sim`] on level 1 and the Spalart-Allmaras
/// model on both levels (`sa_scale` 1 and 2): every cell from the pulse, `nu~` a smooth field
/// in the stored units, the wall distance that to the sphere in cells of the level (the table's
/// in the cells of the box), every table node at its cell's values. With `sst` the k-omega SST
/// model in its place ([`sst_sim`]): `k` and `omega` a log layer about the sphere with the same
/// wave, `omega` in the stored units (those of level 0), `S F2` zero.
fn w4b_run_sa<E: Dev>(ex: E, aa: bool, int: bool, sst: bool) -> Run<E> {
    let sim = if sst { sst_sim(W4B_BOX, [AxisKind::Open; 3]) } else { sa_sim(W4B_BOX, [AxisKind::Open; 3]) };
    let mut params = w4b_params(&sim, 1, int);
    let far = 3.0 * params[0].nu;
    let nu1 = params[1].nu;
    for (l, p) in params.iter_mut().enumerate() {
        p.sa = if sst { comp::SA_SST } else { comp::SA_RANS };
        p.sa_scale = (1u64 << l) as f64;
        p.sa_far = far;
        if sst {
            // the stream of the walls' level (1) at the scale of the level: a rate of level 0 is
            // twice that of level 1
            let s = 0.5 * (1u64 << l) as f64;
            (p.sst_k, p.sst_omega, p.sst_cd) = (SST_STREAM.k, SST_STREAM.omega / s, SST_STREAM.cd_min / (s * s));
        }
    }
    let init = pulse([24.0; 3]);
    // the sphere in level-1 cells of the mesh
    let c = 0.5 * W4B_BOX as f64 + 0.137;
    let ball: [f64; 3] = std::array::from_fn(|a| W4B_LO[a] as f64 + [c, c - 0.21, c + 0.09][a]);
    let tau = std::f64::consts::TAU;
    let pre = prepare(ex, &w4b_topo(), &params, 1, aa, &sim, 1, W4B_LO, |s, t, host| {
        fill(s, &params, &init, host);
        host.comp.enable_sa();
        if sst {
            host.comp.enable_sst();
        }
        for (l, slot, key) in patches_of(s) {
            let h = (1u64 << l) as f64;
            for c in 0..CELLS {
                let x = centre(key, c);
                let d1 = sphere_distance(x.map(|v| 2.0 * v), ball);
                let wave = (tau * x[0] / 24.0).sin() * (tau * x[1] / 24.0).cos();
                let i = slot * CELLS + c;
                host.comp.dist[i] = (0.5 * h * d1) as f32;
                if sst {
                    let [k, w] = sst_start(nu1, d1);
                    host.comp.nt[i] = k * (1.0 + 0.3 * wave);
                    host.comp.sst[(2 * slot + comp::SST_OMEGA) * CELLS + c] = 2.0 * w * (1.0 - 0.2 * wave);
                    host.comp.sst[(2 * slot + comp::SST_SF) * CELLS + c] = 0.0;
                } else {
                    host.comp.nt[i] = far * (0.2 + 0.15 * d1.min(8.0)) * (1.0 + 0.3 * wave);
                }
            }
        }
        let d = sim.wall_sim().sa_distances();
        for (b, &x) in t.storage.iter().enumerate() {
            if x >= 0 {
                host.comp.dist[x as usize] = d[b] as f32;
            }
        }
    });
    let host = E::host(&pre.f);
    let (mut nf, mut na, mut nn) = (Vec::new(), Vec::new(), Vec::new());
    let mut two = [Vec::new(), Vec::new()];
    for &x in &pre.node_cell {
        let (slot, c) = (x / CELLS, x % CELLS);
        nf.extend((0..Q).map(|q| f64::from_bits(host.f[0][(slot * Q + q) * CELLS + c])));
        na.push(host.comp.a[x]);
        nn.push(host.comp.nt[x]);
        if sst {
            for (j, v) in two.iter_mut().enumerate() {
                v.push(host.comp.sst[(2 * slot + j) * CELLS + c]);
            }
        }
    }
    let ne = vec![ENERGY_NONE; pre.node_cell.len()];
    let mut run = attach(pre, (nf, ne, na));
    run.set_node_nt(&nn);
    run.set_node_sst(&two);
    run
}

fn w4b_steps_sa<E: Dev>(ex: E, aa: bool, int: bool, sst: bool, steps: usize) -> (Run<E>, Vec<Record>) {
    let mut run = w4b_run_sa(ex, aa, int, sst);
    let mut out = Vec::new();
    for _ in 0..steps {
        run.step();
        out.push(record(&mut run));
    }
    assert_eq!(run.ms.range_record(&mut run.ex, &mut run.f).unwrap(), 0, "the model on two levels: range record");
    (run, out)
}

/// W4b with the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.4, 9.9 K6): two levels, the
/// walls on level 1 (`sa_scale` 2) in a box that is a part of the level, whose table counts the
/// level's cells outside the box as full cells: CPU with 1 and 5 threads and the GPU give the
/// same bits in every slot and table node, `nu~` among them, and AA those of two buffers in
/// the real cells and table nodes. The same with the k-omega SST model (14.8), whose `omega`,
/// `S F2` and copies of the step are among the values.
#[test]
fn two_levels_with_the_model_agree() {
    for sst in [false, true] {
        two_levels_with_a_model(sst);
    }
}

fn two_levels_with_a_model(sst: bool) {
    const STEPS: usize = 4;
    let gpu = gpu_ok();
    let model = if sst { "k-omega SST" } else { "Spalart-Allmaras" };
    for int in [true, false] {
        let name = format!("sphere s = 2, {model}, {}", arith_name(int));
        let (run, serial) = w4b_steps_sa(CpuTree::new(1, 1, Split::serial()).unwrap(), false, int, sst, STEPS);
        let (_, r) = w4b_steps_sa(CpuTree::new(1, 1, Split { threads: 5, grain: 1 }).unwrap(), false, int, sst, STEPS);
        for (k, (x, y)) in serial.iter().zip(&r).enumerate() {
            let what = format!("{name}: CPU 5 threads, step {}", k + 1);
            assert_eq!(x.parity, y.parity);
            same_all(&x.host, &y.host, &what);
            same_nodes(&x.nodes, &y.nodes, &what);
        }
        if gpu {
            let (_, r) = w4b_steps_sa(GpuTree::new(0, 1, 1).unwrap(), false, int, sst, STEPS);
            for (k, (x, y)) in serial.iter().zip(&r).enumerate() {
                let what = format!("{name}: GPU, step {}", k + 1);
                same_all(&x.host, &y.host, &what);
                same_nodes(&x.nodes, &y.nodes, &what);
            }
        }
        let mut aa_runs = vec![("CPU", w4b_steps_sa(CpuTree::new(1, 1, Split::serial()).unwrap(), true, int, sst, STEPS).1)];
        if gpu {
            aa_runs.push(("GPU", w4b_steps_sa(GpuTree::new(0, 1, 1).unwrap(), true, int, sst, STEPS).1));
        }
        for (dev, r) in &aa_runs {
            for (k, (x, y)) in serial.iter().zip(r).enumerate() {
                let what = format!("{name}: AA {dev}, step {}", k + 1);
                same_real_aa(&run.s, &x.host, &x.parity, &y.host, &y.parity, &what);
                same_nodes(&x.nodes, &y.nodes, &what);
            }
        }
        // the comparison is not empty: nu~ is finite and moves in most cells of the wall level
        let (first, last) = (&serial[0].host.comp.nt, &serial[STEPS - 1].host.comp.nt);
        assert!(last.iter().all(|v| v.is_finite() && *v >= 0.0), "{name}: nu~ not finite");
        let wall_slots = real_slots(&run.s, 1);
        let moved: usize = wall_slots
            .iter()
            .map(|&slot| (slot * CELLS..(slot + 1) * CELLS).filter(|&i| first[i].to_bits() != last[i].to_bits()).count())
            .sum();
        assert!(2 * moved > wall_slots.len() * CELLS, "{name}: nu~ moved in {moved} cells of level 1");
        println!(
            "{name}: {} table nodes, {STEPS} steps: CPU 1/5{} same bits, AA = two buffers; nu~ moved in {moved} of {} cells of level 1",
            run.table.node.len(),
            if gpu { " and GPU" } else { "" },
            wall_slots.len() * CELLS
        );
    }
}

// ------------------------------------------------------------------ W4c

const L_MAX: u8 = 2;

const OPTS: DecideOptions = DecideOptions {
    max_level: L_MAX,
    min_level: 1,
    buffer: 1,
    locked: true,
};

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn chance(&mut self, p: f64) -> bool {
        ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) < p
    }
}

/// Random requests on the real leaves (comp_step.rs's): `n_refine` refinement seeds and merge
/// requests with probability `p_merge`; every lock cleared.
fn request<E: TreeExec>(ex: &mut E, rng: &mut Rng, n_refine: usize, p_merge: f64) {
    let g = ex.hwm(Pool::Groups).unwrap();
    let mut n = ex.get_groups(0, g).unwrap();
    let mut real = Vec::new();
    for i in 0..n.state.len() {
        n.dec[i] = 0;
        n.lock[i] = 0;
        if n.state[i] == tree::REAL {
            real.push(i);
            if rng.chance(p_merge) {
                n.dec[i] |= tree::DEC_COK;
            }
        }
    }
    for _ in 0..n_refine.min(real.len()) {
        let i = real[(rng.next_u64() % real.len() as u64) as usize];
        n.dec[i] |= tree::DEC_SEED;
    }
    ex.put_groups(&n, 0).unwrap();
}

/// After level-0 step k + 1, a regrid with random requests (refinement seeds, merge
/// probability) or none; regrids after even steps only, as AA needs (C-D16).
type Plan = Option<(usize, f64)>;
const PLAN: [Plan; 6] = [None, Some((3, 0.0)), None, Some((2, 1.0)), None, Some((2, 0.4))];

struct Regrid {
    before: (f64, Option<i128>),
    after: (f64, Option<i128>),
    moved: Moved,
    levels: usize,
}

struct Chain<E: Dev> {
    run: Run<E>,
    regrids: Vec<Regrid>,
    steps: Vec<(f64, Option<i128>)>,
}

/// A chain of W4b's mesh and body `b` (finest level L_MAX) with the wall patches locked.
fn chain<E: Dev>(ex: E, b: Body, aa: bool, int: bool, seed: u64) -> Chain<E> {
    let mut run = w4b_run(ex, b, aa, int, L_MAX as usize);
    let tbox = forest_of(&w4b_topo()).tbox;
    let guarded = run.walls.guarded_slots();
    let mut rng = Rng(seed);
    let mut regrids = Vec::new();
    let mut steps = Vec::new();
    for p in PLAN {
        run.step();
        steps.push(totals(&mut run));
        let Some((n_refine, p_merge)) = p else { continue };
        run.walls.regrid_begin(&run.ms).unwrap();
        run.ms.regrid_begin(&mut run.ex, &mut run.f).unwrap();
        let before = totals(&mut run);
        request(&mut run.ex, &mut rng, n_refine, p_merge);
        run.walls.lock_band(&mut run.ex).unwrap();
        decide(&mut run.ex, &run.s.derived, &OPTS).unwrap();
        run.ex.save_rows().unwrap();
        restructure(&mut run.ex).unwrap();
        let d2 = derive(&mut run.ex, &tbox).unwrap();
        let moved = run.ms.regrid_move(&mut run.ex, &mut run.f, &d2, true).unwrap();
        finish(&mut run.ex).unwrap();
        run.ms.regrid_end(&mut run.ex, &mut run.f, &d2).unwrap();
        run.walls.regrid_end(&mut run.ex, &mut run.f, &run.ms).unwrap();
        run.s = snapshot(&mut run.ex, &d2).unwrap();
        assert_eq!(run.walls.guarded_slots(), guarded, "the wall patches and their neighbours keep their slots");
        let after = totals(&mut run);
        regrids.push(Regrid { before, after, moved, levels: d2.n_levels() });
    }
    assert_eq!(run.ms.range_record(&mut run.ex, &mut run.f).unwrap(), 0, "{}: range record", b.name);
    Chain { run, regrids, steps }
}

/// W4c: chains of random refinements and merges with the wall patches locked, on the integer
/// path and in fp64: the walls keep their slots, the total energy stays exact through steps and
/// regrids, the mass to rounding; the CPU with 5 threads and the GPU give the same bits, AA
/// those of two buffers.
#[test]
fn regrid_chains_keep_the_walls() {
    let gpu = gpu_ok();
    for int in [true, false] {
        for (k, b) in BODIES.into_iter().enumerate() {
            let name = format!("{}, {}", b.name, arith_name(int));
            let seed = 41 + 7 * k as u64;
            let mut base = chain(CpuTree::new(1, 1, Split::serial()).unwrap(), b, false, int, seed);
            let e = base.steps[0].1.expect("energy after a step");
            let m = base.steps[0].0;
            for (i, t) in base.steps.iter().enumerate() {
                assert_eq!(t.1, Some(e), "{name}: total energy after step {}", i + 1);
                assert!((t.0 - m).abs() < 1e-10, "{name}: mass after step {}: {:e}", i + 1, t.0 - m);
            }
            let mut moved = 0;
            for (i, r) in base.regrids.iter().enumerate() {
                assert_eq!(r.before.1, r.after.1, "{name}: regrid {i}: total energy");
                assert!((r.before.0 - r.after.0).abs() < 1e-10, "{name}: regrid {i}: mass {:e}", r.after.0 - r.before.0);
                moved += r.moved.patches;
            }
            assert!(moved > 0, "{name}: the chain moved nothing");
            let host = base.run.host();
            let nodes = base.run.nodes();
            let five = {
                let mut c = chain(CpuTree::new(1, 1, Split { threads: 5, grain: 1 }).unwrap(), b, false, int, seed);
                same_all(&host, &c.run.host(), &format!("{name}: chain, CPU 5 threads"));
                same_nodes(&nodes, &c.run.nodes(), &format!("{name}: chain, CPU 5 threads"));
                c.regrids.len()
            };
            assert_eq!(five, base.regrids.len());
            if gpu {
                let mut c = chain(GpuTree::new(0, 1, 1).unwrap(), b, false, int, seed);
                same_all(&host, &c.run.host(), &format!("{name}: chain, GPU"));
                same_nodes(&nodes, &c.run.nodes(), &format!("{name}: chain, GPU"));
            }
            let mut c = chain(CpuTree::new(1, 1, Split::serial()).unwrap(), b, true, int, seed);
            let pa = base.run.parities();
            same_real_aa(&base.run.s, &host, &pa, &c.run.host(), &c.run.parities(), &format!("{name}: chain, AA"));
            same_nodes(&nodes, &c.run.nodes(), &format!("{name}: chain, AA"));
            let summary: Vec<String> = base
                .regrids
                .iter()
                .map(|r| format!("{} moved / {} levels", r.moved.patches, r.levels))
                .collect();
            println!(
                "{name}: {} regrids ({}), walls in place, energy {e} exact, CPU 5 threads{} same bits, AA = two buffers",
                base.regrids.len(),
                summary.join(", "),
                if gpu { " and GPU" } else { "" }
            );
        }
    }
}

// ------------------------------------------------------------------ W4d

fn refused<T>(r: Result<T, KernelError>, what: &str, needle: &str) {
    match r {
        Ok(_) => panic!("{what}: accepted"),
        Err(e) => {
            let msg = e.to_string();
            assert!(msg.contains(needle), "{what}: refused for another reason: {msg}");
            println!("{what}: refused ({msg})");
        }
    }
}

/// W4d: several devices, a wall patch next to a patch that is not real on its level (C-D24),
/// walls made or a regrid begun at parity 1, a step during a regrid.
#[test]
fn refusals() {
    let b = BODIES[0];
    let sim = started(b, [0.0; 3]);
    let prm = kernel_params(sim.params(), [0.0; 3]);
    let topo = Topology::uniform(Domain::new([4, 4, 4], [true; 3]).unwrap()).unwrap();
    let cpu = || CpuTree::new(1, 1, Split::serial()).unwrap();
    let blank = |_: &Snapshot, _: &KernelTable, _: &mut CompStepFields| {};

    // several devices
    let mut pre = prepare(cpu(), &topo, &[prm], 0, false, &sim, 0, [0; 3], blank);
    let cuts = Cuts::new(2, vec![vec![32]]).unwrap();
    pre.ex.set_placement(Placement { device: 0, cuts, old: None }).unwrap();
    refused(pre.walls(None), "two devices", "one device");

    // a wall patch on the edge of level 1 of W4b: a neighbour is a ghost
    let wsim = body_sim(b, W4B_BOX, [AxisKind::Open; 3]);
    let params = w4b_params(&wsim, 1, false);
    let init = pulse([24.0; 3]);
    let mut pre = prepare(cpu(), &w4b_topo(), &params, 1, false, &wsim, 1, W4B_LO, |s, _, host| fill(s, &params, &init, host));
    let edge = pool_cell(&real_slot_map(&pre.s), 1, [8, 8, 8]).unwrap() / CELLS;
    let mut mask = pre.comp.mask.clone();
    mask[edge] |= 1;
    refused(pre.walls(Some(&mask)), "wall patch next to a ghost", "C-D24");

    // walls made at parity 1
    let mut pre = prepare(cpu(), &topo, &[prm], 0, false, &sim, 0, [0; 3], |_, t, host| fill_from_sim(&sim, t, host, Storage::Fp64));
    pre.ms.step(&mut pre.ex, &mut pre.f).unwrap();
    refused(pre.walls(None), "walls at parity 1", "parity 1");

    // a regrid begun at parity 1 (level 0 after an odd step), a step during a regrid
    let mut run = w4a_run(cpu(), &sim, &prm, false);
    run.step();
    refused(run.walls.regrid_begin(&run.ms), "regrid at parity 1", "parity 1");
    run.step();
    run.walls.regrid_begin(&run.ms).unwrap();
    refused(run.ms.step_walls(&mut run.ex, &mut run.f, &mut run.walls), "step during a regrid", "regrid is open");
}

// ------------------------------------------------------------------ O4 (amr_pool.md 14.23)

/// Level-0 patches 10^3 with the boundary patches of an open box (32^3 level-0 cells), level 1
/// over level-0 patches [3, 7)^3: level-1 cells [24, 56)^3, clear of the boundary, edge and
/// band patches and their neighbours (C-D29).
fn o4_topo() -> Topology {
    nested_in([10; 3], [false; 3], &[([3; 3], [7; 3])])
}

/// The box of wall nodes: level-1 cells [28, 52)^3, the sphere in its middle.
const O4_LO: [i64; 3] = [28; 3];

const O4_FLOW: [f64; 3] = [0.05, 0.0, 0.0];

/// A farfield on every face, a matched layer in front of x+.
fn o4_faces() -> [OpenFace; 6] {
    [OpenFace::farfield(1.0, O4_FLOW, 1.0); 6]
}

fn o4_matched() -> Vec<Layer> {
    vec![Layer { face: 1, thickness: 4.0, sigma_max: 0.1 }]
}

fn o4_op() -> OpenParams {
    let mut op = OpenParams::new(o4_faces());
    op.absorb_target = target(1.0, O4_FLOW, 1.0);
    op.match_target = target(1.0, O4_FLOW, 1.0);
    op
}

/// `prepare` on the mesh of O4 with its open boundaries, made before the step (C-D28).
fn prepare_open<E: Dev + CompOpenExec>(
    mut ex: E,
    params: &[CompParams],
    aa: bool,
    sim: &CompWallSim,
    cells: impl FnOnce(&Snapshot, &KernelTable, &mut CompStepFields),
) -> (Pre<E>, CompOpen<E::CompOpen>) {
    let forest = forest_of(&o4_topo());
    load(&mut ex, &forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    let cap = ex.capacity(Pool::Slots).unwrap() as usize;
    let map = real_slot_map(&s);
    let at = |c: [i64; 3]| pool_cell(&map, 1, [0, 1, 2].map(|a| O4_LO[a] + c[a]));
    let (mut table, mut comp) = sim.kernel_table(|c| at(c).map_or(-1, |x| x as i64)).expect("kernel table");
    table.n_patches = cap;
    comp.mask.resize(cap, 0);
    let geo = sim.wall_sim().geometry();
    let node_cell = table.node.iter().map(|&b| at(geo.nodes[b as usize].cell).expect("node cell")).collect();
    let mut host = if aa { CompStepFields::new_aa(cap as u64) } else { CompStepFields::new(cap as u64) };
    cells(&s, &table, &mut host);
    let mut f = ex.make(&host);
    let open = CompOpen::new(&mut ex, &mut f, &forest.tbox, &d, &o4_faces(), &[], &o4_matched(), &o4_op()).unwrap();
    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, params, (params.len() - 1) as u8).unwrap();
    ms.set_reflux(Reflux::MassMomentum);
    ms.restrict_all(&mut ex, &mut f).unwrap();
    (Pre { ex, f, ms, s, table, comp, node_cell, level: 1, aa }, open)
}

/// The run of O4 with body `b` on level 1: every cell from the pulse, every table node at its
/// cell's F and A, E none.
fn o4_run<E: Dev + CompOpenExec>(ex: E, b: Body, aa: bool) -> (Run<E>, CompOpen<E::CompOpen>) {
    let sim = body_sim(b, W4B_BOX, [AxisKind::Open; 3]);
    let params = w4b_params(&sim, 1, false);
    let init = pulse([40.0; 3]);
    let (pre, open) = prepare_open(ex, &params, aa, &sim, |s, _, host| fill(s, &params, &init, host));
    let host = E::host(&pre.f);
    let mut nf = Vec::new();
    let mut na = Vec::new();
    for &x in &pre.node_cell {
        let (slot, c) = (x / CELLS, x % CELLS);
        nf.extend((0..Q).map(|q| f64::from_bits(host.f[0][(slot * Q + q) * CELLS + c])));
        na.push(host.comp.a[x]);
    }
    let ne = vec![ENERGY_NONE; pre.node_cell.len()];
    (attach(pre, (nf, ne, na)), open)
}

/// The counters' mass (level-0 cell volumes) and energy (units of level-0 E), faces and layers.
fn counted(c: &Counters) -> (f64, i128) {
    let mut m = Sum::default();
    let mut e = c.absorbed.energy;
    m.add(c.absorbed.mass.value());
    for t in &c.faces {
        m.add(t.mass.value());
        e += t.energy;
    }
    (m.value(), e)
}

struct OpenRecord {
    rec: Record,
    snap: OpenSnapshot,
    counted: (f64, i128),
}

fn o4_steps<E: Dev + CompOpenExec>(ex: E, b: Body, aa: bool, steps: usize) -> (Run<E>, Vec<OpenRecord>) {
    let (mut run, mut open) = o4_run(ex, b, aa);
    let mut out = Vec::new();
    for _ in 0..steps {
        let hooks: &mut [&mut dyn CompHook<E>] = &mut [&mut open as &mut dyn CompHook<E>, &mut run.walls as &mut dyn CompHook<E>];
        run.ms.step_hooks(&mut run.ex, &mut run.f, hooks).unwrap();
        let rec = record(&mut run);
        let snap = open.snapshot(&mut run.ex, &mut run.f).unwrap();
        let counted = counted(&open.counters(&mut run.ex, &mut run.f).unwrap());
        out.push(OpenRecord { rec, snap, counted });
    }
    (run, out)
}

fn same_open(a: &OpenSnapshot, b: &OpenSnapshot, what: &str) {
    same_f64(&a.integral, &b.integral, &format!("{what}: matched integrals"));
    same_f64(&a.edge_tally, &b.edge_tally, &format!("{what}: edge counters"));
    same_f64(&a.band_tally, &b.band_tally, &format!("{what}: band counters"));
    assert!(a.edge_energy == b.edge_energy, "{what}: edge energy counters");
    assert!(a.band_energy == b.band_energy, "{what}: band energy counters");
}

/// O4: the walls of a sphere on level 1 with the open boundaries of a farfield box (a matched
/// layer in front of x+) around the mesh: CPU 1 and 5 threads and GPU give the same bits in
/// every slot, table node and open state, AA those of two buffers; the total energy (cells
/// and table nodes) changes by N_0 times the energy counters exactly, the mass by the mass
/// counters to rounding.
#[test]
fn walls_with_open_boundaries() {
    const STEPS: usize = 4;
    let gpu = gpu_ok();
    for b in BODIES {
        let (run, serial) = o4_steps(CpuTree::new(1, 1, Split::serial()).unwrap(), b, false, STEPS);
        let mut others = vec![("CPU 5 threads", o4_steps(CpuTree::new(1, 1, Split { threads: 5, grain: 1 }).unwrap(), b, false, STEPS).1)];
        if gpu {
            others.push(("GPU", o4_steps(GpuTree::new(0, 1, 1).unwrap(), b, false, STEPS).1));
        }
        for (dev, r) in &others {
            for (k, (x, y)) in serial.iter().zip(r).enumerate() {
                let what = format!("{}: {dev}, step {}", b.name, k + 1);
                assert_eq!(x.rec.parity, y.rec.parity);
                same_all(&x.rec.host, &y.rec.host, &what);
                same_nodes(&x.rec.nodes, &y.rec.nodes, &what);
                same_open(&x.snap, &y.snap, &what);
            }
        }
        let mut aa_runs = vec![("CPU", o4_steps(CpuTree::new(1, 1, Split::serial()).unwrap(), b, true, STEPS).1)];
        if gpu {
            aa_runs.push(("GPU", o4_steps(GpuTree::new(0, 1, 1).unwrap(), b, true, STEPS).1));
        }
        for (dev, r) in &aa_runs {
            for (k, (x, y)) in serial.iter().zip(r).enumerate() {
                let what = format!("{}: AA {dev}, step {}", b.name, k + 1);
                same_real_aa(&run.s, &x.rec.host, &x.rec.parity, &y.rec.host, &y.rec.parity, &what);
                same_nodes(&x.rec.nodes, &y.rec.nodes, &what);
                same_open(&x.snap, &y.snap, &what);
                assert_eq!(x.rec.totals.1, y.rec.totals.1, "{what}: total energy");
            }
        }
        let n0 = level::energy_subunits(run.ms.finest() as u32) as i128;
        let (m1, e1) = (serial[0].rec.totals.0, serial[0].rec.totals.1.expect("energy after a step"));
        let (cm1, ce1) = serial[0].counted;
        let mut drift = 0f64;
        for (k, x) in serial.iter().enumerate() {
            let e = x.rec.totals.1.expect("energy after a step");
            assert_eq!(e - e1, n0 * (x.counted.1 - ce1), "{}: energy balance after step {}", b.name, k + 1);
            drift = drift.max(((x.rec.totals.0 - m1) - (x.counted.0 - cm1)).abs());
        }
        let change = serial.last().unwrap().rec.totals.1.unwrap() - e1;
        println!(
            "{}: {} table nodes, {STEPS} steps with a farfield box: CPU 1/5{} same bits, AA = two buffers, \
             energy change {change} = N_0 x counters exactly, mass balance to {drift:.3e}",
            b.name,
            run.table.node.len(),
            if gpu { " and GPU" } else { "" },
        );
        assert!(change != 0, "{}: no energy crossed the faces", b.name);
        assert!(drift < 1e-10, "{}: mass balance {drift:e}", b.name);
    }
}
