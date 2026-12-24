//! The wall stages of the compressible kernels on several devices (`docs/spec/wall_kernel.md`
//! 8.11, `docs/spec/amr_pool.md` 14.29, test W5d). Each device runs the stages on its part of
//! the table (`CompWallSim::kernel_table_split`: its own table nodes and ring cells, and again
//! those of other devices its own read within a step), and after every step the owners send F,
//! A and E of those to the devices that hold them again (`CompWallDevice`). One device through
//! the device driver, two CPUs, a GPU and a CPU, three CPUs with uneven cuts and four CPUs give
//! the bits of one device stepping with `step_walls` in every cell and table node they own, and
//! its range record, on the integer path and fp64 (AA). With the Spalart-Allmaras model
//! (`docs/spec/turbulence.md` 9.4) each device steps `nu~` of its own cells only and the wall
//! exchange carries it: the devices still give the bits of one, `nu~` among the values.
//!
//! Bodies: a sphere of radius 4.3 with bounce-back (s = 1) and with wall elements and WALE
//! (s = 2) in a periodic 32^3 box, as in `comp_walls.rs` (16^3 there).

use std::collections::HashMap;

use lbm_comp::{CompParams as RefParams, DefectScheme, EnergyScheme, ViscLaw};
use lbm_geom::{GridFrame, Surface, SurfaceOptions, TriMesh, shapes, vec3};
use lbm_kernels::comp::{self, CompParams, flag};
use lbm_kernels::pool_wall::PoolCpuCompWall;
use lbm_kernels::wall_comp::{
    LBM_WALL_COMP_BUF_A, LBM_WALL_COMP_BUF_E, LBM_WALL_COMP_BUF_F, LBM_WALL_COMP_BUF_M, LBM_WALL_COMP_BUF_NT,
    LbmWallCompTable,
};
use lbm_kernels::wall_ffi::LbmWallTable;
use lbm_kernels::{Storage, cell};
use lbm_mesh::{Domain, PatchKey, Topology};
use lbm_pool::comp_devices::{self, CompDevice, CompLinks, CompStepDevice};
use lbm_pool::comp_step::{CompMultiStep, CompStepFields, GpuCompStepFields, M_ROWS};
use lbm_pool::comp_wall::{CompWallDevice, CompWallExec, CompWallPartExec, CompWalls, WallPart, WallRows, WallTiers};
use lbm_pool::multi::{Cuts, NEED_OWN, Placement};
use lbm_pool::step::Reflux;
use lbm_pool::tree::{Derived, Forest, Pool, Snapshot, TreeBox, TreeExec, derive, load, snapshot};
use lbm_pool::{CpuTree, GpuTree, Split};
use lbm_wall::sim::comp::{CompKernelTable, TablePart, wall_exchange};
use lbm_wall::{
    AxisKind, CompWallSim, Face, KernelTable, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallGeometry,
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

/// The periodic `n`^3 case with a smooth non-uniform start and four steps behind it (W4a's at
/// `n` = 16).
fn started(b: Body, n: usize, accel: [f64; 3]) -> CompWallSim {
    warmed(body_sim(b, n, [AxisKind::Periodic; 3]), n, accel)
}

/// [`started`] for the sphere with wall elements and the Spalart-Allmaras model (no shielding,
/// the solved wall condition; `docs/spec/turbulence.md` 4.1). The model's distance is that to
/// the sphere (not to its copies beyond the periodic faces: the bits do not need the true
/// distance); `nu~` starts away from what the model would settle at.
fn started_sa(n: usize, accel: [f64; 3]) -> CompWallSim {
    let c = 0.5 * n as f64 + 0.137;
    let centre = [c, c - 0.21, c + 0.09];
    let mesh = shapes::icosphere(vec3(centre[0], centre[1], centre[2]), 4.3, 4);
    let par = ref_params(0.0);
    let mut sim = WallSim::new(geometry(&mesh, [n; 3], 2, [AxisKind::Periodic; 3]), par.base, [[Face::Periodic; 2]; 3], wall_model());
    sim.set_wall_model_variant(WallModelVariant::SURFEL);
    let dist = move |x: [f64; 3]| {
        let r = (0..3).map(|a| (x[a] - centre[a]).powi(2)).sum::<f64>().sqrt();
        (r - 4.3).abs().max(0.25)
    };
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
    warmed(CompWallSim::new(sim, par), n, accel)
}

/// `prm` with the Spalart-Allmaras model of a one-level run (`docs/spec/turbulence.md` 9.1).
fn with_model(mut prm: CompParams) -> CompParams {
    prm.sa = comp::SA_RANS;
    prm.sa_scale = 1.0;
    prm.sa_far = 3.0 * prm.nu;
    prm
}

/// `comp` (periodic `n`^3) with a smooth non-uniform start and four steps behind it.
fn warmed(mut comp: CompWallSim, n: usize, accel: [f64; 3]) -> CompWallSim {
    comp.set_force(lbm_kernels::force::Force::uniform(accel));
    let tau = std::f64::consts::TAU;
    let nf = n as f64;
    comp.set_state(|x| {
        let (sx, sy, cz) = ((tau * x[0] / nf).sin(), (tau * x[1] / nf).sin(), (tau * x[2] / nf).cos());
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

// ------------------------------------------------------------------ the pool's cells

/// Level-0 cells of the box (periodic, `N`^3).
const N: usize = 32;
const STEPS: usize = 24;
const PATCH: i64 = 4;

/// The slot and the need bits of every level-0 patch a device holds, by Morton code.
fn held(s: &Snapshot) -> HashMap<u64, (usize, u8)> {
    let r = s.derived.ranges[0];
    (r[0]..r[1])
        .filter(|&k| s.patch_slots[k as usize] != u64::MAX)
        .map(|k| {
            let node = s.patches[k as usize] as usize;
            (s.nodes.key[node], (s.patch_slots[k as usize] as usize, s.nodes.need[node]))
        })
        .collect()
}

/// The patch key and the cell in the patch of box cell `x` (periodic).
fn patch_of(x: [i64; 3]) -> (u64, usize) {
    let x = x.map(|v| v.rem_euclid(N as i64));
    let p = x.map(|v| (v / PATCH) as u32);
    let c = (x[0] % PATCH + PATCH * (x[1] % PATCH) + PATCH * PATCH * (x[2] % PATCH)) as usize;
    (PatchKey::new(0, p[0], p[1], p[2]).morton(), c)
}

/// `slot * 64 + cell` of box cell `x` on a device holding the patches of `map`.
fn cell_at(map: &HashMap<u64, (usize, u8)>, x: [i64; 3]) -> Option<usize> {
    let (key, c) = patch_of(x);
    map.get(&key).map(|&(slot, _)| slot * CELLS + c)
}

// ------------------------------------------------------------------ one device

/// One device stepping with `step_walls`.
struct Reference {
    ex: CpuTree,
    f: CompStepFields,
    ms: CompMultiStep,
    walls: CompWalls<PoolCpuCompWall>,
    s: Snapshot,
    /// The fields before the walls (no mask yet).
    host0: CompStepFields,
    nodes: (Vec<f64>, Vec<i64>, Vec<f64>),
    /// `nu~` of every table node at the start (empty without the Spalart-Allmaras model).
    nt: Vec<f64>,
}

fn reference(forest: &Forest, sim: &CompWallSim, prm: &CompParams) -> Reference {
    let st = storage_of(prm);
    let mut ex = CpuTree::new(forest.nodes.groups(), 1, Split::serial()).unwrap();
    load(&mut ex, forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    let cap = ex.capacity(Pool::Slots).unwrap() as usize;
    let map = held(&s);
    let (mut table, mut comp) = sim.kernel_table(|c| cell_at(&map, c).map_or(-1, |x| x as i64)).expect("kernel table");
    table.n_patches = cap;
    comp.mask.resize(cap, 0);
    let mut host = CompStepFields::new_aa(cap as u64);
    fill_from_sim(sim, &table, &mut host, st);
    let host0 = host.clone();
    let mut f = host;
    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, &[*prm], 0).unwrap();
    ms.set_reflux(Reflux::MassMomentum);
    ms.restrict_all(&mut ex, &mut f).unwrap();
    let ffi = ffi_table(&table);
    let cffi = ffi_comp_table(&table, &comp);
    // SAFETY: both tables borrow the arrays of `table` and `comp`, alive during the call.
    let mut walls =
        unsafe { CompWalls::new(&mut ex, &mut f, &ms, 0, &ffi, &cffi, &comp.mask, table.law.kappa, table.law.b) }.unwrap();
    let nodes = node_state_of_sim(&table, sim, st);
    walls.set(&mut ex, &mut f, &ms, LBM_WALL_COMP_BUF_F, &nodes.0).unwrap();
    walls.set_i64(&mut ex, &mut f, &ms, LBM_WALL_COMP_BUF_E, &nodes.1).unwrap();
    walls.set(&mut ex, &mut f, &ms, LBM_WALL_COMP_BUF_A, &nodes.2).unwrap();
    let mut nt = Vec::new();
    if prm.sa != 0 {
        let v = sim.wall_sim().nu_tilde();
        nt = table.node.iter().map(|&b| v[b as usize]).collect();
        walls.set(&mut ex, &mut f, &ms, LBM_WALL_COMP_BUF_NT, &nt).unwrap();
    }
    Reference { ex, f, ms, walls, s, host0, nodes, nt }
}

/// F, M, A, E and `nu~` of the table nodes.
type NodeBufs = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<i64>, Vec<f64>);

/// F, M, A, E and `nu~` (empty without the Spalart-Allmaras model) of every table node of
/// `walls`.
fn node_values<E: CompWallExec>(
    ex: &mut E,
    f: &mut E::CompStepFields,
    ms: &CompMultiStep,
    walls: &mut CompWalls<E::CompWall>,
) -> NodeBufs {
    (
        walls.get(ex, f, ms, LBM_WALL_COMP_BUF_F).unwrap(),
        walls.get(ex, f, ms, LBM_WALL_COMP_BUF_M).unwrap(),
        walls.get(ex, f, ms, LBM_WALL_COMP_BUF_A).unwrap(),
        walls.get_i64(ex, f, ms, LBM_WALL_COMP_BUF_E).unwrap(),
        if ms.sa() { walls.get(ex, f, ms, LBM_WALL_COMP_BUF_NT).unwrap() } else { Vec::new() },
    )
}

// ------------------------------------------------------------------ several devices

type Wd<E> = CompWallDevice<<E as CompWallExec>::CompWall>;

#[derive(Clone, Copy, Debug)]
enum Kind {
    Cpu(Split),
    Gpu,
}

enum Dev {
    Cpu(CompDevice<CpuTree, Wd<CpuTree>>),
    Gpu(CompDevice<GpuTree, Wd<GpuTree>>),
}

macro_rules! on {
    ($dev:expr, |$d:ident| $body:expr) => {
        match $dev {
            Dev::Cpu($d) => $body,
            Dev::Gpu($d) => $body,
        }
    };
}

impl Dev {
    fn as_dyn(&mut self) -> &mut dyn CompStepDevice {
        match self {
            Dev::Cpu(d) => d,
            Dev::Gpu(d) => d,
        }
    }

    fn host(&self) -> CompStepFields {
        match self {
            Dev::Cpu(d) => d.f.clone(),
            Dev::Gpu(d) => d.f.download().unwrap(),
        }
    }
}

fn dyns(devs: &mut [Dev]) -> Vec<&mut dyn CompStepDevice> {
    devs.iter_mut().map(|d| d.as_dyn()).collect()
}

/// A tree of the forest at `place`, its level structure and its snapshot.
fn loaded<E: TreeExec>(mut ex: E, forest: &Forest, place: Placement) -> (E, Derived, Snapshot) {
    ex.set_placement(place).unwrap();
    load(&mut ex, forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    (ex, d, s)
}

/// The fields of a device holding the patches of `s`: the rows of the patches it holds from
/// the fields of one device before the walls (`r`, `rs`).
fn device_host(rs: &Snapshot, r: &CompStepFields, s: &Snapshot, cap: usize) -> CompStepFields {
    let rmap = held(rs);
    let mut h = CompStepFields::new_aa(cap as u64);
    if r.comp.sa() {
        h.comp.enable_sa();
    }
    for (key, &(slot, _)) in &held(s) {
        let (sr, _) = rmap[key];
        let rows = |n: usize, s: usize| s * n * CELLS..(s + 1) * n * CELLS;
        if r.comp.sa() {
            h.comp.nt[rows(1, slot)].copy_from_slice(&r.comp.nt[rows(1, sr)]);
            h.comp.dist[rows(1, slot)].copy_from_slice(&r.comp.dist[rows(1, sr)]);
        }
        h.f[0][rows(Q, slot)].copy_from_slice(&r.f[0][rows(Q, sr)]);
        h.comp.m[rows(M_ROWS, slot)].copy_from_slice(&r.comp.m[rows(M_ROWS, sr)]);
        h.comp.a[rows(1, slot)].copy_from_slice(&r.comp.a[rows(1, sr)]);
        h.comp.e[rows(1, slot)].copy_from_slice(&r.comp.e[rows(1, sr)]);
        h.comp.r[rows(1, slot)].copy_from_slice(&r.comp.r[rows(1, sr)]);
        h.comp.flags[rows(1, slot)].copy_from_slice(&r.comp.flags[rows(1, sr)]);
        h.flux[rows(3, slot)].copy_from_slice(&r.flux[rows(3, sr)]);
    }
    h
}

/// The walls of device `d` on its tree: its part of the table, the rows of the wall exchange,
/// the step, the table nodes at the state of `nodes` and `nu~` of `nt` (the whole table's,
/// table order; `nt` empty without the Spalart-Allmaras model).
#[allow(clippy::too_many_arguments)]
fn make_dev<E: CompWallPartExec>(
    mut ex: E,
    d: &Derived,
    host: &CompStepFields,
    prm: &CompParams,
    part: &TablePart,
    wp: WallPart,
    nodes: &(Vec<f64>, Vec<i64>, Vec<f64>),
    nt: &[f64],
    upload: impl FnOnce(&CompStepFields) -> E::CompStepFields,
) -> CompDevice<E, Wd<E>> {
    let mut f = upload(host);
    let mut ms = CompMultiStep::new(&mut ex, &mut f, d, &[*prm], 0).unwrap();
    ms.set_reflux(Reflux::MassMomentum);
    let ffi = ffi_table(&part.table);
    let cffi = ffi_comp_table(&part.table, &part.comp);
    let law = part.table.law;
    // SAFETY: both tables borrow the arrays of `part`, alive during the call.
    let mut hook =
        unsafe { CompWallDevice::new(&mut ex, &mut f, &ms, 0, &ffi, &cffi, &part.comp.mask, law.kappa, law.b, wp) }.unwrap();
    let g: Vec<usize> = part.node_global.iter().map(|&i| i as usize).collect();
    let fv: Vec<f64> = g.iter().flat_map(|&i| nodes.0[i * Q..(i + 1) * Q].iter().copied()).collect();
    let ev: Vec<i64> = g.iter().map(|&i| nodes.1[i]).collect();
    let av: Vec<f64> = g.iter().map(|&i| nodes.2[i]).collect();
    let w = hook.walls();
    w.set(&mut ex, &mut f, &ms, LBM_WALL_COMP_BUF_F, &fv).unwrap();
    w.set_i64(&mut ex, &mut f, &ms, LBM_WALL_COMP_BUF_E, &ev).unwrap();
    w.set(&mut ex, &mut f, &ms, LBM_WALL_COMP_BUF_A, &av).unwrap();
    if !nt.is_empty() {
        let nv: Vec<f64> = g.iter().map(|&i| nt[i]).collect();
        w.set(&mut ex, &mut f, &ms, LBM_WALL_COMP_BUF_NT, &nv).unwrap();
    }
    CompDevice { ex, f, ms, hook }
}

enum Tree {
    Cpu(CpuTree),
    Gpu(GpuTree),
}

/// One device stepping with `step_walls` and devices of `kinds` stepping with the device
/// driver, cut by `cuts` (one device without).
struct Run {
    reference: Reference,
    devs: Vec<Dev>,
    links: CompLinks,
    snaps: Vec<Snapshot>,
    parts: Vec<TablePart>,
    pairs: usize,
}

fn start(sim: &CompWallSim, prm: &CompParams, kinds: &[Kind], cuts: Option<&Cuts>) -> Run {
    let topo = Topology::uniform(Domain::new([(N / 4) as u32; 3], [true; 3]).unwrap()).unwrap();
    let forest = forest_of(&topo);
    let reference = reference(&forest, sim, prm);
    let mut trees = Vec::new();
    let mut parts = Vec::new();
    let mut snaps = Vec::new();
    let mut derived = Vec::new();
    for (dn, &k) in kinds.iter().enumerate() {
        let place = match cuts {
            Some(c) => Placement::new(dn as u32, c.clone()).unwrap(),
            None => Placement::single(),
        };
        let (tree, d, s, cap) = match k {
            Kind::Cpu(split) => {
                let (ex, d, s) = loaded(CpuTree::new(forest.nodes.groups(), 1, split).unwrap(), &forest, place.clone());
                let cap = ex.capacity(Pool::Slots).unwrap() as usize;
                (Tree::Cpu(ex), d, s, cap)
            }
            Kind::Gpu => {
                let (ex, d, s) = loaded(GpuTree::new(0, forest.nodes.groups(), 1).unwrap(), &forest, place.clone());
                let cap = ex.capacity(Pool::Slots).unwrap() as usize;
                (Tree::Gpu(ex), d, s, cap)
            }
        };
        assert!(&d == reference.ms.derived(), "device {dn} derived another patch list");
        let map = held(&s);
        let me = dn as u32;
        let own = |x: [i64; 3]| place.cuts.owner(0, patch_of(x).0) == me;
        let mut part = sim
            .kernel_table_split(|x| cell_at(&map, x).map(|v| v as i64), own)
            .unwrap_or_else(|e| panic!("device {dn}: {e}"));
        part.table.n_patches = cap;
        part.comp.mask.resize(cap, 0);
        trees.push(tree);
        parts.push(part);
        snaps.push(s);
        derived.push(d);
    }
    let links = wall_exchange(&parts).unwrap();
    let pairs = links.len();
    let mut devs = Vec::new();
    for (dn, tree) in trees.into_iter().enumerate() {
        let me = dn as u32;
        let p = &parts[dn];
        let wp = WallPart {
            tiers: WallTiers { n_own: p.n_own, n_col: p.n_col, ring_own: p.ring_own, ring_col: p.ring_col },
            send: links
                .iter()
                .filter(|l| l.from == me)
                .map(|l| WallRows { peer: l.to, nodes: l.nodes, rows: l.send.clone() })
                .collect(),
            recv: links
                .iter()
                .filter(|l| l.to == me)
                .map(|l| WallRows { peer: l.from, nodes: l.nodes, rows: l.recv.clone() })
                .collect(),
            ..WallPart::default()
        };
        let cap = p.comp.mask.len();
        let host = device_host(&reference.s, &reference.host0, &snaps[dn], cap);
        let (n, nt) = (&reference.nodes, &reference.nt);
        devs.push(match tree {
            Tree::Cpu(ex) => Dev::Cpu(make_dev(ex, &derived[dn], &host, prm, p, wp, n, nt, |h| h.clone())),
            Tree::Gpu(ex) => Dev::Gpu(make_dev(ex, &derived[dn], &host, prm, p, wp, n, nt, |h| GpuCompStepFields::upload(0, h).unwrap())),
        });
    }
    let links_pool = comp_devices::links(&mut dyns(&mut devs)).unwrap();
    comp_devices::restrict_all(&mut dyns(&mut devs), &links_pool).unwrap();
    Run { reference, devs, links: links_pool, snaps, parts, pairs }
}

impl Run {
    fn step(&mut self) {
        let r = &mut self.reference;
        r.ms.step_walls(&mut r.ex, &mut r.f, &mut r.walls).unwrap();
        comp_devices::step(&mut dyns(&mut self.devs), &self.links).unwrap();
    }
}

// ------------------------------------------------------------------ comparisons

/// The element of the F buffer that holds f_q of cell `c` of slot `s` between steps (14.16):
/// with AA at parity 1 element `26 - q` of the cell at `-c_q`, None when that cell has no
/// patch on the device.
fn state_elem(nbr: &[i64], swapped: bool, s: usize, c: usize, q: usize) -> Option<usize> {
    if !swapped {
        return Some((s * Q + q) * CELLS + c);
    }
    let e = [(q % 3) as i32 - 1, ((q / 3) % 3) as i32 - 1, (q / 9) as i32 - 1];
    let x = (c & 3) as i32 - e[0];
    let y = ((c >> 2) & 3) as i32 - e[1];
    let z = (c >> 4) as i32 - e[2];
    let k = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    let p = nbr[s * Q + k as usize];
    if p < 0 {
        return None;
    }
    let cn = ((x & 3) + 4 * (y & 3) + 16 * (z & 3)) as usize;
    Some((p as usize * Q + (Q - 1 - q)) * CELLS + cn)
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Every device holds the bits of one device in the cells and the table nodes it owns, and
/// the range records joined are one device's. Returns the cells and the table nodes compared.
fn check(run: &mut Run, what: &str) -> (usize, usize) {
    let r = &mut run.reference;
    let rh = r.f.clone();
    let p = r.ms.parity(0);
    let swapped = p == 1;
    let rmap = held(&r.s);
    let (rf, rm, ra, re, rn) = node_values(&mut r.ex, &mut r.f, &r.ms, &mut r.walls);
    let n_nodes = ra.len();
    let mw = rm.len() / n_nodes.max(1);
    let mut owned_nodes = vec![0u32; n_nodes];
    let mut owned_patches: HashMap<u64, u32> = HashMap::new();
    let mut cells = 0;
    for (dn, dev) in run.devs.iter_mut().enumerate() {
        dev.as_dyn().sync().unwrap();
        let h = dev.host();
        let s = &run.snaps[dn];
        assert_eq!(on!(dev, |x| x.ms.parity(0)), p, "{what}: device {dn} parity");
        for (&key, &(sa, need)) in &held(s) {
            if need & NEED_OWN == 0 {
                continue;
            }
            *owned_patches.entry(key).or_default() += 1;
            let (sb, _) = rmap[&key];
            let tag = format!("{what}: device {dn}, patch {key:#x}");
            let rows = |n: usize, slot: usize| slot * n * CELLS..(slot + 1) * n * CELLS;
            assert!(h.comp.flags[rows(1, sa)] == rh.comp.flags[rows(1, sb)], "{tag}: flags");
            for c in 0..CELLS {
                // the cells with fluid outside the table nodes (regular and ring cells)
                if h.comp.flags[sa * CELLS + c] != 0 {
                    continue;
                }
                cells += 1;
                for q in 0..Q {
                    let (i, j) = (
                        state_elem(&s.nbr, swapped, sa, c, q).expect("own cell without its F"),
                        state_elem(&r.s.nbr, swapped, sb, c, q).expect("cell without its F"),
                    );
                    assert!(
                        h.f[0][i] == rh.f[0][j],
                        "{tag}: f[{q}] cell {c}: {:?} vs one device {:?}",
                        f64::from_bits(h.f[0][i]),
                        f64::from_bits(rh.f[0][j])
                    );
                }
                for k in 0..M_ROWS {
                    let (i, j) = ((sa * M_ROWS + k) * CELLS + c, (sb * M_ROWS + k) * CELLS + c);
                    assert!(
                        h.comp.m[i].to_bits() == rh.comp.m[j].to_bits(),
                        "{tag}: M[{k}] cell {c}: {} vs one device {}",
                        h.comp.m[i],
                        rh.comp.m[j]
                    );
                }
            }
            assert!(same_bits(&h.comp.a[rows(1, sa)], &rh.comp.a[rows(1, sb)]), "{tag}: A");
            assert!(h.comp.e[rows(1, sa)] == rh.comp.e[rows(1, sb)], "{tag}: E");
            assert!(h.comp.r[rows(1, sa)] == rh.comp.r[rows(1, sb)], "{tag}: r");
            assert!(h.flux[rows(3, sa)] == rh.flux[rows(3, sb)], "{tag}: face fluxes");
            if rh.comp.sa() {
                assert!(same_bits(&h.comp.nt[rows(1, sa)], &rh.comp.nt[rows(1, sb)]), "{tag}: nu~");
            }
        }
        // the table nodes the device owns
        let part = &run.parts[dn];
        let (df, dm, da, de, dnt) = on!(dev, |x| {
            let (ex, f, ms) = (&mut x.ex, &mut x.f, &x.ms);
            node_values(ex, f, ms, x.hook.walls())
        });
        for k in 0..part.n_own {
            let i = part.node_global[k] as usize;
            owned_nodes[i] += 1;
            let tag = format!("{what}: device {dn}, table node {i} (its {k})");
            assert!(same_bits(&df[k * Q..(k + 1) * Q], &rf[i * Q..(i + 1) * Q]), "{tag}: F");
            assert!(same_bits(&dm[k * mw..(k + 1) * mw], &rm[i * mw..(i + 1) * mw]), "{tag}: M");
            assert!(da[k].to_bits() == ra[i].to_bits(), "{tag}: A {} vs one device {}", da[k], ra[i]);
            assert!(de[k] == re[i], "{tag}: E {} vs one device {}", de[k], re[i]);
            if !rn.is_empty() {
                assert!(dnt[k].to_bits() == rn[i].to_bits(), "{tag}: nu~ {} vs one device {}", dnt[k], rn[i]);
            }
        }
    }
    assert_eq!(owned_patches.len(), rmap.len(), "{what}: owned patches");
    assert!(owned_patches.values().all(|&n| n == 1), "{what}: a patch with two owners");
    assert!(owned_nodes.iter().all(|&n| n == 1), "{what}: a table node with no owner or two");
    let r = &mut run.reference;
    let range = r.ms.range_record(&mut r.ex, &mut r.f).unwrap();
    assert_eq!(comp_devices::range_record(&mut dyns(&mut run.devs)).unwrap(), range, "{what}: range records");
    (cells, n_nodes)
}

// ------------------------------------------------------------------ W5d

/// Cuts of level 0 at the Morton codes `keys` (sorted) for `keys.len() + 1` devices.
fn cuts(keys: &[u64]) -> Cuts {
    Cuts::new(keys.len() as u32 + 1, vec![keys.to_vec()]).unwrap()
}

/// W5d (`wall_kernel.md` 8.11): a sphere with bounce-back and one with wall elements and
/// WALE in a periodic box, AA, on the integer path and fp64: one device through the device
/// driver, two CPUs, a GPU and a CPU, three CPUs with uneven cuts and four CPUs give the bits
/// of one device stepping with `step_walls` after every step, in every cell and table node
/// they own; so do the range records.
#[test]
fn several_devices_step_the_walls_like_one() {
    let gpu = gpu_ok();
    let accel = [1e-5, 0.0, 0.0];
    let mut runs = 0;
    for b in BODIES {
        let sim = started(b, N, accel);
        for int in [true, false] {
            let prm = arith(kernel_params(sim.params(), accel), int);
            let mut sets: Vec<(&str, Vec<Kind>, Option<Cuts>)> = vec![
                ("one device through the driver", vec![Kind::Cpu(Split::serial())], None),
                ("two CPUs", vec![Kind::Cpu(Split { threads: 5, grain: 1 }), Kind::Cpu(Split::serial())], Some(cuts(&[256]))),
                (
                    "three CPUs, uneven cuts",
                    vec![Kind::Cpu(Split::serial()), Kind::Cpu(Split { threads: 64, grain: 1 }), Kind::Cpu(Split { threads: 5, grain: 1 })],
                    Some(cuts(&[93, 301])),
                ),
                (
                    "four CPUs",
                    vec![
                        Kind::Cpu(Split::serial()),
                        Kind::Cpu(Split { threads: 64, grain: 1 }),
                        Kind::Cpu(Split { threads: 5, grain: 1 }),
                        Kind::Cpu(Split::serial()),
                    ],
                    Some(cuts(&[128, 256, 384])),
                ),
            ];
            if gpu {
                sets.insert(2, ("a GPU and a CPU", vec![Kind::Gpu, Kind::Cpu(Split { threads: 5, grain: 1 })], Some(cuts(&[256]))));
            }
            for (set, kinds, c) in &sets {
                let mut run = start(&sim, &prm, kinds, c.as_ref());
                let what = format!("{}, {}, {set}", b.name, arith_name(int));
                let mut seen = (0, 0);
                for k in 0..STEPS {
                    run.step();
                    seen = check(&mut run, &format!("{what}, step {}", k + 1));
                }
                let tiers: Vec<String> = run
                    .parts
                    .iter()
                    .map(|p| format!("{}/{}/{}", p.n_own, p.n_col, p.node_global.len()))
                    .collect();
                println!(
                    "{what}: {STEPS} steps, {} cells with fluid and {} table nodes like one device; table nodes own/col/all per device {}, {} exchange pairs",
                    seen.0,
                    seen.1,
                    tiers.join(" "),
                    run.pairs
                );
                runs += 1;
            }
        }
    }
    println!("W5d: {runs} runs");
}

/// W5d with the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.4, 9.9 K6): each device
/// steps `nu~` of its own table nodes and ring cells, has the masked cells their steps read,
/// collides the nodes of the wall function an own upwind node reads, and gets `nu~` of the
/// cells it repeats with the wall exchange. One device through the device driver, two CPUs, a
/// GPU and a CPU, three CPUs with uneven cuts and four CPUs give the bits of one device after
/// every step, `nu~` of every cell and table node among them, on the integer path and fp64.
#[test]
fn several_devices_step_the_walls_with_the_model_like_one() {
    let gpu = gpu_ok();
    let accel = [1e-5, 0.0, 0.0];
    let sim = started_sa(N, accel);
    let mut runs = 0;
    for int in [true, false] {
        let prm = arith(with_model(kernel_params(sim.params(), accel)), int);
        let mut sets: Vec<(&str, Vec<Kind>, Option<Cuts>)> = vec![
            ("one device through the driver", vec![Kind::Cpu(Split::serial())], None),
            ("two CPUs", vec![Kind::Cpu(Split { threads: 5, grain: 1 }), Kind::Cpu(Split::serial())], Some(cuts(&[256]))),
            (
                "three CPUs, uneven cuts",
                vec![Kind::Cpu(Split::serial()), Kind::Cpu(Split { threads: 64, grain: 1 }), Kind::Cpu(Split { threads: 5, grain: 1 })],
                Some(cuts(&[93, 301])),
            ),
            (
                "four CPUs",
                vec![
                    Kind::Cpu(Split::serial()),
                    Kind::Cpu(Split { threads: 64, grain: 1 }),
                    Kind::Cpu(Split { threads: 5, grain: 1 }),
                    Kind::Cpu(Split::serial()),
                ],
                Some(cuts(&[128, 256, 384])),
            ),
        ];
        if gpu {
            sets.insert(2, ("a GPU and a CPU", vec![Kind::Gpu, Kind::Cpu(Split { threads: 5, grain: 1 })], Some(cuts(&[256]))));
        }
        for (set, kinds, c) in &sets {
            let mut run = start(&sim, &prm, kinds, c.as_ref());
            let what = format!("sphere s = 2, Spalart-Allmaras, {}, {set}", arith_name(int));
            assert!(run.parts.iter().all(|p| p.comp.sa), "{what}: a part without the model");
            let before = run.reference.f.comp.nt.clone();
            let mut seen = (0, 0);
            for k in 0..STEPS {
                run.step();
                seen = check(&mut run, &format!("{what}, step {}", k + 1));
            }
            // the comparison is not empty: nu~ is finite and has moved in most cells
            let after = &run.reference.f.comp.nt;
            assert!(after.iter().all(|v| v.is_finite() && *v >= 0.0), "{what}: nu~ not finite");
            let moved = before.iter().zip(after).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert!(2 * moved > N * N * N, "{what}: nu~ moved in {moved} cells");
            let tiers: Vec<String> = run
                .parts
                .iter()
                .map(|p| format!("{}/{}/{}", p.n_own, p.n_col, p.node_global.len()))
                .collect();
            println!(
                "{what}: {STEPS} steps, {} cells with fluid and {} table nodes like one device, nu~ moved in {moved} cells; table nodes own/col/all per device {}, {} exchange pairs",
                seen.0,
                seen.1,
                tiers.join(" "),
                run.pairs
            );
            runs += 1;
        }
    }
    println!("W5d with the model: {runs} runs");
}
