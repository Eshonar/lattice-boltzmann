//! Wall stages of the compressible kernels (`docs/spec/wall_kernel.md` 8.9, step W4b): a
//! periodic compressible level whose regular cells run the compressible passes and whose wall
//! nodes and ring cells run the wall stages, against the reference `lbm_wall::CompWallSim`
//! stepping every node.
//!
//! From the same state, every step gives the reference's bits: the populations, the stored
//! total energy `V E` and the macroscopic values of every node, with two F buffers and with one
//! (AA). Bodies: an inclined channel (bounce-back, wall elements with and without WALE, moving
//! walls), a sphere and a wedge with split cells.
//!
//! The integer path (8.10): the same level with Fx64(60) slots and the integer passes. CPU and
//! GPU give the same bits, the result stays within rounding of the fp64 path, the ring cells
//! give the bits of the integer cell functions, and a wall value outside R5 is recorded.

use lbm_comp::{CompParams as RefParams, DefectScheme, EnergyScheme, ViscLaw};
use lbm_core::PATCH_CELLS;
use lbm_geom::airfoil::{extrude, signed_area};
use lbm_geom::{GridFrame, Surface, SurfaceOptions, TriMesh, shapes, vec3};
use lbm_kernels::Storage;
use lbm_kernels::comp::{self, CompLayout, CompLevel, GpuCompLevel, flag};
use lbm_kernels::force::{Force, ForceStep};
use lbm_kernels::wall_comp::*;
use lbm_kernels::wall_ffi::LbmWallTable;
use lbm_wall::sim::comp::CompKernelTable;
use lbm_wall::{
    AxisKind, CompWallSim, Face, KernelTable, SaOuter, SaWallNodes, SpalartAllmaras, Spalding,
    WallGeometry, WallModelVariant, WallRule, WallSim,
};
use std::io::Write;

const Q: usize = 27;
const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

// ---------------------------------------------------------------- geometries (W2's)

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
/// fluid width 3/4 of the period, lower wall at offset 0.3. Returns the tangent too.
fn channel(p: u32, q: u32, k: usize, u_wall: [f64; 3]) -> (WallGeometry, [f64; 3]) {
    let (mesh, n, t) = channel_mesh(p, q, k);
    (geometry(&mesh, n, 1, u_wall), t)
}

/// The walls of [`channel`], its box and its tangent.
fn channel_mesh(p: u32, q: u32, k: usize) -> (TriMesh, [usize; 3], [f64; 3]) {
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
    (mesh, n, [t[0], t[1], 0.0])
}

/// Sphere of radius `r` off the middle of a periodic cube of edge `n`, `s` sub-cells.
fn sphere(n: usize, r: f64, s: u32) -> WallGeometry {
    geometry(&sphere_mesh(n, r), [n, n, n], s, [0.0; 3])
}

fn sphere_mesh(n: usize, r: f64) -> TriMesh {
    let c = 0.5 * n as f64 + 0.137;
    shapes::icosphere(vec3(c, c - 0.21, c + 0.09), r, 4)
}

/// Thin wedge whose two faces fall into the same cell near the tip: split cells for `s = 4`.
fn wedge(s: u32) -> WallGeometry {
    geometry(&wedge_mesh(), WEDGE_BOX, s, [0.0; 3])
}

const WEDGE_BOX: [usize; 3] = [48, 24, 4];

fn wedge_mesh() -> TriMesh {
    let (tip, len, yc) = (32.0, 22.0, 12.3);
    let h = len * 6f64.to_radians().tan();
    let poly = [(tip - len, yc - h), (tip, yc), (tip - len, yc + h)];
    prism(&poly, -2.0, 6.0)
}

// ---------------------------------------------------------------- cases

fn wall_model() -> WallRule {
    WallRule::WallModel { law: Spalding::default(), y_min: 0.75 }
}

/// Air with the defaults of the proposal (sensor, schedule, characteristic defect, total
/// energy) and WALE constant `c_wale`.
fn ref_params(c_wale: f64) -> RefParams {
    let mut p = RefParams::air(0.02, 0.6);
    p.base.c_wale = c_wale;
    p
}

/// The compressible stepper on `geo` with a smooth non-uniform start and `warm` steps behind
/// it; `surfel` takes the wall elements (8.8), else the rule's nodes.
fn started(geo: WallGeometry, rule: WallRule, surfel: bool, c_wale: f64, accel: [f64; 3], warm: usize) -> CompWallSim {
    let par = ref_params(c_wale);
    let n = geo.n.map(|v| v as f64);
    let mut sim = WallSim::new(geo, par.base, FP, rule);
    if surfel {
        sim.set_wall_model_variant(WallModelVariant::SURFEL);
    }
    warmed(CompWallSim::new(sim, par), n, accel, warm)
}

/// `comp` with the body force `accel`, a smooth non-uniform start in the box `n` and `warm`
/// steps behind it.
fn warmed(mut comp: CompWallSim, n: [f64; 3], accel: [f64; 3], warm: usize) -> CompWallSim {
    comp.set_force(lbm_core::force::Force::uniform(accel));
    let tau = std::f64::consts::TAU;
    comp.set_state(|x| {
        let (sx, sy, cz) =
            ((tau * x[0] / n[0]).sin(), (tau * x[1] / n[1]).sin(), (tau * x[2] / n[2]).cos());
        (
            1.0 + 0.01 * sx * sy,
            [0.05 + 0.015 * sy, 0.015 * sx + 0.005 * cz, 0.008 * sx * sy],
            1.0 + 0.03 * sx * cz - 0.02 * sy,
        )
    });
    comp.run(warm);
    comp
}

struct Case {
    name: &'static str,
    sim: CompWallSim,
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let (geo, t) = channel(1, 2, 8, [0.0; 3]);
    let g = t.map(|x| 2e-5 * x);
    v.push(Case { name: "channel tan 1/2, bounce-back", sim: started(geo.clone(), WallRule::BounceBack, false, 0.0, g, 6) });
    v.push(Case { name: "channel tan 1/2, wall elements", sim: started(geo.clone(), wall_model(), true, 0.0, g, 6) });
    v.push(Case { name: "channel tan 1/2, wall elements, WALE", sim: started(geo, wall_model(), true, 0.5, g, 6) });
    let tw = [2.0 / 5f64.sqrt(), 1.0 / 5f64.sqrt()];
    let uw = [0.01 * tw[0], 0.01 * tw[1], 0.002];
    let (geo, t) = channel(1, 2, 8, uw);
    v.push(Case {
        name: "channel tan 1/2, moving walls, wall elements, WALE",
        sim: started(geo, wall_model(), true, 0.5, t.map(|x| 2e-5 * x), 6),
    });
    v.push(Case { name: "sphere s = 1, bounce-back", sim: started(sphere(16, 4.3, 1), WallRule::BounceBack, false, 0.0, [1e-5, 0.0, 0.0], 4) });
    v.push(Case { name: "sphere s = 2, wall elements, WALE", sim: started(sphere(16, 4.3, 2), wall_model(), true, 0.5, [1e-5, 0.0, 0.0], 4) });
    let geo = wedge(4);
    assert!(geo.split_cells > 0, "the wedge must have split cells");
    v.push(Case { name: "wedge s = 4 (split cells), wall elements, WALE", sim: started(geo.clone(), wall_model(), true, 0.5, [2e-5, 0.0, 0.0], 4) });
    v.push(Case { name: "wedge s = 4 (split cells), bounce-back", sim: started(geo, WallRule::BounceBack, false, 0.0, [2e-5, 0.0, 0.0], 4) });
    v
}

// ---------------------------------------------------------------- tables and parameters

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
        sa: i64::from(ct.sa),
        sa_class: ct.sa_class.as_ptr(),
        sa_ring: ct.sa_ring.as_ptr(),
        sa_dist: ct.sa_dist.as_ptr(),
        sa_full: ct.sa_full.as_ptr(),
    }
}

/// The kernel parameters of the reference's (the conversion of `lbm-sim`'s `kernel_params`),
/// fp64 slots, with the body force.
fn kernel_params(par: &RefParams) -> comp::CompParams {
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
    comp::CompParams {
        nu: b.nu,
        r_zeta: b.bulk_ratio,
        omega2: b.omega2.unwrap_or(0.0),
        sigma: b.sigma,
        c_wale: b.c_wale,
        force: Default::default(),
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
        sa: 0,
        reserved: 0,
    }
    .with_storage(Storage::Fp64)
}

// ---------------------------------------------------------------- the level and its walls

/// The level of a case: the periodic box of patches with the table's wall mask, the state of
/// the reference in it, and the wall stages.
struct Run {
    level: CompLevel,
    wall: CpuCompWall,
    prm: LbmWallCompParams,
    table: KernelTable,
    comp: CompKernelTable,
    /// The body force of the steps and that of the last step (force.md 4), as the reference's.
    force: Force,
    force_prev: Force,
}

impl Run {
    /// The parameters of the next step: its force step after the last one (`force.md` 2.1, 4).
    fn advance_force(&mut self) {
        let fs = ForceStep::new(&self.force, &self.force_prev, 0).expect("force step");
        self.prm.comp.force = fs;
        self.force_prev = self.force;
    }

    /// One kernel step with the next force step.
    fn step(&mut self) {
        self.advance_force();
        self.wall.step(&mut self.level, &self.prm, 8).expect("kernel step");
    }
}

fn run_of(case: &Case, layout: CompLayout) -> Result<Run, String> {
    run_of_in(case, layout, false)
}

/// The storage of the level: fp64 slots, or Fx64(60) for the integer path (`int`).
fn storage_of(int: bool) -> Storage {
    if int { Storage::Fx64 { frac: comp::INT_BITS as u8 } } else { Storage::Fp64 }
}

/// 2^60, the unit of the integer path's slots.
const UNIT: f64 = (1u64 << comp::INT_BITS) as f64;

/// The raw slot of value `v` in that storage.
fn slot_of(int: bool, v: f64) -> u64 {
    if int { ((v * UNIT).round_ties_even() as i64) as u64 } else { v.to_bits() }
}

/// The value of a raw slot.
fn value_of(int: bool, s: u64) -> f64 {
    if int { (s as i64) as f64 * (1.0 / UNIT) } else { f64::from_bits(s) }
}

/// [`run_of`] on fp64 slots or on the integer path (`int`, wall_kernel.md 8.10).
fn run_of_in(case: &Case, layout: CompLayout, int: bool) -> Result<Run, String> {
    let sim = &case.sim;
    let n = sim.wall_sim().geometry().n;
    assert!(n.iter().all(|&v| v % 4 == 0), "{}: box {n:?} not in whole patches", case.name);
    let (mut level, ub) =
        CompLevel::periodic_box(n.map(|v| v / 4), storage_of(int), layout, true).map_err(|e| e.to_string())?;
    let slot = |c: [i64; 3]| {
        let (p, cell) = ub.locate(c.map(|v| v as usize));
        (p * PATCH_CELLS + cell) as i64
    };
    let (mut table, mut ct) = sim.kernel_table(slot)?;
    table.n_patches = level.n_patches();
    ct.mask.resize(level.n_patches(), 0);
    level.set_wall_mask(Some(ct.mask.clone())).map_err(|e| e.to_string())?;
    let mut base = kernel_params(sim.params());
    // the Spalart-Allmaras model (turbulence.md 9.1): nu~ and the wall distance of the first
    // node of every cell in the level
    let model = sim.wall_sim().spalart_allmaras().map(|m| m.free_stream);
    if let Some(free) = model {
        let cells = level.n_patches() * PATCH_CELLS;
        let (mut nt, mut dist) = (vec![0.0f64; cells], vec![0.0f32; cells]);
        let (rnt, rd) = (sim.wall_sim().nu_tilde(), sim.wall_sim().sa_distances());
        for (b, &s) in table.storage.iter().enumerate() {
            if s >= 0 {
                nt[s as usize] = rnt[b];
                dist[s as usize] = rd[b] as f32;
            }
        }
        level.set_sa(Some((nt, dist))).map_err(|e| e.to_string())?;
        base.sa = comp::SA_RANS;
        base.sa_scale = 1.0;
        base.sa_far = free * base.nu;
    }
    let prm = LbmWallCompParams {
        comp: if int { base.with_int_arithmetic() } else { base },
        kappa: table.law.kappa,
        b: table.law.b,
    };
    let ffi = ffi_table(&table);
    let cffi = ffi_comp_table(&table, &ct);
    // SAFETY: the arrays of both tables are the tables', alive during the call (it copies them).
    let mut wall = unsafe { CpuCompWall::new(&ffi, &cffi, layout == CompLayout::Aa) }.map_err(|e| e.to_string())?;
    // the state: the first node of every cell in the level, every table node through the walls
    let f = sim.populations();
    let e = sim.stored_energy();
    let a = sim.entropy_variable();
    for (b, &s) in table.storage.iter().enumerate() {
        if s >= 0 {
            let (p, c) = ((s as usize) / PATCH_CELLS, (s as usize) % PATCH_CELLS);
            level.set_df(p, c, &f[b]);
            level.e_mut()[s as usize] = e[b];
            level.a_mut()[s as usize] = a[b];
        }
    }
    let ft: Vec<u64> = table.node.iter().flat_map(|&b| f[b as usize]).map(|v| slot_of(int, v)).collect();
    let et: Vec<i64> = table.node.iter().map(|&b| e[b as usize]).collect();
    let at: Vec<f64> = table.node.iter().map(|&b| a[b as usize]).collect();
    let err = |e: lbm_kernels::KernelError| e.to_string();
    wall.set_slots(&mut level, &prm, LBM_WALL_COMP_BUF_F, &ft).map_err(err)?;
    wall.set_i64(&mut level, &prm, LBM_WALL_COMP_BUF_E, &et).map_err(err)?;
    wall.set(&mut level, &prm, LBM_WALL_COMP_BUF_A, &at).map_err(err)?;
    if model.is_some() {
        let rnt = sim.wall_sim().nu_tilde();
        let ntt: Vec<f64> = table.node.iter().map(|&b| rnt[b as usize]).collect();
        wall.set(&mut level, &prm, LBM_WALL_COMP_BUF_NT, &ntt).map_err(err)?;
    }
    let force = sim.wall_sim().force();
    let force_prev = sim.wall_sim().force_prev();
    Ok(Run { level, wall, prm, table, comp: ct, force, force_prev })
}

/// Differences of one step between the kernels and the reference, by kind of cell.
#[derive(Default, Debug, Clone, Copy, PartialEq)]
struct Diff {
    /// Populations of regular cells, ring cells, table nodes.
    f: [usize; 3],
    /// Stored energies.
    e: [usize; 3],
    /// Macroscopic values.
    m: [usize; 3],
    /// Post-collision values and eddy viscosities of the table nodes, u_tau, tau_w.
    post: usize,
    nu_t: usize,
    u_tau: usize,
    tau_w: usize,
    /// `nu~` of the Spalart-Allmaras model (with the model only).
    nt: [usize; 3],
    /// First differing node: (reference node, kind 0/1/2, what).
    first: Option<(usize, usize, &'static str)>,
}

impl Diff {
    fn total(&self) -> usize {
        self.f.iter().chain(&self.e).chain(&self.m).chain(&self.nt).sum::<usize>()
            + self.post
            + self.nu_t
            + self.u_tau
            + self.tau_w
    }
}

fn bits_differ(a: &[f64], b: &[f64]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn compare(run: &mut Run, sim: &CompWallSim) -> Diff {
    let get = |run: &mut Run, buf: i32| run.wall.get(&mut run.level, &run.prm, buf).expect("get");
    let wf = get(run, LBM_WALL_COMP_BUF_F);
    let wm = get(run, LBM_WALL_COMP_BUF_M);
    let wpost = get(run, LBM_WALL_COMP_BUF_POST);
    let wnu = get(run, LBM_WALL_COMP_BUF_NU_T);
    let wut = get(run, LBM_WALL_COMP_BUF_U_TAU);
    let wtau = get(run, LBM_WALL_COMP_BUF_TAU_W);
    let we = run.wall.get_i64(&mut run.level, &run.prm, LBM_WALL_COMP_BUF_E).expect("get E");
    let wnt = (run.prm.comp.sa != comp::SA_OFF).then(|| get(run, LBM_WALL_COMP_BUF_NT));
    let rnt = sim.wall_sim().nu_tilde();
    let t = &run.table;
    let nn = t.storage.len();
    let mut kind = vec![0usize; nn];
    for &b in &run.comp.ring_node {
        kind[b as usize] = 1;
    }
    for &b in &t.node {
        kind[b as usize] = 2;
    }
    let (rf, re, rm) = (sim.populations(), sim.stored_energy(), sim.macroscopic());
    let (rpost, _) = sim.stage_values();
    let rnu = sim.eddy_viscosity();
    let rw = sim.node_walls();
    let ru = sim.wall_sim().node_walls();
    let mut d = Diff::default();
    let note = |d: &mut Diff, b: usize, k: usize, what: &'static str| {
        if d.first.is_none() {
            d.first = Some((b, k, what));
        }
    };
    for b in 0..nn {
        let k = kind[b];
        let (f, e, m): ([f64; Q], i64, [f64; 6]) = if k == 2 {
            let i = t.table_of[b] as usize;
            (
                std::array::from_fn(|q| wf[i * Q + q]),
                we[i],
                std::array::from_fn(|j| wm[i * comp::COMP_M + j]),
            )
        } else {
            let s = t.storage[b] as usize;
            let (p, c) = (s / PATCH_CELLS, s % PATCH_CELLS);
            let mc = run.level.macro_at(p, c);
            (run.level.df(p, c), run.level.e()[s], std::array::from_fn(|j| mc[j]))
        };
        let df = bits_differ(&f, &rf[b]);
        if df > 0 {
            d.f[k] += df;
            note(&mut d, b, k, "F");
        }
        if e != re[b] {
            d.e[k] += 1;
            note(&mut d, b, k, "E");
        }
        let dm = bits_differ(&m, &rm[b]);
        if dm > 0 {
            d.m[k] += dm;
            note(&mut d, b, k, "M");
        }
        if let Some(wnt) = &wnt {
            let x = if k == 2 {
                wnt[t.table_of[b] as usize]
            } else {
                run.level.nu_tilde().expect("nu~ of the level")[t.storage[b] as usize]
            };
            if x.to_bits() != rnt[b].to_bits() {
                d.nt[k] += 1;
                note(&mut d, b, k, "nu~");
            }
        }
        if k == 2 {
            let i = t.table_of[b] as usize;
            let dp = bits_differ(&wpost[i * Q..(i + 1) * Q], &rpost[b]);
            if dp > 0 {
                d.post += dp;
                note(&mut d, b, k, "post");
            }
            if wnu[i].to_bits() != rnu[b].to_bits() {
                d.nu_t += 1;
                note(&mut d, b, k, "nu_t");
            }
            if wut[i].to_bits() != ru[b].u_tau.to_bits() {
                d.u_tau += 1;
                note(&mut d, b, k, "u_tau");
            }
            if wtau[i].to_bits() != rw[b].tau_w.to_bits() {
                d.tau_w += 1;
                note(&mut d, b, k, "tau_w");
            }
        }
    }
    d
}

fn tee(f: &mut std::fs::File, line: &str) {
    println!("{line}");
    let _ = writeln!(f, "{line}");
}

fn out_file(name: &str) -> std::fs::File {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs/wall");
    std::fs::create_dir_all(&dir).expect("runs/wall");
    std::fs::File::create(dir.join(name)).expect("output file")
}

const STEPS: usize = 25;

/// Every case on two F buffers and on one (AA): after each of 25 steps from the reference's
/// state, the populations, stored energies and macroscopic values of every node, and the
/// post-collision values, eddy viscosities, u_tau and tau_w of the table nodes, have the
/// reference's bits.
#[test]
fn compressible_wall_stages_give_the_bits_of_the_reference() {
    let mut out = out_file("w4b_comp_kernel.txt");
    tee(&mut out, &format!("W4b: compressible level with wall stages (CPU) against CompWallSim, {STEPS} steps"));
    let mut failed = Vec::new();
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in cases() {
            let mut run = match run_of(&case, layout) {
                Ok(r) => r,
                Err(e) => {
                    tee(&mut out, &format!("{} [{layout:?}]: no level: {e}", case.name));
                    failed.push(case.name);
                    continue;
                }
            };
            let mut worst = Diff::default();
            let mut first: Option<(usize, Diff)> = None;
            let mut sim = case.sim;
            for step in 1..=STEPS {
                assert_eq!(
                    sim.force_step().expect("force step"),
                    ForceStep::new(&run.force, &run.force_prev, 0).expect("force step"),
                    "the force steps of the reference and the kernels"
                );
                sim.step();
                run.step();
                let d = compare(&mut run, &sim);
                if d.total() > 0 && first.is_none() {
                    first = Some((step, d));
                }
                if d.total() > worst.total() {
                    worst = d;
                }
            }
            // the comparison is not empty: every node has a total energy all along
            assert!(sim.totals().2.is_some() && sim.energy_failures() == 0, "{}: energy lost", case.name);
            let (paths_faces, paths_mixed, paths_links) = sim.energy_paths();
            tee(
                &mut out,
                &format!(
                    "{} [{layout:?}]: {} table nodes ({} secondary), {} ring cells, {} links, {} mixing slots, \
                     {paths_faces} faces ({paths_mixed} mixed); differing values {}",
                    case.name,
                    run.table.len(),
                    run.table.n_secondary,
                    run.comp.ring_node.len(),
                    paths_links,
                    run.comp.mx_node.len(),
                    worst.total()
                ),
            );
            if let Some((step, d)) = first {
                tee(&mut out, &format!("    first difference at step {step}: {d:?}"));
                failed.push(case.name);
            }
        }
    }
    assert!(failed.is_empty(), "cases with differences: {failed:?}");
}

/// The node reflection of the wall model (8.7) moves 5.2a pair masses: not in the
/// compressible kernels yet, refused when the wall stages are made.
#[test]
fn node_reflection_with_pair_masses_is_refused() {
    let (geo, t) = channel(1, 2, 8, [0.0; 3]);
    let par = ref_params(0.5);
    let mut sim = WallSim::new(geo, par.base, FP, wall_model());
    sim.set_wall_model_variant(WallModelVariant::SPEC);
    let mut comp = CompWallSim::new(sim, par);
    comp.set_force(lbm_core::force::Force::uniform(t.map(|x| 2e-5 * x)));
    comp.set_state(|_| (1.0, [0.05, 0.0, 0.0], 1.0));
    let case = Case { name: "channel tan 1/2, node reflection", sim: comp };
    let r = run_of(&case, CompLayout::TwoBuffers);
    assert!(r.is_err(), "the node reflection must be refused");
    println!("refused: {}", r.err().unwrap_or_default());
}

// ---------------------------------------------------------------- CPU = GPU

/// The bits of every buffer of the level and of the wall stages that differ between the CPU
/// and the GPU: (name, count).
fn gpu_differences(run: &mut Run, glevel: &mut GpuCompLevel, gwall: &mut GpuCompWall) -> Vec<(&'static str, usize)> {
    let mut host = run.level.clone();
    glevel.download_into(&mut host).expect("download");
    let mut out = Vec::new();
    let level = &run.level;
    let count_u64 = |a: &[u64], b: &[u64]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    let count_i64 = |a: &[i64], b: &[i64]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    out.push(("level F", count_u64(level.f_src_bits(), host.f_src_bits())));
    out.push(("level M", bits_differ(level.m(), host.m())));
    out.push(("level A", bits_differ(level.a(), host.a())));
    out.push(("level E", count_i64(level.e(), host.e())));
    out.push(("level flux", count_i64(level.flux(), host.flux())));
    if let (Some(c), Some(g)) = (level.nu_tilde(), host.nu_tilde()) {
        out.push(("level nu~", bits_differ(c, g)));
        let c = run.wall.get(&mut run.level, &run.prm, LBM_WALL_COMP_BUF_NT).expect("cpu get");
        let g = gwall.get(glevel, LBM_WALL_COMP_BUF_NT).expect("gpu get");
        out.push(("nu~", bits_differ(&c, &g)));
    }
    for (name, buf) in [
        ("F", LBM_WALL_COMP_BUF_F),
        ("M", LBM_WALL_COMP_BUF_M),
        ("A", LBM_WALL_COMP_BUF_A),
        ("post", LBM_WALL_COMP_BUF_POST),
        ("refl", LBM_WALL_COMP_BUF_REFL),
        ("u_tau", LBM_WALL_COMP_BUF_U_TAU),
        ("exchange", LBM_WALL_COMP_BUF_EXCHANGE),
        ("nu_t", LBM_WALL_COMP_BUF_NU_T),
        ("tau_w", LBM_WALL_COMP_BUF_TAU_W),
        ("ring nu_t", LBM_WALL_COMP_BUF_RING_NU_T),
    ] {
        let c = run.wall.get(&mut run.level, &run.prm, buf).expect("cpu get");
        let g = gwall.get(glevel, buf).expect("gpu get");
        out.push((name, bits_differ(&c, &g)));
    }
    for (name, buf) in [
        ("E", LBM_WALL_COMP_BUF_E),
        ("link flux", LBM_WALL_COMP_BUF_LINK_FLUX),
        ("mixing pairs", LBM_WALL_COMP_BUF_MIX_FLUX),
    ] {
        let c = run.wall.get_i64(&mut run.level, &run.prm, buf).expect("cpu get");
        let g = gwall.get_i64(glevel, buf).expect("gpu get");
        out.push((name, count_i64(&c, &g)));
    }
    out.retain(|&(_, n)| n > 0);
    out
}

/// The level and wall stages of `run` on GPU 0, with the run's present state.
fn gpu_of(run: &mut Run, layout: CompLayout) -> (GpuCompLevel, GpuCompWall) {
    let mut glevel = GpuCompLevel::new(0, run.level.n_patches(), layout).expect("gpu level");
    glevel.upload_from(&run.level).expect("upload");
    let ffi = ffi_table(&run.table);
    let cffi = ffi_comp_table(&run.table, &run.comp);
    // SAFETY: the arrays of both tables are the run's, alive during the call.
    let mut gwall = unsafe { GpuCompWall::new(0, &ffi, &cffi, layout == CompLayout::Aa) }.expect("gpu walls");
    for buf in [LBM_WALL_COMP_BUF_F, LBM_WALL_COMP_BUF_F_DST] {
        let v = run.wall.get_slots(&mut run.level, &run.prm, buf).expect("get slots");
        gwall.set_slots(&mut glevel, buf, &v).expect("set slots");
    }
    let model = (run.prm.comp.sa != comp::SA_OFF).then_some(LBM_WALL_COMP_BUF_NT);
    for buf in [LBM_WALL_COMP_BUF_A, LBM_WALL_COMP_BUF_M].into_iter().chain(model) {
        let v = run.wall.get(&mut run.level, &run.prm, buf).expect("get");
        gwall.set(&mut glevel, buf, &v).expect("set");
    }
    let e = run.wall.get_i64(&mut run.level, &run.prm, LBM_WALL_COMP_BUF_E).expect("get E");
    gwall.set_i64(&mut glevel, LBM_WALL_COMP_BUF_E, &e).expect("set E");
    (glevel, gwall)
}

/// The GPU gives the CPU's bits: every buffer of the level and of the wall stages after each of
/// 15 steps, on two F buffers and on one (AA).
#[test]
fn compressible_wall_stages_gpu_equals_cpu() {
    if lbm_kernels::gpu_count().unwrap_or(0) == 0 {
        println!("no CUDA device: skipped");
        return;
    }
    let mut out = out_file("w4b_comp_kernel_gpu.txt");
    tee(&mut out, "W4b: compressible wall stages, GPU against CPU, 15 steps");
    let keep = [
        "channel tan 1/2, bounce-back",
        "channel tan 1/2, moving walls, wall elements, WALE",
        "sphere s = 2, wall elements, WALE",
        "wedge s = 4 (split cells), wall elements, WALE",
    ];
    let mut failed = Vec::new();
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in cases().into_iter().filter(|c| keep.contains(&c.name)) {
            let mut run = run_of(&case, layout).expect("level");
            let (mut glevel, mut gwall) = gpu_of(&mut run, layout);
            let mut first = None;
            for step in 1..=15 {
                run.advance_force();
                run.wall.step(&mut run.level, &run.prm, 8).expect("cpu step");
                gwall.step(&mut glevel, &run.prm).expect("gpu step");
                let d = gpu_differences(&mut run, &mut glevel, &mut gwall);
                if !d.is_empty() && first.is_none() {
                    first = Some((step, d));
                }
            }
            match first {
                None => tee(&mut out, &format!("{} [{layout:?}]: same bits", case.name)),
                Some((step, d)) => {
                    tee(&mut out, &format!("{} [{layout:?}]: first difference at step {step}: {d:?}", case.name));
                    failed.push(case.name);
                }
            }
        }
    }
    assert!(failed.is_empty(), "cases where the GPU differs: {failed:?}");
}

// ---------------------------------------------------------------- Spalart-Allmaras model (turbulence.md 9.9, K1)

/// The stepper of [`started`] on wall elements with the Spalart-Allmaras model without
/// shielding and the solved wall condition (`docs/spec/turbulence.md` 4.1). The model's wall
/// distance is the distance to `mesh`, never below a quarter cell (the copies of the body
/// beyond the periodic faces are not counted: the bits do not need the true distance). `nu~`
/// starts away from what the model would settle at, so every term of its step has work to do.
fn started_sa(mesh: &TriMesh, n: [usize; 3], s: u32, accel: [f64; 3], warm: usize) -> CompWallSim {
    started_sa_from(mesh, n, s, accel, warm, |nu, d| nu * (0.3 + 0.25 * d.min(6.0)))
}

/// [`started_sa`] with `nu~` starting from `start(nu, wall distance)`, with the same wave on it.
fn started_sa_from(
    mesh: &TriMesh,
    n: [usize; 3],
    s: u32,
    accel: [f64; 3],
    warm: usize,
    start: impl Fn(f64, f64) -> f64 + 'static,
) -> CompWallSim {
    let par = ref_params(0.0);
    let size = n.map(|v| v as f64);
    let mut sim = WallSim::new(geometry(mesh, n, s, [0.0; 3]), par.base, FP, wall_model());
    sim.set_wall_model_variant(WallModelVariant::SURFEL);
    let surface = std::sync::Arc::new(Surface::new(mesh, SurfaceOptions::default()));
    let dist = move |x: [f64; 3]| surface.distance(vec3(x[0], x[1], x[2])).abs().max(0.25);
    sim.set_spalart_allmaras(Some(SpalartAllmaras {
        distance: Box::new(dist.clone()),
        free_stream: 3.0,
        outer: SaOuter::Rans,
        wall_nodes: SaWallNodes::Solved { model_eddy: false },
    }));
    let (tau, nu) = (std::f64::consts::TAU, par.base.nu);
    sim.set_nu_tilde(move |x| {
        let wave = (tau * x[0] / size[0]).sin() * (tau * x[1] / size[1]).cos();
        start(nu, dist(x)) * (1.0 + 0.3 * wave)
    });
    warmed(CompWallSim::new(sim, par), size, accel, warm)
}

fn sa_cases() -> Vec<Case> {
    let mut v = Vec::new();
    // 5.4 cells between the walls: every cell is a table node or a ring cell
    let (mesh, n, t) = channel_mesh(1, 2, 8);
    v.push(Case { name: "narrow channel tan 1/2, SA", sim: started_sa(&mesh, n, 1, t.map(|x| 2e-5 * x), 6) });
    // 10.7 cells: cells of the ordinary pass in the middle
    let (mesh, n, t) = channel_mesh(1, 2, 16);
    v.push(Case { name: "channel tan 1/2, SA", sim: started_sa(&mesh, n, 1, t.map(|x| 2e-5 * x), 6) });
    v.push(Case { name: "sphere s = 2, SA", sim: started_sa(&sphere_mesh(16, 4.3), [16; 3], 2, [1e-5, 0.0, 0.0], 4) });
    // an eddy viscosity whose diffusion numbers are above 1 / 12 away from the walls, so that
    // conduction and the model's diffusion read the cells two away (compressible.md 6.4,
    // turbulence.md 5.2)
    let (mesh, n, t) = channel_mesh(1, 2, 16);
    let sim = started_sa_from(&mesh, n, 1, t.map(|x| 2e-5 * x), 6, |_, d| 0.02 * d.min(4.5));
    let most = sim.wall_sim().nu_tilde().iter().fold(0.0f64, |a, &v| a.max(v));
    assert!(most > 0.07, "nu~ up to {most} only");
    v.push(Case { name: "channel tan 1/2 with a high eddy viscosity, SA", sim });
    let sim = started_sa(&wedge_mesh(), WEDGE_BOX, 4, [2e-5, 0.0, 0.0], 4);
    assert!(sim.wall_sim().geometry().split_cells > 0, "the wedge must have split cells");
    v.push(Case { name: "wedge s = 4 (split cells), SA", sim });
    v
}

/// The Spalart-Allmaras model in the kernels (`docs/spec/turbulence.md` 9.9, stage K1): on two
/// F buffers and on one (AA), after each of 25 steps from the reference's state, `nu~` of
/// every node has the reference's bits, beside every value of
/// [`compressible_wall_stages_give_the_bits_of_the_reference`]. Together the cases have
/// table nodes of the classes given, curve, upwind and near, ring cells of the classes cubic
/// and quadratic, and cells of the ordinary pass. No case has a cubic or quadratic table node
/// or an upwind ring cell, and the reference's rule gives none: a table node is cut or
/// collects, so its own cell or one of the 26 around it is not full, and a ring cell does not
/// collect, so the 26 cells around it are full. Those three branches of the kernels are
/// written as the reference's and are not compared here.
#[test]
fn the_model_in_the_kernels_gives_the_bits_of_the_reference() {
    let mut out = out_file("k1_sa_kernel.txt");
    tee(&mut out, &format!("K1: Spalart-Allmaras model in the kernels (CPU) against CompWallSim, {STEPS} steps"));
    let mut failed = Vec::new();
    let (mut seen, mut seen_ring, mut seen_ordinary) = ([0usize; 6], [0usize; 6], 0usize);
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in sa_cases() {
            let mut run = match run_of(&case, layout) {
                Ok(r) => r,
                Err(e) => {
                    tee(&mut out, &format!("{} [{layout:?}]: no level: {e}", case.name));
                    failed.push(case.name);
                    continue;
                }
            };
            assert!(run.comp.sa, "{}: a table without the model", case.name);
            let (mut classes, mut ring) = ([0usize; 6], [0usize; 6]);
            for &c in &run.comp.sa_class {
                classes[c as usize] += 1;
            }
            for &c in &run.comp.sa_ring {
                ring[c as usize] += 1;
            }
            let ordinary = run.table.storage.len() - run.table.len() - run.comp.ring_node.len();
            for k in 0..6 {
                seen[k] += classes[k];
                seen_ring[k] += ring[k];
            }
            seen_ordinary += ordinary;
            let mut worst = Diff::default();
            let mut first: Option<(usize, Diff)> = None;
            let mut sim = case.sim;
            let start: Vec<f64> = sim.wall_sim().nu_tilde().to_vec();
            for step in 1..=STEPS {
                sim.step();
                run.step();
                let d = compare(&mut run, &sim);
                if d.total() > 0 && first.is_none() {
                    first = Some((step, d));
                }
                if d.total() > worst.total() {
                    worst = d;
                }
            }
            // the comparison is not empty: nu~ is finite and has moved in the nodes that solve
            // the model, and every node has a total energy all along
            let end = sim.wall_sim().nu_tilde();
            assert!(end.iter().all(|v| v.is_finite() && *v >= 0.0), "{}: nu~ not finite", case.name);
            let moved = start.iter().zip(end).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert!(2 * moved > end.len(), "{}: nu~ moved in {moved} of {} nodes", case.name, end.len());
            assert!(sim.totals().2.is_some() && sim.energy_failures() == 0, "{}: energy lost", case.name);
            tee(
                &mut out,
                &format!(
                    "{} [{layout:?}]: table nodes by class (given, curve, cubic, quadratic, upwind, near) {classes:?}, \
                     ring cells {:?}, ordinary cells {ordinary}; nu~ moved in {moved} nodes; differing values {}",
                    case.name,
                    &ring[2..5],
                    worst.total()
                ),
            );
            if let Some((step, d)) = first {
                tee(&mut out, &format!("    first difference at step {step}: {d:?}"));
                failed.push(case.name);
            }
        }
    }
    assert!(failed.is_empty(), "cases with differences: {failed:?}");
    tee(
        &mut out,
        &format!(
            "all cases: table nodes by class {seen:?}, ring cells (cubic, quadratic, upwind) {:?}, ordinary cells \
             {seen_ordinary}; not reached by any case: table nodes cubic and quadratic, ring cells upwind",
            &seen_ring[2..5]
        ),
    );
    for c in [0usize, 1, 4, 5] {
        assert!(seen[c] > 0, "table nodes by class {seen:?}: class {c} without a node");
    }
    assert!(seen_ring[2] > 0 && seen_ring[3] > 0, "ring cells by class {seen_ring:?}");
    assert!(seen_ring[0] + seen_ring[1] + seen_ring[5] == 0, "ring cells by class {seen_ring:?}");
    assert!(seen_ordinary > 0, "no cell of the ordinary pass");
}

/// The wall stages on a level whose stored `nu~` has a factor (`sa_scale`,
/// `docs/spec/turbulence.md` 9.5: level `l` stores `nu~ / 2^l`, and the walls of a run are on
/// its finest level). A power of two scales without rounding, so the run with `sa_scale` 4 on
/// a quarter of the stored values (cells, table nodes, far value) has the bits of the run with
/// `sa_scale` 1 in every population, energy, entropy variable and macroscopic value, and a
/// quarter of its stored `nu~` to the bit: on fp64 slots and on the integer path, on two F
/// buffers and on one (AA).
#[test]
fn the_wall_stages_take_the_level_factor_of_the_model() {
    const SCALE: f64 = 4.0;
    const N_STEPS: usize = 10;
    let quarter = |v: &[f64]| v.iter().map(|x| x / SCALE).collect::<Vec<f64>>();
    let get = |r: &mut Run, buf: i32| r.wall.get(&mut r.level, &r.prm, buf).expect("get");
    let mut runs = 0;
    for case in sa_cases() {
        for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
            for int in [false, true] {
                let what = format!("{} [{layout:?}, {}]", case.name, if int { "integer path" } else { "fp64" });
                let mut a = run_of_in(&case, layout, int).unwrap_or_else(|e| panic!("{what}: {e}"));
                let mut b = run_of_in(&case, layout, int).unwrap_or_else(|e| panic!("{what}: {e}"));
                let nodes = get(&mut b, LBM_WALL_COMP_BUF_NT);
                b.prm.comp.sa_scale = SCALE;
                b.prm.comp.sa_far /= SCALE;
                for v in b.level.nu_tilde_mut().expect("the model's fields") {
                    *v /= SCALE;
                }
                b.wall.set(&mut b.level, &b.prm, LBM_WALL_COMP_BUF_NT, &quarter(&nodes)).expect("set");
                let np = a.level.n_patches();
                let mw = a.level.m().len() / (np * PATCH_CELLS);
                let mut moved = 0;
                let start = a.level.nu_tilde().expect("the model's fields").to_vec();
                for step in 1..=N_STEPS {
                    a.step();
                    b.step();
                    let tag = format!("{what}, step {step}");
                    assert!(a.level.f_src_bits() == b.level.f_src_bits(), "{tag}: F");
                    assert!(a.level.e() == b.level.e(), "{tag}: E");
                    assert_eq!(bits_differ(a.level.a(), b.level.a()), 0, "{tag}: A");
                    let (ma, mb) = (a.level.m(), b.level.m());
                    for p in 0..np {
                        for k in 0..mw {
                            let r = (p * mw + k) * PATCH_CELLS..(p * mw + k + 1) * PATCH_CELLS;
                            let want = if k == mw - 1 { quarter(&ma[r.clone()]) } else { ma[r.clone()].to_vec() };
                            assert_eq!(bits_differ(&want, &mb[r]), 0, "{tag}: M[{k}] of patch {p}");
                        }
                    }
                    let (na, nb) = (a.level.nu_tilde().expect("nu~"), b.level.nu_tilde().expect("nu~"));
                    assert_eq!(bits_differ(&quarter(na), nb), 0, "{tag}: nu~ of the cells");
                    moved = bits_differ(&start, na);
                    // the table nodes
                    let (fa, fb) = (
                        a.wall.get_slots(&mut a.level, &a.prm, LBM_WALL_COMP_BUF_F).expect("get F"),
                        b.wall.get_slots(&mut b.level, &b.prm, LBM_WALL_COMP_BUF_F).expect("get F"),
                    );
                    assert!(fa == fb, "{tag}: F of the table nodes");
                    let (ea, eb) = (
                        a.wall.get_i64(&mut a.level, &a.prm, LBM_WALL_COMP_BUF_E).expect("get E"),
                        b.wall.get_i64(&mut b.level, &b.prm, LBM_WALL_COMP_BUF_E).expect("get E"),
                    );
                    assert!(ea == eb, "{tag}: E of the table nodes");
                    assert_eq!(bits_differ(&get(&mut a, LBM_WALL_COMP_BUF_A), &get(&mut b, LBM_WALL_COMP_BUF_A)), 0, "{tag}: A of the table nodes");
                    let (ta, tb) = (get(&mut a, LBM_WALL_COMP_BUF_NT), get(&mut b, LBM_WALL_COMP_BUF_NT));
                    assert_eq!(bits_differ(&quarter(&ta), &tb), 0, "{tag}: nu~ of the table nodes");
                    let (wa, wb) = (get(&mut a, LBM_WALL_COMP_BUF_M), get(&mut b, LBM_WALL_COMP_BUF_M));
                    let nw = wa.len() / a.table.len().max(1);
                    assert_eq!(nw, mw, "{tag}: macroscopic values per table node");
                    for (i, (x, y)) in wa.iter().zip(&wb).enumerate() {
                        let want = if i % nw == nw - 1 { x / SCALE } else { *x };
                        assert!(want.to_bits() == y.to_bits(), "{tag}: table node {} M[{}]: {x} and {y}", i / nw, i % nw);
                    }
                }
                assert!(2 * moved > start.len(), "{what}: nu~ moved in {moved} of {} cells", start.len());
                runs += 1;
            }
        }
    }
    println!("{runs} runs of {N_STEPS} steps: sa_scale {SCALE} on a quarter of the stored nu~ gives the bits of sa_scale 1");
}

/// With the Spalart-Allmaras model the GPU gives the CPU's bits: every buffer of the level
/// and of the wall stages, `nu~` among them, after each of 15 steps, on two F buffers and on
/// one (AA).
#[test]
fn the_model_in_the_kernels_gpu_equals_cpu() {
    if lbm_kernels::gpu_count().unwrap_or(0) == 0 {
        println!("no CUDA device: skipped");
        return;
    }
    let mut out = out_file("k1_sa_kernel_gpu.txt");
    tee(&mut out, "K1: Spalart-Allmaras model in the kernels, GPU against CPU, 15 steps");
    let mut failed = Vec::new();
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in sa_cases() {
            let mut run = run_of(&case, layout).expect("level");
            let (mut glevel, mut gwall) = gpu_of(&mut run, layout);
            let mut first = None;
            for step in 1..=15 {
                run.advance_force();
                run.wall.step(&mut run.level, &run.prm, 8).expect("cpu step");
                gwall.step(&mut glevel, &run.prm).expect("gpu step");
                let d = gpu_differences(&mut run, &mut glevel, &mut gwall);
                if !d.is_empty() && first.is_none() {
                    first = Some((step, d));
                }
            }
            match first {
                None => tee(&mut out, &format!("{} [{layout:?}]: same bits", case.name)),
                Some((step, d)) => {
                    tee(&mut out, &format!("{} [{layout:?}]: first difference at step {step}: {d:?}", case.name));
                    failed.push(case.name);
                }
            }
        }
    }
    assert!(failed.is_empty(), "cases where the GPU differs: {failed:?}");
}

// ---------------------------------------------------------------- integer path (8.10)

/// Largest differences between the integer path and the fp64 path on the same case: (F of
/// every cell and table node, E in units of 1, A).
fn int_against_fp64(ri: &mut Run, rf: &mut Run) -> (f64, f64, f64) {
    let mut df = 0.0f64;
    let mut de = 0.0f64;
    let mut da = 0.0f64;
    for p in 0..ri.level.n_patches() {
        for c in 0..PATCH_CELLS {
            let (a, b) = (ri.level.df(p, c), rf.level.df(p, c));
            for q in 0..Q {
                df = df.max((a[q] - b[q]).abs());
            }
        }
    }
    let ue = |e: i64| e as f64 / UNIT;
    for (x, y) in ri.level.e().iter().zip(rf.level.e()) {
        if *x != i64::MIN && *y != i64::MIN {
            de = de.max((ue(*x) - ue(*y)).abs());
        }
    }
    for (x, y) in ri.level.a().iter().zip(rf.level.a()) {
        da = da.max((x - y).abs());
    }
    let fi = ri.wall.get_slots(&mut ri.level, &ri.prm, LBM_WALL_COMP_BUF_F).expect("F");
    let ff = rf.wall.get_slots(&mut rf.level, &rf.prm, LBM_WALL_COMP_BUF_F).expect("F");
    for (x, y) in fi.iter().zip(&ff) {
        df = df.max((value_of(true, *x) - value_of(false, *y)).abs());
    }
    let ei = ri.wall.get_i64(&mut ri.level, &ri.prm, LBM_WALL_COMP_BUF_E).expect("E");
    let ef = rf.wall.get_i64(&mut rf.level, &rf.prm, LBM_WALL_COMP_BUF_E).expect("E");
    for (x, y) in ei.iter().zip(&ef) {
        de = de.max((ue(*x) - ue(*y)).abs());
    }
    let ai = ri.wall.get(&mut ri.level, &ri.prm, LBM_WALL_COMP_BUF_A).expect("A");
    let af = rf.wall.get(&mut rf.level, &rf.prm, LBM_WALL_COMP_BUF_A).expect("A");
    for (x, y) in ai.iter().zip(&af) {
        da = da.max((x - y).abs());
    }
    (df, de, da)
}

/// The integer path (wall_kernel.md 8.10): on two F buffers and on one, the GPU gives the CPU's
/// bits after each of 15 steps, the range record stays empty, and the result stays within
/// rounding of the fp64 path from the same state.
#[test]
fn integer_path_gpu_equals_cpu_and_follows_fp64() {
    let gpu = lbm_kernels::gpu_count().unwrap_or(0) > 0;
    let mut out = out_file("w4i_comp_kernel_int.txt");
    tee(&mut out, &format!("W4 integer path: Fx64(60) slots and integer passes, 15 steps; GPU {}", if gpu { "on" } else { "missing" }));
    let keep = [
        "channel tan 1/2, bounce-back",
        "channel tan 1/2, moving walls, wall elements, WALE",
        "sphere s = 1, bounce-back",
        "sphere s = 2, wall elements, WALE",
        "wedge s = 4 (split cells), wall elements, WALE",
        "wedge s = 4 (split cells), bounce-back",
    ];
    let mut failed = Vec::new();
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in cases().into_iter().filter(|c| keep.contains(&c.name)) {
            let mut ri = run_of_in(&case, layout, true).expect("integer level");
            let mut rf = run_of_in(&case, layout, false).expect("fp64 level");
            let mut g = if gpu { Some(gpu_of(&mut ri, layout)) } else { None };
            let mut first = None;
            for step in 1..=15 {
                ri.step();
                rf.step();
                if let Some((gl, gw)) = g.as_mut() {
                    gw.step(gl, &ri.prm).expect("gpu step");
                    let mut d = gpu_differences(&mut ri, gl, gw);
                    let gr = gl.range_record().expect("gpu range");
                    if gr != ri.level.range_record() {
                        d.push(("range record", 1));
                    }
                    if !d.is_empty() && first.is_none() {
                        first = Some((step, d));
                    }
                }
            }
            let range = ri.level.range_record();
            let (df, de, da) = int_against_fp64(&mut ri, &mut rf);
            let ok = first.is_none() && range == 0 && df < 1e-12 && de < 1e-11 && da < 1e-11;
            tee(
                &mut out,
                &format!(
                    "{} [{layout:?}]: GPU {}, range record {range:#x}, against fp64 |df| {df:.2e}, |E| {de:.2e}, |A| {da:.2e}",
                    case.name,
                    match (&first, gpu) {
                        (_, false) => "not run".to_string(),
                        (None, true) => "same bits".to_string(),
                        (Some((s, d)), true) => format!("first difference at step {s}: {d:?}"),
                    }
                ),
            );
            if !ok {
                failed.push(case.name);
            }
        }
    }
    assert!(failed.is_empty(), "failed: {failed:?}");
}

/// The largest difference of `nu~` between the integer path and the fp64 path: the cells of
/// the level and the table nodes. Panics on a value that is not finite.
fn nt_against_fp64(ri: &mut Run, rf: &mut Run) -> f64 {
    let mut d = 0.0f64;
    let (a, b) = (ri.level.nu_tilde().expect("nu~"), rf.level.nu_tilde().expect("nu~"));
    for (x, y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite(), "nu~ of a cell is not finite");
        d = d.max((x - y).abs());
    }
    let ni = ri.wall.get(&mut ri.level, &ri.prm, LBM_WALL_COMP_BUF_NT).expect("nu~");
    let nf = rf.wall.get(&mut rf.level, &rf.prm, LBM_WALL_COMP_BUF_NT).expect("nu~");
    for (x, y) in ni.iter().zip(&nf) {
        assert!(x.is_finite() && y.is_finite(), "nu~ of a table node is not finite");
        d = d.max((x - y).abs());
    }
    d
}

/// The Spalart-Allmaras model on the integer path (turbulence.md 9.7): `nu~` stays fp64 and the
/// collision takes the model's eddy viscosity through `nu + nu_t`. On two F buffers and on one,
/// the GPU gives the CPU's bits after each of 15 steps (`nu~` among them), the range record
/// stays empty, `nu~` has moved, and the result stays within rounding of the fp64 path from the
/// same state.
#[test]
fn the_model_on_the_integer_path_gpu_equals_cpu_and_follows_fp64() {
    let gpu = lbm_kernels::gpu_count().unwrap_or(0) > 0;
    let mut out = out_file("k2_sa_kernel_int.txt");
    tee(
        &mut out,
        &format!(
            "K2: Spalart-Allmaras model on the integer path (Fx64(60) slots, nu~ in fp64), 15 steps; GPU {}",
            if gpu { "on" } else { "missing" }
        ),
    );
    let mut failed = Vec::new();
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in sa_cases() {
            let mut ri = run_of_in(&case, layout, true).expect("integer level");
            let mut rf = run_of_in(&case, layout, false).expect("fp64 level");
            let start: Vec<f64> = ri.level.nu_tilde().expect("nu~").to_vec();
            let mut g = if gpu { Some(gpu_of(&mut ri, layout)) } else { None };
            let mut first = None;
            for step in 1..=15 {
                ri.step();
                rf.step();
                if let Some((gl, gw)) = g.as_mut() {
                    gw.step(gl, &ri.prm).expect("gpu step");
                    let mut d = gpu_differences(&mut ri, gl, gw);
                    let gr = gl.range_record().expect("gpu range");
                    if gr != ri.level.range_record() {
                        d.push(("range record", 1));
                    }
                    if !d.is_empty() && first.is_none() {
                        first = Some((step, d));
                    }
                }
            }
            let range = ri.level.range_record();
            let end = ri.level.nu_tilde().expect("nu~");
            let moved = start.iter().zip(end).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let (df, de, da) = int_against_fp64(&mut ri, &mut rf);
            let dn = nt_against_fp64(&mut ri, &mut rf);
            let ok = first.is_none()
                && range == 0
                && df < 1e-12
                && de < 1e-11
                && da < 1e-11
                && dn < 1e-10
                && 2 * moved > start.len();
            tee(
                &mut out,
                &format!(
                    "{} [{layout:?}]: GPU {}, range record {range:#x}, nu~ moved in {moved} of {} cells, against fp64 \
                     |df| {df:.2e}, |E| {de:.2e}, |A| {da:.2e}, |nu~| {dn:.2e}",
                    case.name,
                    match (&first, gpu) {
                        (_, false) => "not run".to_string(),
                        (None, true) => "same bits".to_string(),
                        (Some((s, d)), true) => format!("first difference at step {s}: {d:?}"),
                    },
                    start.len()
                ),
            );
            if !ok {
                failed.push(case.name);
            }
        }
    }
    assert!(failed.is_empty(), "failed: {failed:?}");
}

/// The ring cells on the integer path give the bits of the integer cell functions: from the
/// same inputs, the wall stages' MACRO (M, A, E), COLLIDE (the 27 pushed values) and FLUX (plain
/// faces) of every ring cell equal the integer passes on the level without the wall mask.
#[test]
fn ring_cells_of_the_integer_path_are_integer_cells() {
    let mut out = out_file("w4i_ring_cells.txt");
    tee(&mut out, "W4 integer path: ring cells against the integer passes");
    let keep = ["sphere s = 2, wall elements, WALE", "wedge s = 4 (split cells), bounce-back"];
    let mut failed = Vec::new();
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in cases().into_iter().filter(|c| keep.contains(&c.name)) {
            let mut run = run_of_in(&case, layout, true).expect("integer level");
            for _ in 0..3 {
                run.step();
            }
            run.advance_force();
            let p = run.prm.comp;
            let rings: Vec<(usize, usize)> =
                run.comp.ring_slot.iter().map(|&s| (s as usize / PATCH_CELLS, s as usize % PATCH_CELLS)).collect();
            let mut plain = run.level.clone();
            plain.set_wall_mask(None).expect("no mask");
            // MACRO
            run.level.macro_pass(&p, 8, true).expect("macro");
            run.wall.stage(&mut run.level, LBM_WALL_COMP_STAGE_MACRO, &run.prm).expect("stage MACRO");
            plain.macro_pass(&p, 8, true).expect("macro, no mask");
            let mut d_macro = 0;
            for &(pp, c) in &rings {
                let s = pp * PATCH_CELLS + c;
                d_macro += bits_differ(&run.level.macro_at(pp, c), &plain.macro_at(pp, c));
                d_macro += usize::from(run.level.a()[s].to_bits() != plain.a()[s].to_bits());
                d_macro += usize::from(run.level.e()[s] != plain.e()[s]);
            }
            // COLLIDE: the same M everywhere, then the pushes of the ring cells
            for st in [LBM_WALL_COMP_STAGE_WALL_FUNCTION, LBM_WALL_COMP_STAGE_COLLIDE] {
                run.wall.stage(&mut run.level, st, &run.prm).expect("stage");
            }
            plain.m_mut().copy_from_slice(run.level.m());
            plain.collide_pass(&p, 8).expect("collide, no mask");
            let mut d_push = 0;
            for &(pp, c) in &rings {
                for q in 0..Q {
                    let at = run.level.post_slot(pp, c, q);
                    d_push += usize::from(run.level.f_dst_bits()[at] != plain.f_dst_bits()[at]);
                }
            }
            // FLUX: the same post-collision values and M, then the plain faces of the ring cells
            for st in [LBM_WALL_COMP_STAGE_REFLECT, LBM_WALL_COMP_STAGE_GATHER] {
                run.wall.stage(&mut run.level, st, &run.prm).expect("stage");
            }
            run.level.collide_pass(&p, 8).expect("collide");
            run.wall.stage(&mut run.level, LBM_WALL_COMP_STAGE_FLUX, &run.prm).expect("stage FLUX");
            plain.f_dst_bits_mut().copy_from_slice(run.level.f_dst_bits());
            plain.m_mut().copy_from_slice(run.level.m());
            plain.flux_pass(&p, 8).expect("flux, no mask");
            let (mut d_flux, mut faces) = (0, 0);
            for (r, &(pp, c)) in rings.iter().enumerate() {
                for axis in 0..3 {
                    if run.comp.ring_face[r][axis] != -2 {
                        continue;
                    }
                    faces += 1;
                    let at = (pp * 3 + axis) * PATCH_CELLS + c;
                    d_flux += usize::from(run.level.flux()[at] != plain.flux()[at]);
                }
            }
            let range = run.level.range_record();
            tee(
                &mut out,
                &format!(
                    "{} [{layout:?}]: {} ring cells, {faces} plain faces: differing M/A/E {d_macro}, pushes {d_push}, fluxes {d_flux}; range record {range:#x}",
                    case.name,
                    rings.len()
                ),
            );
            if d_macro + d_push + d_flux > 0 || range != 0 {
                failed.push(case.name);
            }
        }
    }
    assert!(failed.is_empty(), "failed: {failed:?}");
}

/// A wall value outside R5 on the integer path: a table node whose populations are far outside
/// the working range writes values outside R5 into F; the step records R5 (LBM_RANGE_VALUE), and
/// the GPU gives the CPU's bits and record.
#[test]
fn integer_path_records_r5_of_wall_values() {
    let case = cases().into_iter().find(|c| c.name == "sphere s = 2, wall elements, WALE").expect("case");
    let mut run = run_of_in(&case, CompLayout::TwoBuffers, true).expect("integer level");
    let mut f = run.wall.get_slots(&mut run.level, &run.prm, LBM_WALL_COMP_BUF_F).expect("F");
    // node 0: every population 0.3 (above the edge and corner limits of R5)
    for q in 0..Q {
        f[q] = slot_of(true, 0.3);
    }
    run.wall.set_slots(&mut run.level, &run.prm, LBM_WALL_COMP_BUF_F, &f).expect("set F");
    let gpu = lbm_kernels::gpu_count().unwrap_or(0) > 0;
    let mut g = if gpu { Some(gpu_of(&mut run, CompLayout::TwoBuffers)) } else { None };
    run.advance_force();
    run.wall.step(&mut run.level, &run.prm, 8).expect("cpu step");
    let range = run.level.range_record();
    println!("range record after the step: {range:#x}");
    assert!(range & lbm_kernels::ffi::LBM_RANGE_VALUE != 0, "R5 not recorded: {range:#x}");
    if let Some((gl, gw)) = g.as_mut() {
        gw.step(gl, &run.prm).expect("gpu step");
        let d = gpu_differences(&mut run, gl, gw);
        let gr = gl.range_record().expect("gpu range");
        println!("GPU: range record {gr:#x}, differing buffers {d:?}");
        assert_eq!(gr, range, "range records differ");
        assert!(d.is_empty(), "GPU differs out of range: {d:?}");
    }
}
