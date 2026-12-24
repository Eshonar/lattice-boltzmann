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
use lbm_core::{ColumnTable, PATCH_CELLS};
use lbm_geom::airfoil::{extrude, signed_area};
use lbm_geom::{GridFrame, Surface, SurfaceOptions, TriMesh, shapes, vec3};
use lbm_kernels::{KernelError, Storage};
use lbm_kernels::comp::{self, CompLayout, CompLevel, GpuCompLevel, flag};
use lbm_kernels::force::{Force, ForceStep};
use lbm_kernels::wall_column::{CpuColumns, GpuColumns, Stream};
use lbm_kernels::wall_comp::*;
use lbm_kernels::wall_ffi::LbmWallTable;
use lbm_wall::sim::comp::CompKernelTable;
use lbm_wall::{
    AxisKind, ColumnFluid, ColumnOptions, ColumnSplit, CompWallSim, Face, Held, KernelTable, MenterSst, SaOuter, SaWallNodes,
    SpalartAllmaras, Spalding, WallColumns, WallGeometry, WallModelVariant, WallRule, WallSim,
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
        sa: ct.model_kind(),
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
        sigma_dist: 0.0,
        sst_k: 0.0,
        sst_omega: 0.0,
        sst_cd: 0.0,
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
    let model = sim.wall_sim().spalart_allmaras().map(|m| (m.free_stream, m.outer));
    if let Some((free, outer)) = model {
        let cells = level.n_patches() * PATCH_CELLS;
        let (mut nt, mut dist) = (vec![0.0f64; cells], vec![0.0f32; cells]);
        // the distance of every cell of the box, with fluid or not, as a run has it: the
        // shielding takes the direction to the wall from the cells of a patch
        for k in 0..n.iter().product::<usize>() {
            let c = [k % n[0], (k / n[0]) % n[1], k / (n[0] * n[1])].map(|v| v as i64);
            dist[slot(c) as usize] = sim.wall_sim().sa_cell_distance(c).expect("the model is on");
        }
        let (rnt, rd) = (sim.wall_sim().nu_tilde(), sim.wall_sim().sa_distances());
        for (b, &s) in table.storage.iter().enumerate() {
            if s >= 0 {
                nt[s as usize] = rnt[b];
                if table.table_of[b] < 0 {
                    assert_eq!(f64::from(dist[s as usize]), rd[b], "{}: the distance of node {b}", case.name);
                }
            }
        }
        level.set_sa(Some((nt, dist))).map_err(|e| e.to_string())?;
        base.sa = match outer {
            SaOuter::Rans => comp::SA_RANS,
            SaOuter::DdesAligned => comp::SA_DDES,
            o => return Err(format!("the kernels have no {o:?}")),
        };
        base.sa_scale = 1.0;
        base.sa_far = free * base.nu;
    }
    // the k-omega SST model (turbulence.md 14.8): k in the field of nu~, omega and S F2 in their
    // own, and the wall distance of every cell; a cell without a node holds the stream
    let stream = sim.wall_sim().sst().map(|m| m.ambient);
    if let Some(amb) = stream {
        let cells = level.n_patches() * PATCH_CELLS;
        let (mut k, mut dist, mut rest) = (vec![amb.k; cells], vec![0.0f32; cells], vec![0.0f64; 2 * cells]);
        for p in 0..level.n_patches() {
            rest[(2 * p + comp::SST_OMEGA) * PATCH_CELLS..][..PATCH_CELLS].fill(amb.omega);
        }
        for i in 0..n.iter().product::<usize>() {
            let c = [i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1])].map(|v| v as i64);
            dist[slot(c) as usize] = sim.wall_sim().sa_cell_distance(c).expect("the model is on");
        }
        let ws = sim.wall_sim();
        let (rk, rw, rs, rd) = (ws.turbulent_energy(), ws.specific_dissipation(), ws.sst_limit(), ws.sa_distances());
        for (b, &s) in table.storage.iter().enumerate() {
            if s >= 0 {
                let (p, c) = ((s as usize) / PATCH_CELLS, (s as usize) % PATCH_CELLS);
                k[s as usize] = rk[b];
                rest[(2 * p + comp::SST_OMEGA) * PATCH_CELLS + c] = rw[b];
                rest[(2 * p + comp::SST_SF) * PATCH_CELLS + c] = rs[b];
                if table.table_of[b] < 0 {
                    assert_eq!(f64::from(dist[s as usize]), rd[b], "{}: the distance of node {b}", case.name);
                }
            }
        }
        level.set_sa(Some((k, dist))).map_err(|e| e.to_string())?;
        level.set_sst(Some(rest)).map_err(|e| e.to_string())?;
        // (the strength of the shielding is a constant of the kernels)
        base.sa = match sim.wall_sim().sst().and_then(|m| m.shield) {
            None => comp::SA_SST,
            Some(c) if c == lbm_wall::sst::C_SHIELD_ALIGNED => comp::SA_SST_DDES,
            Some(c) => return Err(format!("the kernels have no shielding of the strength {c}")),
        };
        base.sa_scale = 1.0;
        (base.sst_k, base.sst_omega, base.sst_cd) = (amb.k, amb.omega, amb.cd_min);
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
    if stream.is_some() {
        let ws = sim.wall_sim();
        for (buf, of) in [
            (LBM_WALL_COMP_BUF_NT, ws.turbulent_energy()),
            (LBM_WALL_COMP_BUF_OMEGA, ws.specific_dissipation()),
            (LBM_WALL_COMP_BUF_SF, ws.sst_limit()),
        ] {
            let v: Vec<f64> = table.node.iter().map(|&b| of[b as usize]).collect();
            wall.set(&mut level, &prm, buf, &v).map_err(err)?;
        }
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
    assert_eq!(a.len(), b.len());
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
    // the k-omega SST model: k in the place of nu~, and omega and S F2
    let sst = comp::is_sst(run.prm.comp.sa);
    let wsst = sst.then(|| [get(run, LBM_WALL_COMP_BUF_OMEGA), get(run, LBM_WALL_COMP_BUF_SF)]);
    let ws = sim.wall_sim();
    let rnt = if sst { ws.turbulent_energy() } else { ws.nu_tilde() };
    let rsst = [ws.specific_dissipation(), ws.sst_limit()];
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
        if let Some(wsst) = &wsst {
            for (row, what) in [(comp::SST_OMEGA, "omega"), (comp::SST_SF, "S F2")] {
                let x = if k == 2 {
                    wsst[row][t.table_of[b] as usize]
                } else {
                    let s = t.storage[b] as usize;
                    run.level.sst_fields().expect("the fields of the level")[(2 * (s / PATCH_CELLS) + row) * PATCH_CELLS + s % PATCH_CELLS]
                };
                if x.to_bits() != rsst[row][b].to_bits() {
                    d.nt[k] += 1;
                    note(&mut d, b, k, what);
                }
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
    if let (Some(c), Some(g)) = (run.level.sst_fields(), host.sst_fields()) {
        out.push(("level omega and S F2", bits_differ(c, g)));
        let n = bits_differ(run.level.sst_copies().expect("copies"), host.sst_copies().expect("copies"));
        out.push(("level copies of omega and nu_t", n));
        for (name, buf) in [("omega", LBM_WALL_COMP_BUF_OMEGA), ("S F2", LBM_WALL_COMP_BUF_SF)] {
            let c = run.wall.get(&mut run.level, &run.prm, buf).expect("cpu get");
            let g = gwall.get(glevel, buf).expect("gpu get");
            out.push((name, bits_differ(&c, &g)));
        }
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
    let model: &[i32] = match run.prm.comp.sa {
        comp::SA_OFF => &[],
        comp::SA_SST | comp::SA_SST_DDES => &[LBM_WALL_COMP_BUF_NT, LBM_WALL_COMP_BUF_OMEGA, LBM_WALL_COMP_BUF_SF],
        _ => &[LBM_WALL_COMP_BUF_NT],
    };
    for buf in [LBM_WALL_COMP_BUF_A, LBM_WALL_COMP_BUF_M].into_iter().chain(model.iter().copied()) {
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
    started_sa_outer(mesh, n, s, accel, warm, (SaOuter::Rans, ref_params(0.0).base.nu), start)
}

/// [`started_sa_from`] with the model's length in `outer` and the viscosity `nu`.
fn started_sa_outer(
    mesh: &TriMesh,
    n: [usize; 3],
    s: u32,
    accel: [f64; 3],
    warm: usize,
    (outer, nu): (SaOuter, f64),
    start: impl Fn(f64, f64) -> f64 + 'static,
) -> CompWallSim {
    let mut par = ref_params(0.0);
    par.base.nu = nu;
    let size = n.map(|v| v as f64);
    let mut sim = WallSim::new(geometry(mesh, n, s, [0.0; 3]), par.base, FP, wall_model());
    sim.set_wall_model_variant(WallModelVariant::SURFEL);
    let surface = std::sync::Arc::new(Surface::new(mesh, SurfaceOptions::default()));
    let dist = move |x: [f64; 3]| surface.distance(vec3(x[0], x[1], x[2])).abs().max(0.25);
    sim.set_spalart_allmaras(Some(SpalartAllmaras {
        distance: Box::new(dist.clone()),
        free_stream: 3.0,
        outer,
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
    v.extend(ddes_cases());
    v
}

/// Cases of the DDES with the aligned shielding (`docs/spec/turbulence.md` 3.2): a small
/// viscosity and a `nu~` of 10 to 60 times it, so that the shielding is closed in a part of
/// the cells away from the wall nodes and open or opening in others.
fn ddes_cases() -> Vec<Case> {
    let outer = (SaOuter::DdesAligned, 2e-5);
    let start = |nu: f64, d: f64| nu * (3.0 + 10.0 * d.min(6.0));
    let mut v = Vec::new();
    let (mesh, n, t) = channel_mesh(1, 2, 16);
    let sim = started_sa_outer(&mesh, n, 1, t.map(|x| 2e-5 * x), 6, outer, start);
    v.push(Case { name: "channel tan 1/2, SA-DDES", sim });
    let sim = started_sa_outer(&sphere_mesh(16, 4.3), [16; 3], 2, [1e-5, 0.0, 0.0], 4, outer, start);
    v.push(Case { name: "sphere s = 2, SA-DDES", sim });
    let sim = started_sa_outer(&wedge_mesh(), WEDGE_BOX, 4, [2e-5, 0.0, 0.0], 4, outer, start);
    v.push(Case { name: "wedge s = 4 (split cells), SA-DDES", sim });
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
    let mut seen_fd = [0usize; 3];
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
            if matches!(sim.wall_sim().spalart_allmaras(), Some(m) if m.outer == SaOuter::DdesAligned) {
                let mut fd = [0usize; 3];
                for &v in sim.wall_sim().shielding() {
                    fd[if v < 1e-6 { 0 } else if v > 1.0 - 1e-6 { 2 } else { 1 }] += 1;
                }
                for k in 0..3 {
                    seen_fd[k] += fd[k];
                }
                tee(&mut out, &format!("    nodes with f_d = 0, between, 1 in the last step: {fd:?}"));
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
    // the shielding closed, opening and open
    assert!(seen_fd.iter().all(|&c| c > 0), "nodes by f_d (0, between, 1): {seen_fd:?}");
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
    let int = ri.prm.comp.storage != rf.prm.comp.storage;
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
        df = df.max((value_of(int, *x) - value_of(false, *y)).abs());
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

/// Changes the stored energy of every cell of the level by up to 2.2e-16 (256 units of 2^-60).
fn shake(r: &mut Run) {
    let mut k = 1u64;
    for v in r.level.e_mut() {
        k = k.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        if *v != i64::MIN {
            *v += (k >> 55) as i64 - 256;
        }
    }
}

/// The Spalart-Allmaras model on the integer path (turbulence.md 9.7): `nu~` stays fp64 and the
/// collision takes the model's eddy viscosity through `nu + nu_t`. On two F buffers and on one,
/// the GPU gives the CPU's bits after each of 15 steps (`nu~` among them), the range record
/// stays empty, `nu~` has moved, and the result stays within rounding of the fp64 path from the
/// same state. What rounding does is measured: a second fp64 level starts with its energies
/// changed in the last place (`shake`). The sphere has cells with next to no volume that turn
/// this into 1e-10 of the entropy variable.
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
            let mut rs = run_of_in(&case, layout, false).expect("shaken fp64 level");
            shake(&mut rs);
            let start: Vec<f64> = ri.level.nu_tilde().expect("nu~").to_vec();
            let mut g = if gpu { Some(gpu_of(&mut ri, layout)) } else { None };
            let mut first = None;
            for step in 1..=15 {
                ri.step();
                rf.step();
                rs.step();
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
            let (sf, se, sa) = int_against_fp64(&mut rs, &mut rf);
            let ok = first.is_none()
                && range == 0
                && df < (10.0 * sf).max(1e-12)
                && de < (10.0 * se).max(1e-11)
                && da < (10.0 * sa).max(1e-11)
                && dn < 1e-10
                && 2 * moved > start.len();
            tee(
                &mut out,
                &format!(
                    "{} [{layout:?}]: GPU {}, range record {range:#x}, nu~ moved in {moved} of {} cells, against fp64 \
                     |df| {df:.2e}, |E| {de:.2e}, |A| {da:.2e}, |nu~| {dn:.2e} (a shaken fp64 level {sf:.0e}, {se:.0e}, {sa:.0e})",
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

// ---------------------------------------------------------------- wall columns (wall_column.md)

const COLUMN_HEIGHT: f64 = 3.0;

/// The columns of a run as the kernels have them, and the reference beside them with the same
/// values of the cells.
struct Columns {
    reference: WallColumns,
    table: ColumnTable,
    cpu: CpuColumns,
    /// The list of their cells.
    refs: Vec<i64>,
    first: bool,
}

fn columns_of(sim: &CompWallSim) -> WallColumns {
    columns_with(sim, sim.wall_sim().sst().map(|m| m.ambient))
}

/// With the k-omega SST model in the rows where `sst` has its stream.
fn columns_with(sim: &CompWallSim, sst: Option<lbm_wall::sst::Ambient>) -> WallColumns {
    let fluid = ColumnFluid::Compressible(*sim.params());
    let c = WallColumns::new(
        sim.wall_sim().geometry(),
        fluid,
        ColumnOptions { height: COLUMN_HEIGHT, first: 0.05, grow: 1.3, free_stream: 3.0, sst },
    );
    assert!(c.n_under() > 0, "columns stand on the walls");
    c
}

impl Columns {
    fn new(run: &mut Run, sim: &CompWallSim) -> Self {
        run.prm.comp.sigma_dist = COLUMN_HEIGHT;
        let reference = columns_of(sim);
        let node = |b: u32| run.table.table_of[b as usize];
        let split = reference.split(&vec![Held::Own; reference.cells().len()], |b| u32::try_from(node(b)).ok());
        assert!(split.cells.iter().enumerate().all(|(i, &c)| i == c as usize), "one device has the cells in their order");
        assert_eq!((split.with_f, split.copies), (reference.n_under(), 0));
        assert!(split.sites_away().is_empty() && split.table.ring.iter().all(|&r| r == 0));
        // the list: every cell the columns read, those under them first
        let refs: Vec<i64> = reference
            .cells()
            .iter()
            .map(|c| match node(c.node) {
                i if i >= 0 => -1 - i,
                _ => run.table.storage[c.node as usize],
            })
            .collect();
        run.wall.set_cells(&refs).expect("the list of the cells");
        let cpu = CpuColumns::new(&split.table).expect("columns");
        Columns { reference, table: split.table, cpu, refs, first: true }
    }

    /// The step of the kernels, and of the reference from the same values: the rows agree.
    fn advance(&mut self) {
        // two ranges of every loop
        let run = |n: u64, range: &(dyn Fn(u64, u64) -> Result<(), KernelError> + Sync)| range(0, n / 3).and_then(|()| range(n / 3, n));
        self.cpu.step(self.first, run).expect("step");
        let values = self.values();
        assert_eq!(self.reference.step(values.as_chunks().0), !self.first, "the first step gives nothing");
        assert_eq!(bits_differ(&self.rows(), self.reference.state()), 0, "the rows of the kernels and of the reference");
        self.first = false;
    }

    fn values(&self) -> Vec<f64> {
        let mut v = vec![0.0; self.refs.len() * CELL_VALUES];
        self.cpu.values(&numbers(self.refs.len()), &mut v).expect("values");
        v
    }

    fn rows(&self) -> Vec<f64> {
        let n = self.cpu.counts().sites;
        let mut v = vec![0.0; n * self.table.row_len()];
        self.cpu.rows(&numbers(n), &mut v).expect("rows");
        v
    }
}

fn numbers(n: usize) -> Vec<u32> {
    (0..n as u32).collect()
}

/// [`CpuCompWall::step`] with the columns after stage MACRO; `gpu` takes the same step from its
/// own cells. Returns how many of its numbers differ.
fn column_step(
    run: &mut Run,
    cols: &mut Columns,
    mut gpu: Option<&mut (GpuCompLevel, GpuCompWall, GpuColumns)>,
) -> Vec<(&'static str, usize)> {
    let (prm, n, under, first) = (run.prm, cols.refs.len() as u64, cols.reference.n_under() as u64, cols.first);
    let p = &prm.comp;
    run.level.macro_pass(p, 8, true).expect("macro");
    run.wall.stage(&mut run.level, LBM_WALL_COMP_STAGE_MACRO, &prm).expect("MACRO");
    // in two pieces: a range of the list is a range of the values
    run.wall.get_cells(&mut run.level, &prm, 0..n / 3, &mut cols.cpu).expect("get");
    run.wall.get_cells(&mut run.level, &prm, n / 3..n, &mut cols.cpu).expect("get");
    cols.advance();
    if !first {
        let mass = |run: &mut Run| -> Vec<i64> {
            let f = run.wall.get_slots(&mut run.level, &prm, LBM_WALL_COMP_BUF_F).expect("F");
            f.chunks(Q).map(|f| f.iter().map(|&v| v as i64).sum()).collect()
        };
        let before = p.int_arithmetic().then(|| mass(run));
        run.wall.put_cells(&mut run.level, &prm, 0..under / 2, true, &cols.cpu).expect("put");
        run.wall.put_cells(&mut run.level, &prm, under / 2..under, true, &cols.cpu).expect("put");
        if let Some(before) = before {
            assert!(before == mass(run), "the integers keep the mass of every node to the last unit");
        }
    }
    run.wall.put_stress(&cols.cpu).expect("stress");
    let mut differ = Vec::new();
    if let Some((gl, gw, gc)) = gpu.as_deref_mut() {
        gl.macro_pass(p, true).expect("macro");
        gw.stage(gl, LBM_WALL_COMP_STAGE_MACRO, &prm).expect("MACRO");
        // all queued behind each other on the level's stream
        let stream = Stream::of(gl).expect("stream");
        gw.get_cells(gl, &prm, 0..n, gc).expect("get");
        gc.step(stream, first).expect("step");
        if !first {
            gw.put_cells(gl, &prm, 0..under, true, gc).expect("put");
        }
        gw.put_stress(stream, gc).expect("stress");
        let (c, mut values, mut rows) = (*gc.counts(), cols.values(), cols.rows());
        gc.values(stream, &numbers(c.cells), &mut values).expect("values");
        gc.rows(stream, &numbers(c.sites), &mut rows).expect("rows");
        let (cells, walls) = (numbers(c.under), numbers(c.walls));
        let mine = (cols.cpu.given(&cells).expect("given"), cols.cpu.friction(&walls).expect("friction"));
        let other = (gc.given(stream, &cells).expect("given"), gc.friction(stream, &walls).expect("friction"));
        for (what, n) in [
            ("values of the cells", bits_differ(&values, &cols.values())),
            ("rows", bits_differ(&rows, &cols.rows())),
            ("what the cells get", if first { 0 } else { bits_differ(mine.0.as_flattened(), other.0.as_flattened()) }),
            ("wall stress", bits_differ(mine.1.as_flattened(), other.1.as_flattened())),
        ] {
            if n > 0 {
                differ.push((what, n));
            }
        }
    }
    for s in &BEFORE_COLLISION[1..] {
        run.wall.stage(&mut run.level, *s, &prm).expect("stage");
    }
    run.level.collide_pass(p, 8).expect("collide");
    run.wall.stage(&mut run.level, LBM_WALL_COMP_STAGE_FLUX, &prm).expect("FLUX");
    run.level.flux_pass(p, 8).expect("flux");
    run.wall.stage(&mut run.level, LBM_WALL_COMP_STAGE_ENERGY, &prm).expect("ENERGY");
    run.level.energy_pass(p, 8).expect("energy");
    run.level.swap();
    run.wall.stage(&mut run.level, LBM_WALL_COMP_STAGE_SWAP, &prm).expect("SWAP");
    if let Some((gl, gw, _)) = gpu {
        for s in &BEFORE_COLLISION[1..] {
            gw.stage(gl, *s, &prm).expect("stage");
        }
        gl.collide_pass(p).expect("collide");
        gw.stage(gl, LBM_WALL_COMP_STAGE_FLUX, &prm).expect("FLUX");
        gl.flux_pass(p).expect("flux");
        gw.stage(gl, LBM_WALL_COMP_STAGE_ENERGY, &prm).expect("ENERGY");
        gl.energy_pass(p).expect("energy");
        gl.swap().expect("swap");
        gw.stage(gl, LBM_WALL_COMP_STAGE_SWAP, &prm).expect("SWAP");
    }
    differ
}

/// Edge of the box and radius, in cells, of the sphere of the cases with columns. Over the reach
/// of a column of [`COLUMN_HEIGHT`] cells its wall turns by about a third of a radian, so that
/// the rule of the turning wall (`docs/spec/wall_column.md` 3.8) takes a part of the columns
/// away and the others have wall ends beside them on a bent wall (3.6). On the sphere of 4.3
/// cells of the model's cases no column stands.
const COLUMN_SPHERE: (usize, f64) = (40, 12.3);

/// The cases with columns: the walls of the model's cases with room for them, and the sphere
/// of [`COLUMN_SPHERE`].
fn column_cases() -> Vec<Case> {
    let (n, r) = COLUMN_SPHERE;
    let mut v: Vec<Case> = sa_cases().into_iter().filter(|c| !c.name.contains("narrow") && !c.name.contains("sphere")).collect();
    v.push(Case { name: "sphere of 12.3 cells, SA", sim: started_sa(&sphere_mesh(n, r), [n; 3], 2, [1e-5, 0.0, 0.0], 4) });
    v
}

/// The wall columns in the kernels (`docs/spec/wall_column.md`): the cells read, the changes put
/// back, the given wall stress and the collision without stress memory give the bits of
/// `CompWallSim` with the same columns, on two F buffers and on one, for 12 steps.
#[test]
fn the_wall_columns_give_the_bits_of_the_reference() {
    let mut out = out_file("wall_column_kernel.txt");
    tee(&mut out, "wall columns: kernels (CPU) against CompWallSim, 12 steps");
    let mut failed = Vec::new();
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in column_cases().into_iter().chain(sst_column_cases()) {
            let mut run = run_of(&case, layout).expect("level");
            let mut cols = Columns::new(&mut run, &case.sim);
            if case.name.starts_with("sphere") {
                let (with, without) = (cols.reference.sites.len(), cols.reference.skipped);
                assert!(4 * with > without && 8 * without > with, "{}: {with} columns, {without} walls without one", case.name);
            }
            let mut sim = case.sim;
            let own = columns_of(&sim);
            sim.set_columns(Some(own));
            let mut first: Option<(usize, Diff)> = None;
            for step in 1..=12 {
                sim.step();
                run.advance_force();
                column_step(&mut run, &mut cols, None);
                let d = compare(&mut run, &sim);
                if d.total() > 0 && first.is_none() {
                    first = Some((step, d));
                }
            }
            tee(
                &mut out,
                &format!(
                    "{} [{layout:?}]: {} columns, {} cells under them, first difference {first:?}",
                    case.name,
                    cols.reference.sites.len(),
                    cols.reference.n_under()
                ),
            );
            if first.is_some() {
                failed.push(case.name);
            }
        }
    }
    assert!(failed.is_empty(), "cases with differences: {failed:?}");
}

/// The columns cut to three devices, with cells and wall nodes spread among them without order
/// and in slabs: with the values of the cells and the rows of the columns that a device takes from others at
/// the start of a step, every device has the bits of one that solves all, on the CPU and on the
/// GPU; and that one has the bits of the reference. With the Spalart-Allmaras model in the rows,
/// and with the k-omega SST model (`docs/spec/turbulence.md` 14.5).
#[test]
fn the_columns_of_several_devices_are_those_of_one() {
    const DEVICES: usize = 3;
    let gpu = lbm_kernels::gpu_count().unwrap_or(0) > 0;
    let mut out = out_file("wall_column_split.txt");
    tee(&mut out, &format!("wall columns of {DEVICES} devices against one, GPU {}", if gpu { "on" } else { "missing" }));
    let all = |n: u64, range: &(dyn Fn(u64, u64) -> Result<(), KernelError> + Sync)| range(0, n);
    let mut read = 0;
    let cases = || column_cases().into_iter().map(|c| (c, false)).chain(column_cases().into_iter().map(|c| (c, true)));
    for (sst, (case, slabs)) in [false, true].into_iter().flat_map(|sst| cases().map(move |c| (sst, c))) {
        let stream = sst.then_some(lbm_wall::sst::Ambient { k: 1.0e-4, omega: 0.02, cd_min: 1.0e-12 });
        let mut whole = columns_with(&case.sim, stream);
        let n = whole.cells().len();
        let long = whole.cells().iter().map(|c| c.cell[0]).max().unwrap_or(0) + 1;
        // blocks of four cells, as patches, and loose ones
        let place = |c: [i32; 3]| (c[0] / 4 * 7 + c[1] / 4 * 3 + c[2] / 4 * 5) as usize;
        let holds = |d: usize, i: usize| {
            let c = whole.cells()[i].cell;
            if slabs {
                // how far the cell lies from the device's slab
                let (lo, hi) = (long * d as i32 / DEVICES as i32, long * (d as i32 + 1) / DEVICES as i32);
                return match (lo - c[0]).max(c[0] - hi + 1) {
                    ..1 => Held::Own,
                    1 => Held::Again,
                    2 => Held::Copy,
                    _ => Held::Away,
                };
            }
            let p = place(c);
            match (p + d) % DEVICES {
                0 => Held::Own,
                _ if (i * 31 + d).is_multiple_of(11) => Held::Away,
                _ if (p / DEVICES + d).is_multiple_of(4) => Held::Again,
                _ if (p / DEVICES + d) % 4 == 1 => Held::Copy,
                _ => Held::Away,
            }
        };
        let one = whole.split(&vec![Held::Own; n], Some);
        let mut one_dev = CpuColumns::new(&one.table).expect("one device");
        let parts: Vec<_> = (0..DEVICES)
            .map(|d| {
                let held: Vec<Held> = (0..n).map(|i| holds(d, i)).collect();
                let nodes: std::collections::HashSet<u32> =
                    whole.cells().iter().zip(&held).filter(|v| *v.1 != Held::Away).map(|v| v.0.node).collect();
                whole.split(&held, |b| (if slabs { nodes.contains(&b) } else { b as usize % 5 == d || b % 7 == 0 }).then_some(b))
            })
            .collect();
        let mut cpu: Vec<_> = parts.iter().map(|p| CpuColumns::new(&p.table).expect("a device")).collect();
        let mut dev: Vec<_> =
            parts.iter().filter(|_| gpu).map(|p| GpuColumns::new(0, &p.table).expect("a device")).collect();
        let len = one.table.row_len();
        for step in 0..10 {
            let first = step == 0;
            // a flow that changes from cell to cell and from step to step
            let values: Vec<f64> = (0..n)
                .flat_map(|i| {
                    let c = whole.cells()[i].cell.map(f64::from);
                    let w = |a: f64, b: f64| (a * c[0] + b * c[1] + 0.3 * c[2] + 0.2 * f64::from(step)).sin();
                    let v = [0.01 * w(0.2, 0.4), 0.05 + 0.02 * w(0.3, 0.1), 0.02 * w(0.1, 0.5), 0.01 * w(0.4, 0.2)];
                    // nu~, or k and omega
                    let omega = if sst { 0.02 * (2.0 + w(0.3, 0.6)) } else { 0.0 };
                    [v[0], v[1], v[2], v[3], 1.0 + 0.02 * w(0.2, 0.2), 1e-4 * (2.0 + w(0.5, 0.3)), omega]
                })
                .collect();
            let sites = numbers(one.sites.len());
            let mut before = vec![0.0; sites.len() * len];
            one_dev.rows(&sites, &mut before).expect("rows");
            one_dev.set_values(&numbers(n), &values).expect("values");
            one_dev.step(first, all).expect("step");
            let mut after = before.clone();
            one_dev.rows(&sites, &mut after).expect("rows");
            // the reference from the same values
            let name = format!("{}{}, step {step}", case.name, if sst { " with k-omega SST" } else { "" });
            assert_eq!(whole.step(values.as_chunks().0), !first, "the first step gives nothing");
            assert_eq!(bits_differ(&after, whole.state()), 0, "{name}: the rows of the kernels and of the reference");
            if !first {
                let given = one_dev.given(&numbers(one.with_f)).expect("given");
                let differing = bits_differ(given.as_flattened(), whole.back().as_flattened());
                assert_eq!(differing, 0, "{name}: what the cells get, kernels and reference");
            }
            for (d, p) in parts.iter().enumerate() {
                let local = numbers(p.cells.len());
                let own: Vec<f64> = p.cells.iter().flat_map(|&c| values[c as usize * CELL_VALUES..][..CELL_VALUES].to_vec()).collect();
                let away = p.sites_away();
                let rows = |of: &[f64], which: &[u32]| -> Vec<f64> {
                    which.iter().flat_map(|&s| of[p.sites[s as usize] as usize * len..][..len].to_vec()).collect()
                };
                let solved: Vec<u32> = (0..p.sites.len() as u32).filter(|&s| p.table.ring[s as usize] <= 2).collect();
                let gets = numbers(p.with_f + p.copies);
                let want = (
                    one_dev.given(&gets.iter().map(|&i| p.cells[i as usize]).collect::<Vec<_>>()).expect("given"),
                    {
                        // the nodes have their own numbers in the table of one device
                        let at: Vec<u32> = p
                            .table
                            .wall_node
                            .iter()
                            .map(|b| one.table.wall_node.binary_search(b).expect("a wall node") as u32)
                            .collect();
                        one_dev.friction(&at).expect("friction")
                    },
                );
                let walls = numbers(p.table.wall_node.len());
                let check = |who: &str, got: &[f64], given: &[[f64; CELL_BACK]], friction: &[[f64; 4]]| {
                    let name = format!("{name}, device {d} of {who}");
                    assert_eq!(bits_differ(got, &rows(&after, &solved)), 0, "{name}: rows");
                    if !first {
                        assert_eq!(bits_differ(given.as_flattened(), want.0.as_flattened()), 0, "{name}: what the cells get");
                    }
                    assert_eq!(bits_differ(friction.as_flattened(), want.1.as_flattened()), 0, "{name}: wall stress");
                };
                let mut got = vec![0.0; solved.len() * len];
                let c = &mut cpu[d];
                c.set_values(&local, &own).expect("values");
                if !first {
                    c.set_rows(&away, &rows(&before, &away)).expect("rows");
                }
                c.step(first, all).expect("step");
                c.rows(&solved, &mut got).expect("rows");
                check("the CPU", &got, &c.given(&gets).expect("given"), &c.friction(&walls).expect("friction"));
                if let Some(g) = dev.get_mut(d) {
                    let s = Stream::DEFAULT;
                    g.set_values(s, &local, &own).expect("values");
                    if !first {
                        g.set_rows(s, &away, &rows(&before, &away)).expect("rows");
                    }
                    g.step(s, first).expect("step");
                    g.rows(s, &solved, &mut got).expect("rows");
                    check("the GPU", &got, &g.given(s, &gets).expect("given"), &g.friction(s, &walls).expect("friction"));
                }
            }
        }
        read += parts.iter().map(|p| p.sites_away().len()).sum::<usize>();
        let count = |p: &ColumnSplit| (p.sites.len(), p.sites_away().len(), p.cells.len(), p.with_f, p.copies);
        tee(
            &mut out,
            &format!(
                "{}{}{}: {} columns, {} cells, {} under them; devices (columns, only read; cells, stepped, copies) {:?}",
                case.name,
                if sst { " with k-omega SST" } else { "" },
                if slabs { " in slabs" } else { "" },
                one.sites.len(),
                n,
                one.with_f,
                parts.iter().map(count).collect::<Vec<_>>()
            ),
        );
    }
    assert!(read > 0, "no device reads columns that another one solves");
}

/// The same on fp64 slots and on the integer path: the GPU gives the CPU's bits, the integers
/// keep the mass of every node, leave the range record empty and stay within rounding of fp64.
/// What rounding does is measured as in the tests of the models: a second fp64 run starts with
/// its energies changed in the last place (`shake`).
#[test]
fn the_wall_columns_gpu_equals_cpu() {
    let gpu = lbm_kernels::gpu_count().unwrap_or(0) > 0;
    let mut out = out_file("wall_column_kernel_gpu.txt");
    tee(&mut out, &format!("wall columns: 12 steps, GPU {}", if gpu { "on" } else { "missing" }));
    let mut failed = Vec::new();
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in column_cases().into_iter().chain(sst_column_cases()) {
            type Both = (Run, Columns, Option<(GpuCompLevel, GpuCompWall, GpuColumns)>);
            let mut runs: Vec<Both> = [false, true]
                .map(|int| {
                    let mut run = run_of_in(&case, layout, int).expect("level");
                    let cols = Columns::new(&mut run, &case.sim);
                    let g = gpu.then(|| {
                        let (gl, gw) = gpu_of(&mut run, layout);
                        let mut g = (gl, gw, GpuColumns::new(0, &cols.table).expect("columns"));
                        g.1.set_cells(&cols.refs).expect("the list of the cells");
                        g
                    });
                    (run, cols, g)
                })
                .into();
            let mut shaken = run_of_in(&case, layout, false).expect("shaken fp64 level");
            let mut shaken_cols = Columns::new(&mut shaken, &case.sim);
            shake(&mut shaken);
            let mut first = None;
            for step in 1..=12 {
                shaken.advance_force();
                column_step(&mut shaken, &mut shaken_cols, None);
                for (run, cols, g) in &mut runs {
                    run.advance_force();
                    let differ = column_step(run, cols, g.as_mut());
                    let Some((gl, gw, _)) = g.as_mut() else { continue };
                    let mut d = gpu_differences(run, gl, gw);
                    d.extend(differ);
                    if run.prm.comp.int_arithmetic() && gl.range_record().expect("range") != run.level.range_record() {
                        d.push(("range record", 1));
                    }
                    if !d.is_empty() && first.is_none() {
                        first = Some((step, run.prm.comp.int_arithmetic(), d));
                    }
                }
            }
            let (mut ri, mut rf) = (runs.pop().expect("two").0, runs.pop().expect("two").0);
            let range = ri.level.range_record();
            let (df, de, da) = int_against_fp64(&mut ri, &mut rf);
            let dn = nt_against_fp64(&mut ri, &mut rf);
            let (sf, se, sa) = int_against_fp64(&mut shaken, &mut rf);
            let sn = nt_against_fp64(&mut shaken, &mut rf);
            tee(
                &mut out,
                &format!(
                    "{} [{layout:?}]: GPU first difference {first:?}, range record {range:#x}, integers against fp64 \
                     |df| {df:.2e}, |E| {de:.2e}, |A| {da:.2e}, |nu~| {dn:.2e} \
                     (a shaken fp64 level {sf:.0e}, {se:.0e}, {sa:.0e}, {sn:.0e})",
                    case.name
                ),
            );
            let near = df <= (10.0 * sf).max(1e-12)
                && de <= (10.0 * se).max(1e-11)
                && da <= (10.0 * sa).max(1e-11)
                && dn <= (10.0 * sn).max(1e-10);
            if first.is_some() || range != 0 || !near {
                failed.push(case.name);
            }
        }
    }
    assert!(failed.is_empty(), "failed: {failed:?}");
}

// ---------------------------------------------------------------- k-omega SST model (turbulence.md 14)

/// The stream of the SST cases: `k`, `omega` and the floor of the cross diffusion.
const SST_STREAM: lbm_wall::sst::Ambient = lbm_wall::sst::Ambient { k: 1.0e-7, omega: 2.0e-3, cd_min: 1.0e-12 };

/// The stepper of [`started_sa`] with the k-omega SST model in the place of the Spalart-Allmaras
/// model: `[k, omega]` start from `start(nu, wall distance)` with a wave on them.
fn started_sst(
    mesh: &TriMesh,
    n: [usize; 3],
    s: u32,
    accel: [f64; 3],
    warm: usize,
    start: impl Fn(f64, f64) -> [f64; 2] + 'static,
) -> CompWallSim {
    started_sst_with(mesh, n, s, accel, warm, None, start)
}

/// [`started_sst`], and with `ddes = Some(nu)` the model as a DDES with the kernels' strength
/// of the shielding in a fluid of the viscosity `nu`.
fn started_sst_with(
    mesh: &TriMesh,
    n: [usize; 3],
    s: u32,
    accel: [f64; 3],
    warm: usize,
    ddes: Option<f64>,
    start: impl Fn(f64, f64) -> [f64; 2] + 'static,
) -> CompWallSim {
    let mut par = ref_params(0.0);
    if let Some(nu) = ddes {
        par.base.nu = nu;
    }
    let shield = ddes.map(|_| lbm_wall::sst::C_SHIELD_ALIGNED);
    let size = n.map(|v| v as f64);
    let mut sim = WallSim::new(geometry(mesh, n, s, [0.0; 3]), par.base, FP, wall_model());
    sim.set_wall_model_variant(WallModelVariant::SURFEL);
    let surface = std::sync::Arc::new(Surface::new(mesh, SurfaceOptions::default()));
    let dist = move |x: [f64; 3]| surface.distance(vec3(x[0], x[1], x[2])).abs().max(0.25);
    sim.set_sst(Some(MenterSst { distance: Box::new(dist.clone()), ambient: SST_STREAM, shield }));
    let (tau, nu) = (std::f64::consts::TAU, par.base.nu);
    sim.set_sst_values(move |x| {
        let wave = (tau * x[0] / size[0]).sin() * (tau * x[1] / size[1]).cos();
        let [k, w] = start(nu, dist(x));
        [k * (1.0 + 0.3 * wave), w * (1.0 - 0.2 * wave)]
    });
    warmed(CompWallSim::new(sim, par), size, accel, warm)
}

/// `[k, omega]` of a log layer with the friction velocity 0.02 at the wall distance `d`.
fn log_layer(nu: f64, d: f64) -> [f64; 2] {
    lbm_wall::sst::wall_values(nu, 4.0e-4, d)
}

/// The walls of [`sa_cases`] with the k-omega SST model.
fn sst_cases() -> Vec<Case> {
    let mut v = Vec::new();
    // 5.4 cells between the walls: every cell is a table node or a ring cell
    let (mesh, n, t) = channel_mesh(1, 2, 8);
    v.push(Case { name: "narrow channel tan 1/2, SST", sim: started_sst(&mesh, n, 1, t.map(|x| 2e-5 * x), 6, log_layer) });
    // 10.7 cells: cells of the ordinary pass in the middle
    let (mesh, n, t) = channel_mesh(1, 2, 16);
    v.push(Case { name: "channel tan 1/2, SST", sim: started_sst(&mesh, n, 1, t.map(|x| 2e-5 * x), 6, log_layer) });
    v.push(Case { name: "sphere s = 2, SST", sim: started_sst(&sphere_mesh(16, 4.3), [16; 3], 2, [1e-5, 0.0, 0.0], 4, log_layer) });
    // an eddy viscosity whose diffusion numbers are above 1 / 12 away from the walls, so that
    // conduction and the model's diffusion read the cells two away
    let (mesh, n, t) = channel_mesh(1, 2, 16);
    let sim = started_sst(&mesh, n, 1, t.map(|x| 2e-5 * x), 6, |_, d| [1.0e-3 * d.min(4.5), 0.05]);
    let most = sim.wall_sim().sst_eddy_viscosity().iter().fold(0.0f64, |a, &v| a.max(v));
    assert!(most > 0.07, "an eddy viscosity up to {most} only");
    v.push(Case { name: "channel tan 1/2 with a high eddy viscosity, SST", sim });
    let sim = started_sst(&wedge_mesh(), WEDGE_BOX, 4, [2e-5, 0.0, 0.0], 4, log_layer);
    assert!(sim.wall_sim().geometry().split_cells > 0, "the wedge must have split cells");
    v.push(Case { name: "wedge s = 4 (split cells), SST", sim });
    v.extend(sst_ddes_cases());
    v
}

/// Cases of the SST model as a DDES (`docs/spec/turbulence.md` 14.7), as [`ddes_cases`]: a small
/// viscosity and an eddy viscosity `k / omega` of some 3 to 60 times it, so that the shielding
/// is closed in a part of the cells away from the wall nodes and open or opening in others, and
/// a rate `omega` that rises tenfold between 3 and 5 cells from the wall, so that the model's
/// length `sqrt(k) / (beta* omega)` is above the cell edge near the walls and below it away
/// from them.
fn sst_ddes_cases() -> Vec<Case> {
    const NU: f64 = 2e-5;
    let start = |nu: f64, d: f64| [0.02 * nu * (3.0 + 10.0 * d.min(6.0)), 0.02 + 0.18 * (0.5 * (d - 3.0)).clamp(0.0, 1.0)];
    let mut v = Vec::new();
    let (mesh, n, t) = channel_mesh(1, 2, 16);
    let sim = started_sst_with(&mesh, n, 1, t.map(|x| 2e-5 * x), 6, Some(NU), start);
    v.push(Case { name: "channel tan 1/2, SST-DDES", sim });
    let sim = started_sst_with(&sphere_mesh(16, 4.3), [16; 3], 2, [1e-5, 0.0, 0.0], 4, Some(NU), start);
    v.push(Case { name: "sphere s = 2, SST-DDES", sim });
    let sim = started_sst_with(&wedge_mesh(), WEDGE_BOX, 4, [2e-5, 0.0, 0.0], 4, Some(NU), start);
    v.push(Case { name: "wedge s = 4 (split cells), SST-DDES", sim });
    v
}

/// The SST cases with room for wall columns.
fn sst_column_cases() -> Vec<Case> {
    let (n, r) = COLUMN_SPHERE;
    let mut v: Vec<Case> = sst_cases().into_iter().filter(|c| !c.name.contains("narrow") && !c.name.contains("sphere")).collect();
    // (the log layer up to 8 cells from the wall: its eddy viscosity at the 22 cells of the
    // box's corners is beyond what the integer path takes)
    let sim = started_sst(&sphere_mesh(n, r), [n; 3], 2, [1e-5, 0.0, 0.0], 4, |nu, d| log_layer(nu, d.min(8.0)));
    v.push(Case { name: "sphere of 12.3 cells, SST", sim });
    v
}

/// The k-omega SST model in the kernels (`docs/spec/turbulence.md` 14.8, stage S4b): on two F
/// buffers and on one (AA), after each of 25 steps from the reference's state, `k`, `omega` and
/// `S F2` of every node have the reference's bits, beside every value of
/// [`compressible_wall_stages_give_the_bits_of_the_reference`]. A table node holds given values
/// (it sees a wall) or takes the upwind step, the ring cells take the cubic and the quadratic
/// step, and the cells of the ordinary pass the cubic one. The cases of the DDES (14.7, stage
/// S7) have nodes whose shielding function is 0, between and 1, and among the nodes where it is
/// above 0 such whose destruction of `k` has the length of the grid and such where the model's
/// length is the shorter one.
#[test]
fn the_sst_model_in_the_kernels_gives_the_bits_of_the_reference() {
    let mut out = out_file("s4_sst_kernel.txt");
    tee(&mut out, &format!("S4b: k-omega SST model in the kernels (CPU) against CompWallSim, {STEPS} steps"));
    let mut failed = Vec::new();
    let (mut seen, mut seen_ring, mut seen_ordinary) = ([0usize; 6], [0usize; 6], 0usize);
    let (mut seen_fd, mut seen_length) = ([0usize; 3], [0usize; 2]);
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in sst_cases() {
            let mut run = match run_of(&case, layout) {
                Ok(r) => r,
                Err(e) => {
                    tee(&mut out, &format!("{} [{layout:?}]: no level: {e}", case.name));
                    failed.push(case.name);
                    continue;
                }
            };
            assert!(run.comp.sa && run.comp.sst, "{}: a table without the model", case.name);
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
            let start: Vec<f64> = sim.wall_sim().turbulent_energy().to_vec();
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
            // the comparison is not empty: the two values are finite and have moved, and every
            // node has a total energy all along
            let ws = sim.wall_sim();
            let (k, w) = (ws.turbulent_energy(), ws.specific_dissipation());
            assert!(k.iter().all(|v| v.is_finite() && *v >= 0.0), "{}: k not finite", case.name);
            assert!(w.iter().all(|v| v.is_finite() && *v > 0.0), "{}: omega not finite", case.name);
            let moved = start.iter().zip(k).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert!(2 * moved > k.len(), "{}: k moved in {moved} of {} nodes", case.name, k.len());
            assert!(sim.totals().2.is_some() && sim.energy_failures() == 0, "{}: energy lost", case.name);
            let most = ws.sst_eddy_viscosity().iter().fold(0.0f64, |a, &v| a.max(v));
            tee(
                &mut out,
                &format!(
                    "{} [{layout:?}]: table nodes by class (given, curve, cubic, quadratic, upwind, near) {classes:?}, \
                     ring cells {:?}, ordinary cells {ordinary}; k moved in {moved} nodes, eddy viscosity up to {most:.3e}; \
                     differing values {}",
                    case.name,
                    &ring[2..5],
                    worst.total()
                ),
            );
            if ws.sst().is_some_and(|m| m.shield.is_some()) {
                // the shielding function of the last step, and where it is above 0 the model's
                // length against the two lengths of the grid (C_DES between them by F1)
                let (mut fd, mut length) = ([0usize; 3], [0usize; 2]);
                for (b, &v) in ws.shielding().iter().enumerate() {
                    fd[if v < 1e-6 { 0 } else if v > 1.0 - 1e-6 { 2 } else { 1 }] += 1;
                    let lr = k[b].sqrt() / (lbm_wall::sst::BETA_STAR * w[b]);
                    if v > 0.0 && lr > lbm_wall::sst::C_DES_1 {
                        length[0] += 1;
                    } else if v > 0.0 && lr < lbm_wall::sst::C_DES_2 {
                        length[1] += 1;
                    }
                }
                for i in 0..3 {
                    seen_fd[i] += fd[i];
                }
                for i in 0..2 {
                    seen_length[i] += length[i];
                }
                tee(
                    &mut out,
                    &format!(
                        "    nodes with f_d = 0, between, 1 in the last step: {fd:?}; of those above 0, the model's length above and \
                         below the grid's: {length:?}"
                    ),
                );
            }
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
            "all cases: table nodes by class {seen:?}, ring cells (cubic, quadratic, upwind) {:?}, ordinary cells {seen_ordinary}",
            &seen_ring[2..5]
        ),
    );
    assert!(seen[0] > 0 && seen[4] > 0, "table nodes by class {seen:?}");
    assert!(seen[1] + seen[5] == 0, "table nodes by class {seen:?}: the SST model has no curve and no near node");
    assert!(seen_ring[2] > 0 && seen_ring[3] > 0, "ring cells by class {seen_ring:?}");
    assert!(seen_ring[0] + seen_ring[1] + seen_ring[5] == 0, "ring cells by class {seen_ring:?}");
    assert!(seen_ordinary > 0, "no cell of the ordinary pass");
    tee(&mut out, &format!("DDES: nodes with f_d = 0, between, 1: {seen_fd:?}; model's length above, below the grid's: {seen_length:?}"));
    assert!(seen_fd.iter().all(|&c| c > 0), "the shielding function by value {seen_fd:?}");
    assert!(seen_length.iter().all(|&c| c > 0), "the lengths of the open nodes {seen_length:?}");
}

/// With the k-omega SST model the GPU gives the CPU's bits: every buffer of the level and of
/// the wall stages, the model's among them, after each of 15 steps, on two F buffers and on one
/// (AA).
#[test]
fn the_sst_model_in_the_kernels_gpu_equals_cpu() {
    if lbm_kernels::gpu_count().unwrap_or(0) == 0 {
        println!("no CUDA device: skipped");
        return;
    }
    let mut out = out_file("s4_sst_kernel_gpu.txt");
    tee(&mut out, "S4b: k-omega SST model in the kernels, GPU against CPU, 15 steps");
    let mut failed = Vec::new();
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in sst_cases() {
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

/// The rows of the level's SST fields: `omega` or `S F2` of every cell.
fn sst_row(fields: &[f64], row: usize) -> Vec<f64> {
    fields.chunks(2 * PATCH_CELLS).flat_map(|p| p[row * PATCH_CELLS..(row + 1) * PATCH_CELLS].iter().copied()).collect()
}

/// The wall stages and the cells on a level whose stored values of the SST model have a factor
/// (`sa_scale`, `docs/spec/turbulence.md` 14.8: level `l` stores `2^l omega` and `2^l S F2`, and
/// `k` as it is). A power of two scales without rounding, so the run with `sa_scale` 4 on four
/// times the stored rates has the bits of the run with `sa_scale` 1 in every population,
/// energy, entropy variable, macroscopic value and `k`, and four times its stored rates to the
/// bit: on fp64 slots and on the integer path, on two F buffers and on one (AA).
#[test]
fn the_wall_stages_take_the_level_factor_of_the_sst_model() {
    const SCALE: f64 = 4.0;
    const N_STEPS: usize = 10;
    let times = |v: &[f64]| v.iter().map(|x| x * SCALE).collect::<Vec<f64>>();
    let get = |r: &mut Run, buf: i32| r.wall.get(&mut r.level, &r.prm, buf).expect("get");
    let mut runs = 0;
    for case in sst_cases() {
        for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
            for int in [false, true] {
                let what = format!("{} [{layout:?}, {}]", case.name, if int { "integer path" } else { "fp64" });
                let mut a = run_of_in(&case, layout, int).unwrap_or_else(|e| panic!("{what}: {e}"));
                let mut b = run_of_in(&case, layout, int).unwrap_or_else(|e| panic!("{what}: {e}"));
                // the table nodes first: the first node of a cell lives in the level's fields
                let rates = [LBM_WALL_COMP_BUF_OMEGA, LBM_WALL_COMP_BUF_SF].map(|buf| (buf, get(&mut b, buf)));
                b.prm.comp.sa_scale = SCALE;
                for v in b.level.sst_fields_mut().expect("the model's fields") {
                    *v *= SCALE;
                }
                for (buf, nodes) in &rates {
                    b.wall.set(&mut b.level, &b.prm, *buf, &times(nodes)).expect("set");
                }
                let start = a.level.nu_tilde().expect("the model's fields").to_vec();
                let mut moved = 0;
                for step in 1..=N_STEPS {
                    a.step();
                    b.step();
                    let tag = format!("{what}, step {step}");
                    assert!(a.level.f_src_bits() == b.level.f_src_bits(), "{tag}: F");
                    assert!(a.level.e() == b.level.e(), "{tag}: E");
                    assert_eq!(bits_differ(a.level.a(), b.level.a()), 0, "{tag}: A");
                    assert_eq!(bits_differ(a.level.m(), b.level.m()), 0, "{tag}: M");
                    let (ka, kb) = (a.level.nu_tilde().expect("k"), b.level.nu_tilde().expect("k"));
                    assert_eq!(bits_differ(ka, kb), 0, "{tag}: k of the cells");
                    moved = bits_differ(&start, ka);
                    let (sa, sb) = (a.level.sst_fields().expect("fields"), b.level.sst_fields().expect("fields"));
                    assert_eq!(bits_differ(&times(sa), sb), 0, "{tag}: omega and S F2 of the cells");
                    let (ca, cb) = (a.level.sst_copies().expect("copies"), b.level.sst_copies().expect("copies"));
                    let (wa, wb) = (sst_row(ca, comp::MT_OMEGA), sst_row(cb, comp::MT_OMEGA));
                    assert_eq!(bits_differ(&times(&wa), &wb), 0, "{tag}: the copy of omega");
                    let (na, nb) = (sst_row(ca, comp::MT_NUT), sst_row(cb, comp::MT_NUT));
                    assert_eq!(bits_differ(&na, &times(&nb)), 0, "{tag}: the eddy viscosity");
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
                    for (name, buf) in [("A", LBM_WALL_COMP_BUF_A), ("M", LBM_WALL_COMP_BUF_M), ("k", LBM_WALL_COMP_BUF_NT)] {
                        assert_eq!(bits_differ(&get(&mut a, buf), &get(&mut b, buf)), 0, "{tag}: {name} of the table nodes");
                    }
                    for (name, buf) in [("omega", LBM_WALL_COMP_BUF_OMEGA), ("S F2", LBM_WALL_COMP_BUF_SF)] {
                        assert_eq!(bits_differ(&times(&get(&mut a, buf)), &get(&mut b, buf)), 0, "{tag}: {name} of the table nodes");
                    }
                }
                assert!(2 * moved > start.len(), "{what}: k moved in {moved} of {} cells", start.len());
                runs += 1;
            }
        }
    }
    println!("{runs} runs of {N_STEPS} steps: sa_scale {SCALE} on four times the stored rates gives the bits of sa_scale 1");
}

/// Largest differences of the SST model between the integer path and the fp64 path: `k`, and
/// `omega` over `1 + omega`, of every cell and table node.
fn sst_against_fp64(ri: &mut Run, rf: &mut Run) -> (f64, f64) {
    let (mut dk, mut dw) = (0.0f64, 0.0f64);
    let mut both = |x: &[f64], y: &[f64], rate: bool| {
        for (x, y) in x.iter().zip(y) {
            assert!(x.is_finite() && y.is_finite(), "a value of the model is not finite");
            if rate {
                dw = dw.max((x - y).abs() / (1.0 + y.abs()));
            } else {
                dk = dk.max((x - y).abs());
            }
        }
    };
    both(ri.level.nu_tilde().expect("k"), rf.level.nu_tilde().expect("k"), false);
    let (a, b) = (ri.level.sst_fields().expect("fields"), rf.level.sst_fields().expect("fields"));
    both(&sst_row(a, comp::SST_OMEGA), &sst_row(b, comp::SST_OMEGA), true);
    for (buf, rate) in [(LBM_WALL_COMP_BUF_NT, false), (LBM_WALL_COMP_BUF_OMEGA, true)] {
        let x = ri.wall.get(&mut ri.level, &ri.prm, buf).expect("get");
        let y = rf.wall.get(&mut rf.level, &rf.prm, buf).expect("get");
        both(&x, &y, rate);
    }
    (dk, dw)
}

/// The k-omega SST model on the integer path (turbulence.md 14.8): `k` and `omega` stay fp64,
/// their advection is in integers and the collision takes the model's eddy viscosity through
/// `nu + nu_t`. On two F buffers and on one, the GPU gives the CPU's bits after each of 15 steps
/// (the model's values among them), the range record stays empty, `k` has moved, and the result
/// stays within rounding of the fp64 path from the same state, measured as in
/// [`the_model_on_the_integer_path_gpu_equals_cpu_and_follows_fp64`].
#[test]
fn the_sst_model_on_the_integer_path_gpu_equals_cpu_and_follows_fp64() {
    let gpu = lbm_kernels::gpu_count().unwrap_or(0) > 0;
    let mut out = out_file("s4_sst_kernel_int.txt");
    tee(
        &mut out,
        &format!(
            "S4b: k-omega SST model on the integer path (Fx64(60) slots, k and omega in fp64), 15 steps; GPU {}",
            if gpu { "on" } else { "missing" }
        ),
    );
    let mut failed = Vec::new();
    for layout in [CompLayout::TwoBuffers, CompLayout::Aa] {
        for case in sst_cases() {
            let mut ri = run_of_in(&case, layout, true).expect("integer level");
            let mut rf = run_of_in(&case, layout, false).expect("fp64 level");
            let mut rs = run_of_in(&case, layout, false).expect("shaken fp64 level");
            shake(&mut rs);
            let start: Vec<f64> = ri.level.nu_tilde().expect("k").to_vec();
            let mut g = if gpu { Some(gpu_of(&mut ri, layout)) } else { None };
            let mut first = None;
            for step in 1..=15 {
                ri.step();
                rf.step();
                rs.step();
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
            let end = ri.level.nu_tilde().expect("k");
            let moved = start.iter().zip(end).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let (df, de, da) = int_against_fp64(&mut ri, &mut rf);
            let (dk, dw) = sst_against_fp64(&mut ri, &mut rf);
            let (sf, se, sa) = int_against_fp64(&mut rs, &mut rf);
            let (sk, sw) = sst_against_fp64(&mut rs, &mut rf);
            let ok = first.is_none()
                && range == 0
                && df < (10.0 * sf).max(1e-12)
                && de < (10.0 * se).max(1e-11)
                && da < (10.0 * sa).max(1e-11)
                && dk < (10.0 * sk).max(1e-10)
                && dw < (10.0 * sw).max(1e-10)
                && 2 * moved > start.len();
            tee(
                &mut out,
                &format!(
                    "{} [{layout:?}]: GPU {}, range record {range:#x}, k moved in {moved} of {} cells, against fp64 \
                     |df| {df:.2e}, |E| {de:.2e}, |A| {da:.2e}, |k| {dk:.2e}, |omega| / (1 + omega) {dw:.2e} \
                     (a shaken fp64 level {sf:.0e}, {se:.0e}, {sa:.0e}, {sk:.0e}, {sw:.0e})",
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
