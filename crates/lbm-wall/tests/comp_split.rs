//! The parts of the compressible kernel table for several devices (`docs/spec/wall_kernel.md`
//! 8.11): one part owning every cell is the whole table; parts owning quarters of a periodic
//! box around a sphere own every masked cell once, their own cells have the operations of the
//! whole table (the same references, senders, links, wall elements and energy items), and the
//! wall exchange gives every part the cells it repeats. With the Spalart-Allmaras model
//! (`docs/spec/turbulence.md` 9.4) the own cells have the classes of the whole table, and what
//! their step of `nu~` reads is in the part. With the k-omega SST model (14.8) the part also
//! collides every node with given values within two cells of a cell it owns.

use lbm_comp::CompParams as RefParams;
use lbm_geom::{GridFrame, Surface, SurfaceOptions, shapes, vec3};
use lbm_wall::sim::comp::{CompKernelTable, TablePart, wall_exchange};
use lbm_wall::{
    AxisKind, CompWallSim, Face, KernelTable, MenterSst, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallGeometry,
    WallRule,
    WallSim,
};

const Q: usize = 27;
const N: i64 = 32;

/// The turbulence model of a case: none, the Spalart-Allmaras model (no shielding, the solved
/// wall condition) or the k-omega SST model.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Model {
    None,
    Sa,
    Sst,
}

/// The stepper of the sphere with `rule` and `model`.
fn sim(rule: WallRule, model: Model) -> CompWallSim {
    let mesh = shapes::icosphere(vec3(16.137, 15.927, 16.273), 4.3, 4);
    let surface = Surface::new(&mesh, SurfaceOptions::default());
    let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
    let geo = WallGeometry::from_surface(&surface, &frame, 4, [N as usize; 3], [AxisKind::Periodic; 3], |_| [0.0; 3]);
    let par = RefParams::air(0.02, 0.6);
    let mut sim = WallSim::new(geo, par.base, [[Face::Periodic; 2]; 3], rule);
    let dist = move |x: [f64; 3]| surface.distance(vec3(x[0], x[1], x[2])).abs().max(0.25);
    match model {
        Model::None => {}
        Model::Sa => sim.set_spalart_allmaras(Some(SpalartAllmaras {
            distance: Box::new(dist),
            free_stream: 3.0,
            outer: SaOuter::Rans,
            wall_nodes: SaWallNodes::Solved { model_eddy: false },
        })),
        Model::Sst => sim.set_sst(Some(MenterSst {
            distance: Box::new(dist),
            ambient: lbm_wall::sst::Ambient { k: 1.0e-7, omega: 1.0e-3, cd_min: 1.0e-20 },
            shield: None,
        })),
    }
    CompWallSim::new(sim, par)
}

fn rules() -> Vec<(&'static str, WallRule, Model)> {
    let wall_model = || WallRule::WallModel {
        law: Spalding::default(),
        y_min: 0.75,
    };
    vec![
        ("bounce-back", WallRule::BounceBack, Model::None),
        ("wall model", wall_model(), Model::None),
        ("wall model, Spalart-Allmaras", wall_model(), Model::Sa),
        ("wall model, k-omega SST", wall_model(), Model::Sst),
    ]
}

/// The slot of a cell: its index in the box.
fn slot(c: [i64; 3]) -> i64 {
    let g = c.map(|v| v.rem_euclid(N));
    g[0] + N * (g[1] + N * g[2])
}

/// The patch of a cell.
fn patch(c: [i64; 3]) -> [i64; 3] {
    c.map(|v| v.rem_euclid(N).div_euclid(4))
}

/// Device of a patch: quarters of the box in x and y (the sphere's centre is near the corner of
/// the four).
fn owner(p: [i64; 3]) -> u32 {
    (p[0] >= 4) as u32 + 2 * (p[1] >= 4) as u32
}

/// Whether device `d` holds patch `p`: its own patches and their 26 neighbours.
fn holds(d: u32, p: [i64; 3]) -> bool {
    let np = N / 4;
    (0..27).any(|k: i64| {
        let o = [k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1];
        owner(std::array::from_fn(|a| (p[a] + o[a]).rem_euclid(np))) == d
    })
}

fn dbg<T: std::fmt::Debug + ?Sized>(v: &T) -> String {
    format!("{v:?}")
}

/// The fields of a table the kernels read, as text (exact for f64).
fn table_text(t: &KernelTable) -> Vec<(&'static str, String)> {
    vec![
        ("node", dbg(&t.node)),
        ("n_secondary", dbg(&t.n_secondary)),
        ("node_slot", dbg(&t.node_slot)),
        ("kind", dbg(&t.kind)),
        ("volume", dbg(&t.volume)),
        ("in_case", dbg(&t.in_case)),
        ("in_start", dbg(&t.in_start)),
        ("in_node", dbg(&t.in_node)),
        ("in_w", dbg(&t.in_w)),
        ("refl_w", dbg(&t.refl_w)),
        ("col", dbg(&(&t.col_start, &t.col_dir, &t.col_vol, &t.col_uw))),
        ("uw", dbg(&(&t.uw_node, &t.uw))),
        ("geom", dbg(&(&t.geom, &t.frame, &t.cap_inv, &t.wall_y, &t.area))),
        ("sample", dbg(&(&t.sample_ref, &t.sample_y))),
        ("grad", dbg(&(&t.grad_ref, &t.grad_wall))),
        ("mass", dbg(&(&t.mass_g, &t.mass_vbar, &t.adj_start, &t.adj_node))),
        ("out_slot", dbg(&t.out_slot)),
        ("surfels", dbg(&(&t.sf_owner, &t.sf_normal, &t.sf_area, &t.sf_start, &t.sf_node, &t.sf_dir, &t.sf_vol))),
        ("overlaps", dbg(&(&t.nd_start, &t.nd_surfel, &t.nd_dir, &t.nd_vol, &t.node_surfel))),
    ]
}

fn comp_text(c: &CompKernelTable) -> Vec<(&'static str, String)> {
    let mut mask = c.mask.clone();
    while mask.last() == Some(&0) {
        mask.pop();
    }
    vec![
        ("ring", dbg(&(&c.ring_node, &c.ring_slot, &c.ring_face, &c.mf_keep, &c.mf_excl))),
        ("links", dbg(&(&c.lk_a, &c.lk_b, &c.lk_q, &c.lk_o))),
        ("behind", dbg(&(&c.lk_bh_start, &c.lk_bh_ref, &c.lk_bh_w))),
        ("ahead", dbg(&(&c.lk_ah_start, &c.lk_ah_ref, &c.lk_ah_w))),
        ("mixing", dbg(&(&c.mx_start, &c.mx_node, &c.sf_slot))),
        ("energy", dbg(&(&c.eg_start, &c.eg_item))),
        ("model", dbg(&(c.sa, c.sst, &c.sa_class, &c.sa_dist, &c.sa_full, &c.sa_ring))),
        ("mask", dbg(&mask)),
    ]
}

#[test]
fn one_part_owning_every_cell_is_the_whole_table() {
    for (name, rule, model) in rules() {
        let s = sim(rule, model);
        let (t, c) = s.kernel_table(slot).expect("whole table");
        let p = s.kernel_table_split(|x| Some(slot(x)), |_| true).expect("part");
        assert_eq!((p.n_own, p.n_col, p.ring_own, p.ring_col), (t.len(), t.len(), c.ring_slot.len(), c.ring_slot.len()), "{name}: tiers");
        for ((what, a), (_, b)) in table_text(&p.table).into_iter().zip(table_text(&t)) {
            assert!(a == b, "{name}: {what} differs");
        }
        for ((what, a), (_, b)) in comp_text(&p.comp).into_iter().zip(comp_text(&c)) {
            assert!(a == b, "{name}: {what} differs");
        }
        println!("{name}: {} table nodes, {} ring cells, {} links, {} surfels: the part is the table", t.len(), c.ring_slot.len(), c.lk_a.len(), t.n_surfels());
    }
}

/// The checks of one part against the whole table; returns a line for the report.
fn check_part(name: &str, d: u32, p: &TablePart, t: &KernelTable, c: &CompKernelTable) -> String {
    let pt = &p.table;
    let pc = &p.comp;
    let n = t.len();
    let pn = pt.len();
    let glob_mask = |m: i64| -> i64 {
        if (m as usize) < pn { p.node_global[m as usize] as i64 } else { n as i64 + p.ring_global[m as usize - pn] as i64 }
    };
    // an M reference as a slot, or a secondary node as the whole table's table node (-1 - i)
    let sec_p: std::collections::HashMap<i64, i64> =
        pt.node_slot.iter().enumerate().filter(|x| *x.1 < 0).map(|(k, &s)| (s, -1 - p.node_global[k] as i64)).collect();
    let sec_w: std::collections::HashMap<i64, i64> =
        t.node_slot.iter().enumerate().filter(|x| *x.1 < 0).map(|(i, &s)| (s, -1 - i as i64)).collect();
    let ref_p = |r: i64| if r >= 0 { r } else { sec_p[&r] };
    let ref_w = |r: i64| if r >= 0 { r } else { sec_w[&r] };
    // own table nodes: the operations of the whole table
    for k in 0..p.n_own {
        let i = p.node_global[k] as usize;
        assert_eq!(pt.kind[k], t.kind[i], "{name} d{d}: kind");
        assert_eq!(pt.volume[k].to_bits(), t.volume[i].to_bits(), "{name} d{d}: volume");
        for q in 0..Q {
            let (a0, a1) = (pt.in_start[k * Q + q] as usize, pt.in_start[k * Q + q + 1] as usize);
            let (b0, b1) = (t.in_start[i * Q + q] as usize, t.in_start[i * Q + q + 1] as usize);
            let senders: Vec<i64> = (a0..a1).map(|e| p.node_global[pt.in_node[e] as usize] as i64).collect();
            assert_eq!(senders, t.in_node[b0..b1].to_vec(), "{name} d{d}: senders of node {i} direction {q}");
            assert_eq!(dbg(&pt.in_w[a0..a1]), dbg(&t.in_w[b0..b1]), "{name} d{d}: in_w");
            assert_eq!(pt.out_slot[k * Q + q], t.out_slot[i * Q + q], "{name} d{d}: out_slot");
        }
        assert_eq!(ref_p(pt.sample_ref[k]), ref_w(t.sample_ref[i]), "{name} d{d}: sample_ref");
        assert_eq!(pt.grad_wall[k], t.grad_wall[i], "{name} d{d}: grad_wall");
        for a in 0..6 {
            if t.grad_wall[i][a] == lbm_wall::sim::kernel_table::NO_WALL {
                assert_eq!(ref_p(pt.grad_ref[k][a]), ref_w(t.grad_ref[i][a]), "{name} d{d}: grad_ref");
            }
        }
        let (a0, a1) = (pt.nd_start[k] as usize, pt.nd_start[k + 1] as usize);
        let (b0, b1) = (t.nd_start[i] as usize, t.nd_start[i + 1] as usize);
        let ov: Vec<i64> = (a0..a1).map(|e| p.surfel_global[pt.nd_surfel[e] as usize] as i64).collect();
        assert_eq!(ov, t.nd_surfel[b0..b1].to_vec(), "{name} d{d}: overlaps of node {i}");
    }
    // the part's wall elements: the whole table's, the overlaps in order
    for (j, &s) in p.surfel_global.iter().enumerate() {
        let s = s as usize;
        assert_eq!(p.node_global[pt.sf_owner[j] as usize] as i64, t.sf_owner[s], "{name} d{d}: surfel owner");
        let nodes: Vec<i64> =
            (pt.sf_start[j] as usize..pt.sf_start[j + 1] as usize).map(|e| p.node_global[pt.sf_node[e] as usize] as i64).collect();
        assert_eq!(nodes, t.sf_node[t.sf_start[s] as usize..t.sf_start[s + 1] as usize].to_vec(), "{name} d{d}: surfel nodes");
    }
    // links: the whole table's, both ends in T0 or T3, behind and ahead the same references
    for (j, &l) in p.link_global.iter().enumerate() {
        let l = l as usize;
        assert_eq!((glob_mask(pc.lk_a[j]), glob_mask(pc.lk_b[j])), (c.lk_a[l], c.lk_b[l]), "{name} d{d}: link ends");
        for end in [pc.lk_a[j], pc.lk_b[j]] {
            let col = if (end as usize) < pn { (end as usize) < p.n_col } else { end as usize - pn < p.ring_col };
            assert!(col, "{name} d{d}: link {l} has an end that does not collide");
        }
        let refs = |r: &[i64], f: &dyn Fn(i64) -> i64| r.iter().map(|&x| f(x)).collect::<Vec<_>>();
        let bh = refs(&pc.lk_bh_ref[pc.lk_bh_start[j] as usize..pc.lk_bh_start[j + 1] as usize], &ref_p);
        assert_eq!(bh, refs(&c.lk_bh_ref[c.lk_bh_start[l] as usize..c.lk_bh_start[l + 1] as usize], &ref_w), "{name} d{d}: behind");
        let ah = refs(&pc.lk_ah_ref[pc.lk_ah_start[j] as usize..pc.lk_ah_start[j + 1] as usize], &ref_p);
        assert_eq!(ah, refs(&c.lk_ah_ref[c.lk_ah_start[l] as usize..c.lk_ah_start[l + 1] as usize], &ref_w), "{name} d{d}: ahead");
    }
    // energy items of the own cells: the whole table's links and mixing slots
    let slot_global: Vec<i64> = if c.mx_start.len() > 1 {
        p.surfel_global.iter().flat_map(|&s| c.mx_start[s as usize]..c.mx_start[s as usize + 1]).collect()
    } else {
        Vec::new()
    };
    let own_cells: Vec<i64> = p.owned();
    for &m in &own_cells {
        let g = glob_mask(m) as usize;
        let items: Vec<i64> = (pc.eg_start[m as usize] as usize..pc.eg_start[m as usize + 1] as usize)
            .map(|e| {
                let (k, kind) = (pc.eg_item[e] >> 2, pc.eg_item[e] & 3);
                let gk = if kind < 2 { p.link_global[k as usize] as i64 } else { slot_global[k as usize] };
                4 * gk + kind
            })
            .collect();
        assert_eq!(items, c.eg_item[c.eg_start[g] as usize..c.eg_start[g + 1] as usize].to_vec(), "{name} d{d}: energy items of {g}");
    }
    // the Spalart-Allmaras model (turbulence.md 9.4): the own cells have the classes of the
    // whole table, and what their step of nu~ reads is in the part
    let mut model = String::new();
    if c.sa {
        use std::collections::{HashMap, HashSet};
        assert!(pc.sa, "{name} d{d}: a part without the model");
        let cell_of = |s: i64| [s % N, (s / N) % N, s / (N * N)];
        // the table nodes by the slot of their cell (first nodes), the masked cells by slot
        let whole_node: HashMap<i64, usize> = t.node_slot.iter().enumerate().filter(|x| *x.1 >= 0).map(|(i, &s)| (s, i)).collect();
        let part_of: HashMap<usize, usize> = p.node_global.iter().enumerate().map(|(k, &i)| (i as usize, k)).collect();
        let whole_masked: HashSet<i64> = t.node_slot.iter().copied().filter(|&s| s >= 0).chain(c.ring_slot.iter().copied()).collect();
        let part_masked: HashSet<i64> = pt.node_slot.iter().copied().filter(|&s| s >= 0).chain(pc.ring_slot.iter().copied()).collect();
        let (mut read, mut given, mut raised) = (0usize, 0usize, 0usize);
        // the masked cells of the stencil of the cell at slot `s` are masked cells of the part
        let mut stencil = |s: i64, reach: i64, full: u32, who: &str| {
            let x = cell_of(s);
            for dz in -reach..=reach {
                for dy in -reach..=reach {
                    for dx in -reach..=reach {
                        if reach == 1 && (full >> ((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1))) & 1 == 0 {
                            continue;
                        }
                        let y = slot([x[0] + dx, x[1] + dy, x[2] + dz]);
                        if whole_masked.contains(&y) {
                            assert!(part_masked.contains(&y), "{name} d{d}: {who} reads nu~ of a masked cell outside the part");
                            read += 1;
                        }
                    }
                }
            }
        };
        for k in 0..p.n_own {
            let i = p.node_global[k] as usize;
            assert_eq!(pc.sa_class[k], c.sa_class[i], "{name} d{d}: class of node {i}");
            assert_eq!(pc.sa_dist[k].to_bits(), c.sa_dist[i].to_bits(), "{name} d{d}: wall distance of node {i}");
            assert_eq!(pc.sa_full[k], c.sa_full[i], "{name} d{d}: full cells around node {i}");
            match pc.sa_class[k] {
                // quadratic and near: the full cells of the 3 x 3 x 3
                3 | 5 => {
                    assert!(pt.node_slot[k] >= 0, "{name} d{d}: node {i} of a full cell without its slot");
                    stencil(pt.node_slot[k], 1, pc.sa_full[k], &format!("node {i}"));
                }
                // upwind: a neighbour that is a node of the wall function has the value of
                // this step, so the part runs its C2 and C3
                4 => {
                    for a in 0..6 {
                        if pt.grad_wall[k][a] != lbm_wall::sim::kernel_table::NO_WALL {
                            continue;
                        }
                        let r = pt.grad_ref[k][a];
                        let g = if r >= 0 { whole_node.get(&r).copied() } else { Some((-1 - sec_p[&r]) as usize) };
                        let Some(g) = g else { continue };
                        if c.sa_class[g] <= 1 {
                            let j = *part_of.get(&g).unwrap_or_else(|| panic!("{name} d{d}: node {i} reads node {g} of the wall function, not in the part"));
                            assert!(j < p.n_col, "{name} d{d}: node {i} reads the given value of node {g}, which the part does not collide");
                            given += 1;
                            raised += usize::from(j >= p.n_own);
                        }
                    }
                }
                _ => {}
            }
        }
        for r in 0..p.ring_own {
            let g = p.ring_global[r] as usize;
            assert_eq!(pc.sa_ring[r], c.sa_ring[g], "{name} d{d}: class of ring cell {g}");
            let reach = match pc.sa_ring[r] {
                2 => 2,
                3 => 1,
                other => panic!("{name} d{d}: ring cell {g} of class {other}"),
            };
            stencil(pc.ring_slot[r], reach, 0x7FF_FFFF, &format!("ring cell {g}"));
        }
        // the k-omega SST model (turbulence.md 14.8): a node that sees the wall holds the values
        // C2 of this step gives it, and the cells around read them, the regular cells among
        // them: the part collides every such node within two cells of a cell it owns (the
        // first nodes: a full cell has one node)
        let mut near = [0usize; 2];
        if c.sst {
            assert!(pc.sst, "{name} d{d}: a part without the k-omega SST model");
            for (i, &s) in t.node_slot.iter().enumerate() {
                if s < 0 || c.sa_class[i] > 1 {
                    continue;
                }
                let x = cell_of(s);
                let around = |k: i64| [x[0] + k % 5 - 2, x[1] + (k / 5) % 5 - 2, x[2] + k / 25 - 2];
                let by_own = (0..125i64).any(|k| owner(patch(around(k))) == d);
                if !by_own {
                    continue;
                }
                let j = *part_of
                    .get(&i)
                    .unwrap_or_else(|| panic!("{name} d{d}: the given node {i} near own cells is not in the part"));
                assert!(j < p.n_col, "{name} d{d}: the given node {i} near own cells, which the part does not collide");
                near[0] += 1;
                near[1] += usize::from(j >= p.n_own);
            }
        }
        model = format!(
            "; model: own steps of nu~ read {read} masked cells and {given} given values, {raised} of them of nodes the part collides for that"
        );
        if c.sst {
            model += &format!(
                "; k-omega SST: {} given nodes within two cells of own cells, {} of them of other devices",
                near[0], near[1]
            );
        }
    }
    let line = format!(
        "{name} d{d}: table nodes {} own / {} collide / {} all, ring cells {} / {} / {}, {} links, {} surfels",
        p.n_own,
        p.n_col,
        pn,
        p.ring_own,
        p.ring_col,
        p.ring_global.len(),
        p.link_global.len(),
        p.surfel_global.len()
    );
    line + &model
}

#[test]
fn parts_of_four_devices_own_every_cell_once_with_the_operations_of_the_table() {
    for (name, rule, model) in rules() {
        let s = sim(rule, model);
        let (t, c) = s.kernel_table(slot).expect("whole table");
        let parts: Vec<TablePart> = (0..4u32)
            .map(|d| {
                s.kernel_table_split(|x| holds(d, patch(x)).then(|| slot(x)), |x| owner(patch(x)) == d)
                    .unwrap_or_else(|e| panic!("{name} d{d}: {e}"))
            })
            .collect();
        let own_nodes: usize = parts.iter().map(|p| p.n_own).sum();
        let own_rings: usize = parts.iter().map(|p| p.ring_own).sum();
        assert_eq!((own_nodes, own_rings), (t.len(), c.ring_slot.len()), "{name}: owned cells");
        for (d, p) in parts.iter().enumerate() {
            println!("{}", check_part(name, d as u32, p, &t, &c));
        }
        let links = wall_exchange(&parts).expect("wall exchange");
        let mut got: Vec<usize> = vec![0; 4];
        for l in &links {
            assert_eq!(l.send.len(), l.recv.len());
            let (ps, pr) = (&parts[l.from as usize], &parts[l.to as usize]);
            for (k, (&a, &b)) in l.send.iter().zip(&l.recv).enumerate() {
                let (na, nb) = (ps.node_global.len() as i64, pr.node_global.len() as i64);
                assert_eq!(k < l.nodes, a < na && b < nb, "{name}: nodes first");
                let ga = if a < na { ps.node_global[a as usize] as i64 } else { -1 - ps.ring_global[(a - na) as usize] as i64 };
                let gb = if b < nb { pr.node_global[b as usize] as i64 } else { -1 - pr.ring_global[(b - nb) as usize] as i64 };
                assert_eq!(ga, gb, "{name}: link {} -> {} row {k}", l.from, l.to);
            }
            got[l.to as usize] += l.recv.len();
        }
        for (d, p) in parts.iter().enumerate() {
            assert_eq!(got[d], p.received().len(), "{name} d{d}: every repeated cell comes from its owner");
        }
        println!("{name}: wall exchange of {} pairs, {} rows", links.len(), got.iter().sum::<usize>());
    }
}
