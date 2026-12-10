//! What building the compressible wall table of the RAE 2822 box of
//! `runs/pool/rae2/rae_l5.toml` costs at the wall levels in `LBM_WALL_LEVELS` (default 3 and 4),
//! phase by phase, as `WallPlan::build` does it: fine grid, geometry, `WallSim`, `CompWallSim`,
//! kernel table. Measurement, not a check: ignored.

use std::path::Path;
use std::time::Instant;

use lbm_comp::params::CompParams;
use lbm_geom::{GridFrame, Surface, SurfaceOptions, vec3};
use lbm_io::config::Config;
use lbm_sim::comp_wall::MARGIN;
use lbm_sim::wall::{FINE_CELLS, Y_MIN, load_bodies};
use lbm_wall::{AxisKind, CompWallSim, Face, FineGrid, Spalding, WallGeometry, WallRule, WallSim};

/// The private bytes of this process and their peak, GiB (Windows; zeros elsewhere).
fn commit() -> (f64, f64) {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct Counters {
            cb: u32,
            faults: u32,
            peak_ws: usize,
            ws: usize,
            peak_paged: usize,
            paged: usize,
            peak_nonpaged: usize,
            nonpaged: usize,
            pagefile: usize,
            peak_pagefile: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
        }
        let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Counters::default() };
        // SAFETY: `c` is a PROCESS_MEMORY_COUNTERS of the size it states.
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        if ok != 0 {
            let g = (1u64 << 30) as f64;
            return (c.pagefile as f64 / g, c.peak_pagefile as f64 / g);
        }
    }
    (0.0, 0.0)
}

/// The heap bytes of each array of a whole table, largest first.
fn table_bytes(w: &lbm_wall::WholeTable) -> String {
    fn b<T>(v: &[T]) -> usize {
        std::mem::size_of_val(v)
    }
    let (t, c) = (&w.table, &w.comp);
    let mut v: Vec<(&str, usize)> = vec![
        ("node", b(&t.node)),
        ("table_of", b(&t.table_of)),
        ("storage", b(&t.storage)),
        ("node_slot", b(&t.node_slot)),
        ("kind", b(&t.kind)),
        ("volume", b(&t.volume)),
        ("in_case", b(&t.in_case)),
        ("in_start", b(&t.in_start)),
        ("in_node", b(&t.in_node)),
        ("in_w", b(&t.in_w)),
        ("refl_w", b(&t.refl_w)),
        ("col_start", b(&t.col_start)),
        ("col_dir", b(&t.col_dir)),
        ("col_vol", b(&t.col_vol)),
        ("col_uw", b(&t.col_uw)),
        ("uw_node", b(&t.uw_node)),
        ("uw", b(&t.uw)),
        ("geom", b(&t.geom)),
        ("frame", b(&t.frame)),
        ("cap_inv", b(&t.cap_inv)),
        ("wall_y", b(&t.wall_y)),
        ("area", b(&t.area)),
        ("sample_ref", b(&t.sample_ref)),
        ("sample_y", b(&t.sample_y)),
        ("grad_ref", b(&t.grad_ref)),
        ("grad_wall", b(&t.grad_wall)),
        ("mass_g", b(&t.mass_g)),
        ("mass_vbar", b(&t.mass_vbar)),
        ("adj_start", b(&t.adj_start)),
        ("adj_node", b(&t.adj_node)),
        ("adj_h", b(&t.adj_h)),
        ("out_slot", b(&t.out_slot)),
        ("sf_owner", b(&t.sf_owner)),
        ("sf_normal", b(&t.sf_normal)),
        ("sf_area", b(&t.sf_area)),
        ("sf_start", b(&t.sf_start)),
        ("sf_node", b(&t.sf_node)),
        ("sf_dir", b(&t.sf_dir)),
        ("sf_vol", b(&t.sf_vol)),
        ("nd_start", b(&t.nd_start)),
        ("nd_surfel", b(&t.nd_surfel)),
        ("nd_dir", b(&t.nd_dir)),
        ("nd_vol", b(&t.nd_vol)),
        ("node_surfel", b(&t.node_surfel)),
        ("node_cell", b(&t.node_cell)),
        ("ring_node", b(&c.ring_node)),
        ("ring_slot", b(&c.ring_slot)),
        ("ring_cell", b(&c.ring_cell)),
        ("ring_face", b(&c.ring_face)),
        ("mf_keep", b(&c.mf_keep)),
        ("mf_excl", b(&c.mf_excl)),
        ("lk_a", b(&c.lk_a)),
        ("lk_b", b(&c.lk_b)),
        ("lk_q", b(&c.lk_q)),
        ("lk_o", b(&c.lk_o)),
        ("lk_bh_start", b(&c.lk_bh_start)),
        ("lk_bh_ref", b(&c.lk_bh_ref)),
        ("lk_bh_w", b(&c.lk_bh_w)),
        ("lk_ah_start", b(&c.lk_ah_start)),
        ("lk_ah_ref", b(&c.lk_ah_ref)),
        ("lk_ah_w", b(&c.lk_ah_w)),
        ("mx_start", b(&c.mx_start)),
        ("mx_node", b(&c.mx_node)),
        ("sf_slot", b(&c.sf_slot)),
        ("eg_start", b(&c.eg_start)),
        ("eg_item", b(&c.eg_item)),
        ("mask", b(&c.mask)),
    ];
    let total: usize = v.iter().map(|x| x.1).sum();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    let g = (1u64 << 30) as f64;
    let top: Vec<String> = v.iter().take(12).map(|(n, x)| format!("{n} {:.3}", *x as f64 / g)).collect();
    format!("table arrays {:.2} GiB: {}", total as f64 / g, top.join(", "))
}

fn mem() -> String {
    let (now, peak) = commit();
    format!("[{now:.2} GiB, peak {peak:.2}]")
}

#[test]
#[ignore = "measurement on the RAE box (minutes, several GB)"]
fn wall_table_cost_on_the_rae_box() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let case = root.join("runs/pool/rae2/rae_l5.toml");
    let config = Config::load(&case).expect("case");
    let dir = case.parent().expect("case dir").to_path_buf();
    let levels: Vec<u32> = std::env::var("LBM_WALL_LEVELS")
        .unwrap_or_else(|_| "3,4".into())
        .split(',')
        .map(|s| s.trim().parse().expect("level"))
        .collect();
    let mesh = load_bodies(&config, &dir).expect("bodies");
    let surface = Surface::new(&mesh, SurfaceOptions::default());
    let d = &config.domain;
    for lw in levels {
        let n0 = [0, 1, 2].map(|a| ((d.max[a] - d.min[a]) / d.dx0).round() as i64);
        let dx = d.dx0 / f64::from(1u32 << lw);
        let cells = n0.map(|v| v << lw);
        let bb = mesh.bounding_box();
        let (bmin, bmax) = ([bb.min.x, bb.min.y, bb.min.z], [bb.max.x, bb.max.y, bb.max.z]);
        let mut lo = [0i64; 3];
        let mut n = [0usize; 3];
        let mut axes = [AxisKind::Open; 3];
        for a in 0..3 {
            let c0 = ((bmin[a] - d.min[a]) / dx).floor() as i64 - MARGIN;
            let c1 = ((bmax[a] - d.min[a]) / dx).ceil() as i64 + MARGIN;
            if d.periodic[a] && c1 - c0 + 2 >= cells[a] {
                n[a] = cells[a] as usize;
                axes[a] = AxisKind::Periodic;
                continue;
            }
            lo[a] = c0;
            n[a] = (c1 - c0) as usize;
        }
        let corner = [0, 1, 2].map(|a| d.min[a] + lo[a] as f64 * dx);
        let frame = GridFrame::new(vec3(corner[0], corner[1], corner[2]), dx);
        let mut line = format!("wall level {lw}: box {n:?}");
        let t = Instant::now();
        let (clo, chi) = WallGeometry::cell_range(n, axes);
        let si = i64::from(FINE_CELLS);
        let fine = FineGrid::from_surface(&surface, &frame, FINE_CELLS, clo.map(|v| v * si), chi.map(|v| v * si));
        line += &format!(", fine grid {:.1} s", t.elapsed().as_secs_f64());
        let t = Instant::now();
        let geo = WallGeometry::from_fine(&fine, FINE_CELLS, n, axes, |_| [0.0; 3]);
        drop(fine);
        line += &format!(", geometry {:.1} s ({} nodes, {} surfels)", t.elapsed().as_secs_f64(), geo.nodes.len(), geo.surfels.len());
        let faces = axes.map(|k| match k {
            AxisKind::Periodic => [Face::Periodic; 2],
            AxisKind::Open => [Face::Outflow; 2],
        });
        let par = CompParams::air(1e-4, 0.6);
        let rule = WallRule::WallModel { law: Spalding::default(), y_min: Y_MIN };
        let t = Instant::now();
        let sim = WallSim::new(geo, par.base, faces, rule);
        line += &format!(", WallSim {:.1} s", t.elapsed().as_secs_f64());
        let t = Instant::now();
        let comp = CompWallSim::new(sim, par);
        line += &format!(", CompWallSim {:.1} s", t.elapsed().as_secs_f64());
        let (blo, bhi) = (clo, chi);
        let ext: [i64; 3] = std::array::from_fn(|a| bhi[a] - blo[a]);
        let t = Instant::now();
        let (table, ct) = comp
            .kernel_table(|c| {
                let c: [i64; 3] = std::array::from_fn(|a| match axes[a] {
                    AxisKind::Periodic => c[a].rem_euclid(n[a] as i64),
                    AxisKind::Open => c[a],
                });
                ((c[2] - blo[2]) * ext[1] + (c[1] - blo[1])) * ext[0] + (c[0] - blo[0])
            })
            .expect("kernel table");
        line += &format!(
            ", kernel table {:.1} s ({} table nodes, {} ring cells)",
            t.elapsed().as_secs_f64(),
            table.len(),
            ct.ring_slot.len()
        );
        println!("{line}");
        // how far the table nodes lie from the wall: Chebyshev distance (periodic axes wrapped)
        // from a cell holding wall pieces; and the geometry nodes by that distance
        let geo = comp.wall_sim().geometry();
        let wrap = |c: [i64; 3]| -> [i64; 3] {
            std::array::from_fn(|a| match axes[a] {
                AxisKind::Periodic => c[a].rem_euclid(n[a] as i64),
                AxisKind::Open => c[a],
            })
        };
        let wall: std::collections::HashSet<[i64; 3]> =
            geo.nodes.iter().filter(|nd| nd.wall_area > 0.0).map(|nd| wrap(nd.cell)).collect();
        // Chebyshev distance by dilating the wall cells layer by layer
        let mut far: std::collections::HashMap<[i64; 3], i64> = wall.iter().map(|&c| (c, 0)).collect();
        let mut front: Vec<[i64; 3]> = wall.iter().copied().collect();
        for r in 1..8i64 {
            let mut next = Vec::new();
            for c in &front {
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let m = wrap([c[0] + dx, c[1] + dy, c[2] + dz]);
                            if let std::collections::hash_map::Entry::Vacant(e) = far.entry(m) {
                                e.insert(r);
                                next.push(m);
                            }
                        }
                    }
                }
            }
            front = next;
        }
        let dist = |c: [i64; 3]| -> i64 { far.get(&wrap(c)).copied().unwrap_or(8) };
        let mut table_by = [0usize; 9];
        for i in 0..table.len() {
            table_by[dist(geo.nodes[table.node[i] as usize].cell) as usize] += 1;
        }
        let mut ring_by = [0usize; 9];
        for &b in &ct.ring_node {
            ring_by[dist(geo.nodes[b as usize].cell) as usize] += 1;
        }
        let mut nodes_by = [0usize; 9];
        for nd in &geo.nodes {
            nodes_by[dist(nd.cell) as usize] += 1;
        }
        println!(
            "  wall cells {}; table nodes by distance from a wall cell {:?}; ring cells {:?}; geometry nodes by distance {:?} (8 = 8 or more)",
            wall.len(),
            table_by,
            ring_by,
            nodes_by
        );
        // the same with a band of reach 3 (WallGeometry::from_surface_band)
        let cell_key = |g: &WallGeometry, b: usize| -> ([i64; 3], usize) {
            let c = wrap(g.nodes[b].cell);
            (c, b - g.nodes_of(c).start)
        };
        let table_cells: std::collections::BTreeSet<([i64; 3], usize)> = table.node.iter().map(|&b| cell_key(geo, b as usize)).collect();
        let ring_cells: std::collections::BTreeSet<([i64; 3], usize)> = ct.ring_node.iter().map(|&b| cell_key(geo, b as usize)).collect();
        let (dense_nodes, dense_table, dense_ring) = (geo.nodes.len(), table.len(), ct.ring_slot.len());
        drop(table);
        drop(ct);
        drop(comp);
        let t = Instant::now();
        let band = WallGeometry::band_around(&surface, &frame, n, axes, 3);
        let mut line = format!("  band of reach 3: {} cells ({:.1} s)", band.len(), t.elapsed().as_secs_f64());
        let t = Instant::now();
        let bgeo = WallGeometry::from_surface_band(&surface, &frame, FINE_CELLS, n, axes, band, |_| [0.0; 3]);
        line += &format!(
            ", geometry {:.1} s ({} nodes, {} ghosts, {} surfels; box {} nodes)",
            t.elapsed().as_secs_f64(),
            bgeo.nodes.len(),
            bgeo.nodes.iter().filter(|x| x.ghost).count(),
            bgeo.surfels.len(),
            dense_nodes
        );
        let t = Instant::now();
        let bsim = WallSim::new(bgeo, par.base, faces, rule);
        let bcomp = CompWallSim::new(bsim, par);
        line += &format!(", WallSim + CompWallSim {:.1} s", t.elapsed().as_secs_f64());
        let t = Instant::now();
        let (btable, bct) = bcomp
            .kernel_table(|c| {
                let c: [i64; 3] = std::array::from_fn(|a| match axes[a] {
                    AxisKind::Periodic => c[a].rem_euclid(n[a] as i64),
                    AxisKind::Open => c[a],
                });
                ((c[2] - blo[2]) * ext[1] + (c[1] - blo[1])) * ext[0] + (c[0] - blo[0])
            })
            .expect("band kernel table");
        let bg = bcomp.wall_sim().geometry();
        let bt: std::collections::BTreeSet<([i64; 3], usize)> = btable.node.iter().map(|&b| cell_key(bg, b as usize)).collect();
        let br: std::collections::BTreeSet<([i64; 3], usize)> = bct.ring_node.iter().map(|&b| cell_key(bg, b as usize)).collect();
        line += &format!(
            ", kernel table {:.1} s ({} table nodes, {} ring cells; box {dense_table}, {dense_ring}); same table cells {}, same ring cells {}",
            t.elapsed().as_secs_f64(),
            btable.len(),
            bct.ring_slot.len(),
            bt == table_cells,
            br == ring_cells
        );
        println!("{line}");
    }
}

/// The band alone at the wall level in `LBM_WALL_LEVELS` (one level per process gives its peak
/// memory): band, geometry, `WallSim`, `CompWallSim` and kernel table as `WallPlan::build`
/// makes them, and how far a wall element reaches from its own node (rule B, `wall.md` 5.2:
/// the copy depth of a device's part is one patch, 4 cells, `wall_kernel.md` 8.11).
#[test]
#[ignore = "measurement on the RAE box (minutes, several GB)"]
fn band_table_on_the_rae_box() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let case = root.join("runs/pool/rae2/rae_l5.toml");
    let config = Config::load(&case).expect("case");
    let dir = case.parent().expect("case dir").to_path_buf();
    let levels: Vec<u32> = std::env::var("LBM_WALL_LEVELS")
        .unwrap_or_else(|_| "3".into())
        .split(',')
        .map(|s| s.trim().parse().expect("level"))
        .collect();
    let mesh = load_bodies(&config, &dir).expect("bodies");
    let surface = Surface::new(&mesh, SurfaceOptions::default());
    let d = &config.domain;
    for lw in levels {
        let n0 = [0, 1, 2].map(|a| ((d.max[a] - d.min[a]) / d.dx0).round() as i64);
        let dx = d.dx0 / f64::from(1u32 << lw);
        let cells = n0.map(|v| v << lw);
        let bb = mesh.bounding_box();
        let (bmin, bmax) = ([bb.min.x, bb.min.y, bb.min.z], [bb.max.x, bb.max.y, bb.max.z]);
        let mut lo = [0i64; 3];
        let mut n = [0usize; 3];
        let mut axes = [AxisKind::Open; 3];
        for a in 0..3 {
            let c0 = ((bmin[a] - d.min[a]) / dx).floor() as i64 - MARGIN;
            let c1 = ((bmax[a] - d.min[a]) / dx).ceil() as i64 + MARGIN;
            if d.periodic[a] && c1 - c0 + 2 >= cells[a] {
                n[a] = cells[a] as usize;
                axes[a] = AxisKind::Periodic;
                continue;
            }
            lo[a] = c0;
            n[a] = (c1 - c0) as usize;
        }
        let corner = [0, 1, 2].map(|a| d.min[a] + lo[a] as f64 * dx);
        let frame = GridFrame::new(vec3(corner[0], corner[1], corner[2]), dx);
        let t = Instant::now();
        let band = WallGeometry::band_around(&surface, &frame, n, axes, 3);
        let mut line = format!("wall level {lw}: box {n:?}, start {}, band of reach 3: {} cells ({:.1} s)", mem(), band.len(), t.elapsed().as_secs_f64());
        let t = Instant::now();
        let geo = WallGeometry::from_surface_band(&surface, &frame, FINE_CELLS, n, axes, band, |_| [0.0; 3]);
        line += &format!(
            ", geometry {:.1} s {} ({} nodes, {} ghosts, {} surfels, uncovered {:.3e}, bounced {:.3e})",
            t.elapsed().as_secs_f64(),
            mem(),
            geo.nodes.len(),
            geo.nodes.iter().filter(|x| x.ghost).count(),
            geo.surfels.len(),
            geo.surfel_uncovered,
            geo.surfel_bounced
        );
        // how far the overlaps of a wall element lie from its own node
        let wrap = |c: [i64; 3]| -> [i64; 3] {
            std::array::from_fn(|a| match axes[a] {
                AxisKind::Periodic => c[a].rem_euclid(n[a] as i64),
                AxisKind::Open => c[a],
            })
        };
        let cheb = |a: [i64; 3], b: [i64; 3]| -> i64 {
            (0..3)
                .map(|k| {
                    let mut v = (a[k] - b[k]).abs();
                    if axes[k] == AxisKind::Periodic {
                        v = v.min(n[k] as i64 - v);
                    }
                    v
                })
                .max()
                .unwrap()
        };
        let mut reach = [0usize; 9];
        for s in 0..geo.surfels.len() {
            let own = wrap(geo.nodes[geo.surfels[s].node as usize].cell);
            for e in geo.surfel_entries(s) {
                let r = cheb(own, wrap(geo.nodes[e.node as usize].cell)).min(8) as usize;
                reach[r] += 1;
            }
        }
        line += &format!("; overlaps by distance from the element's node {reach:?} (8 = 8 or more)");
        let faces = axes.map(|k| match k {
            AxisKind::Periodic => [Face::Periodic; 2],
            AxisKind::Open => [Face::Outflow; 2],
        });
        let par = CompParams::air(1e-4, 0.6);
        let rule = WallRule::WallModel { law: Spalding::default(), y_min: Y_MIN };
        let t = Instant::now();
        let sim = WallSim::new(geo, par.base, faces, rule);
        line += &format!(", WallSim {:.1} s {}", t.elapsed().as_secs_f64(), mem());
        let t = Instant::now();
        let comp = CompWallSim::new(sim, par);
        line += &format!(", CompWallSim {:.1} s {}", t.elapsed().as_secs_f64(), mem());
        let t = Instant::now();
        let whole = comp.whole_table().expect("band kernel table");
        line += &format!(
            ", whole table {:.1} s {} ({} table nodes, {} ring cells)",
            t.elapsed().as_secs_f64(),
            mem(),
            whole.len(),
            whole.comp.ring_slot.len()
        );
        drop(comp);
        line += &format!(", stepper dropped {}; {}", mem(), table_bytes(&whole));
        println!("{line}");
    }
}
