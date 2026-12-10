//! The collected volume that no prism of a wall element reaches (`wall.md` 5.2, rule B since
//! 2026-12-08: the node's own element takes it, `WallGeometry::scale_surfels`; the measurement
//! was made for the earlier rule, the nearest element of the direction): its sum, and how far
//! the element that takes it lies from the node, on the RAE 2822 box of
//! `runs/pool/rae2/rae_l5.toml` (the box `WallPlan::build` makes) at the wall levels in
//! `LBM_WALL_LEVELS` (default 3 and 4). Decision data for the rule, not a check: ignored.

use std::fmt::Write as _;
use std::path::Path;

use lbm_core::{C, Q};
use lbm_geom::{GridFrame, Surface, SurfaceOptions, vec3};
use lbm_io::config::Config;
use lbm_sim::comp_wall::MARGIN;
use lbm_sim::wall::{FINE_CELLS, load_bodies};
use lbm_wall::{AxisKind, WallGeometry};

/// The box of wall nodes of `WallPlan::build` at level `lw`: the geometry, the cell size (m)
/// and the lower corner of box cell 0 (m).
fn wall_box(config: &Config, dir: &Path, lw: u32) -> (WallGeometry, f64, [f64; 3]) {
    let mesh = load_bodies(config, dir).expect("bodies");
    let d = &config.domain;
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
    let surface = Surface::new(&mesh, SurfaceOptions::default());
    let corner = [0, 1, 2].map(|a| d.min[a] + lo[a] as f64 * dx);
    let frame = GridFrame::new(vec3(corner[0], corner[1], corner[2]), dx);
    (WallGeometry::from_surface(&surface, &frame, FINE_CELLS, n, axes, |_| [0.0; 3]), dx, corner)
}

/// Distance between two points of the box (lattice units, periodic axes wrapped).
fn dist(geo: &WallGeometry, a: [f64; 3], b: [f64; 3]) -> f64 {
    let mut d2 = 0.0;
    for k in 0..3 {
        let mut d = a[k] - b[k];
        if geo.axes[k] == AxisKind::Periodic {
            let l = geo.n[k] as f64;
            d -= l * (d / l).round();
        }
        d2 += d * d;
    }
    d2.sqrt()
}

/// One uncovered (node, direction): its collected volume, the distance to the element the
/// rule gives it, to the nearest element of any direction, and whether the node has its own.
struct Uncovered {
    node: usize,
    p: usize,
    volume: f64,
    d_rule: f64,
    d_any: f64,
    own: bool,
}

const BINS: [f64; 6] = [1.0, 2.0, 4.0, 8.0, 16.0, f64::INFINITY];

fn histogram(list: &[Uncovered], key: impl Fn(&Uncovered) -> f64) -> [(usize, f64); 6] {
    let mut h = [(0usize, 0.0f64); 6];
    for u in list {
        let k = BINS.iter().position(|&b| key(u) < b).unwrap_or(5);
        h[k].0 += 1;
        h[k].1 += u.volume;
    }
    h
}

fn analyse(geo: &WallGeometry, dx: f64, corner: [f64; 3]) -> String {
    let nn = geo.nodes.len();
    let mut raw = vec![[0.0f64; Q]; nn];
    let mut takes: Vec<Vec<u32>> = vec![Vec::new(); Q];
    for e in geo.surfel_raw() {
        raw[e.node as usize][e.p as usize] += e.volume;
        takes[e.p as usize].push(e.surfel);
    }
    for t in &mut takes {
        t.sort_unstable();
        t.dedup();
    }
    let all: Vec<u32> = (0..geo.surfels.len() as u32).collect();
    let nearest = |x: [f64; 3], cands: &[u32]| -> (f64, u32) {
        let mut best = (f64::INFINITY, u32::MAX);
        for &s in cands {
            let d = dist(geo, x, geo.surfels[s as usize].centroid);
            if d < best.0 {
                best = (d, s);
            }
        }
        best
    };
    let mut ctot = 0.0;
    let mut ctot_wall = 0.0;
    let mut list = Vec::new();
    for (b, node) in geo.nodes.iter().enumerate() {
        if node.ghost {
            continue;
        }
        for p in 0..Q {
            let c = geo.collected[b][p];
            if c <= 0.0 {
                continue;
            }
            ctot += c;
            if p != Q / 2 {
                ctot_wall += c;
            }
            if raw[b][p] > 0.0 {
                continue;
            }
            let cands = if takes[p].is_empty() { &all } else { &takes[p] };
            let (d_rule, _) = nearest(node.centroid, cands);
            let (d_any, _) = nearest(node.centroid, &all);
            list.push(Uncovered {
                node: b,
                p,
                volume: c,
                d_rule,
                d_any,
                own: geo.surfel_of[b] != u32::MAX,
            });
        }
    }
    let unc: f64 = list.iter().map(|u| u.volume).sum();
    let mut out = String::new();
    let wall_nodes = geo.surfel_of.iter().filter(|&&s| s != u32::MAX).count();
    let _ = writeln!(
        out,
        "box {:?} ({:?}), {} nodes, {} surfels (wall nodes), cell {:.3e} m",
        geo.n, geo.axes, nn, wall_nodes, dx
    );
    let _ = writeln!(
        out,
        "  collected volume (non-ghost, moving directions) {ctot_wall:.4e} cells; uncovered {unc:.4e} \
         ({:.3e} of it) in {} (node, direction) pairs of {} nodes ({} of them without an own element)",
        unc / ctot_wall.max(f64::MIN_POSITIVE),
        list.len(),
        {
            let mut v: Vec<usize> = list.iter().map(|u| u.node).collect();
            v.dedup();
            v.len()
        },
        {
            let mut v: Vec<usize> = list.iter().filter(|u| !u.own).map(|u| u.node).collect();
            v.dedup();
            v.len()
        }
    );
    let _ = ctot;
    for (name, h) in [
        ("distance to the element of the rule", histogram(&list, |u| u.d_rule)),
        ("distance to the nearest element of any direction", histogram(&list, |u| u.d_any)),
    ] {
        let _ = writeln!(out, "  {name} (cells of the wall level): pairs / volume");
        let labels = ["< 1", "1-2", "2-4", "4-8", "8-16", ">= 16"];
        for (l, (c, v)) in labels.iter().zip(h) {
            let _ = writeln!(out, "    {l:>6}: {c:>7} / {v:.4e} ({:.1} %)", 100.0 * v / unc.max(f64::MIN_POSITIVE));
        }
    }
    let beyond: f64 = list.iter().filter(|u| u.d_rule > 4.0).map(|u| u.volume).sum();
    let _ = writeln!(
        out,
        "  beyond 4 cells (the copy depth of the pool): {} pairs, volume {beyond:.4e} ({:.3e} of the collected volume)",
        list.iter().filter(|u| u.d_rule > 4.0).count(),
        beyond / ctot_wall.max(f64::MIN_POSITIVE)
    );
    // by kind of direction and by node volume
    for k in 1..=3 {
        let v: f64 = list
            .iter()
            .filter(|u| C[u.p].iter().map(|&c| c * c).sum::<i32>() == k)
            .map(|u| u.volume)
            .sum();
        let _ = writeln!(out, "  directions with |c|^2 = {k}: uncovered {v:.4e}");
    }
    let own: f64 = list.iter().filter(|u| u.own).map(|u| u.volume).sum();
    let _ = writeln!(out, "  in nodes with an own element {own:.4e}, without {:.4e}", unc - own);
    // rounding crumbs of C = V - sum O against real volumes
    let crumb = |u: &Uncovered| u.volume < 1e-12 * geo.nodes[u.node].volume.max(1e-300);
    let crumbs: Vec<&Uncovered> = list.iter().filter(|u| crumb(u)).collect();
    let real: Vec<Uncovered> = list
        .iter()
        .filter(|u| !crumb(u))
        .map(|u| Uncovered { node: u.node, p: u.p, volume: u.volume, d_rule: u.d_rule, d_any: u.d_any, own: u.own })
        .collect();
    let _ = writeln!(
        out,
        "  rounding crumbs (C < 1e-12 V): {} pairs, volume {:.3e}, farthest {:.2} cells; real: {} pairs, volume {:.4e}",
        crumbs.len(),
        crumbs.iter().map(|u| u.volume).sum::<f64>(),
        crumbs.iter().map(|u| u.d_rule).fold(0.0, f64::max),
        real.len(),
        real.iter().map(|u| u.volume).sum::<f64>()
    );
    let _ = writeln!(out, "  real ones by distance to the element of the rule: pairs / volume / largest C / largest C/V");
    let labels = ["< 1", "1-2", "2-4", "4-8", "8-16", ">= 16"];
    for (k, l) in labels.iter().enumerate() {
        let lo = if k == 0 { 0.0 } else { BINS[k - 1] };
        let sel: Vec<&Uncovered> = real.iter().filter(|u| u.d_rule >= lo && u.d_rule < BINS[k]).collect();
        let v: f64 = sel.iter().map(|u| u.volume).sum();
        let cmax = sel.iter().map(|u| u.volume).fold(0.0, f64::max);
        let rmax = sel.iter().map(|u| u.volume / geo.nodes[u.node].volume).fold(0.0, f64::max);
        let _ = writeln!(out, "    {l:>6}: {:>7} / {v:.4e} / {cmax:.3e} / {rmax:.3e}", sel.len());
    }
    // the real ones whose own element takes no particles of the direction
    let taken: std::collections::HashSet<(u32, usize)> =
        geo.surfel_raw().iter().map(|e| (e.surfel, e.p as usize)).collect();
    let own_takes = |u: &Uncovered| {
        let s = geo.surfel_of[u.node];
        s != u32::MAX && taken.contains(&(s, u.p))
    };
    let _ = writeln!(
        out,
        "  real ones whose own element has prisms of the direction: {} of {}",
        real.iter().filter(|u| own_takes(u)).count(),
        real.len()
    );
    let mut far_real: Vec<&Uncovered> = real.iter().collect();
    far_real.sort_by(|a, b| b.volume.total_cmp(&a.volume));
    let _ = writeln!(out, "  largest real ones (node cell, centroid in m, direction, C, V, distances rule / any):");
    for u in far_real.iter().take(8) {
        let nd = &geo.nodes[u.node];
        let xm = [0, 1, 2].map(|a| corner[a] + nd.centroid[a] * dx);
        let _ = writeln!(
            out,
            "    {:?} ({:+.4}, {:+.4}, {:+.4}) c {:?} C {:.3e} V {:.3} d {:.2} / {:.2}",
            nd.cell, xm[0], xm[1], xm[2], C[u.p], u.volume, nd.volume, u.d_rule, u.d_any
        );
    }
    // the farthest ones
    let mut far: Vec<&Uncovered> = list.iter().collect();
    far.sort_by(|a, b| b.d_rule.total_cmp(&a.d_rule));
    let _ = writeln!(out, "  farthest (node cell, centroid in m, direction, C, distances rule / any, own element):");
    for u in far.iter().take(8) {
        let nd = &geo.nodes[u.node];
        let xm = [0, 1, 2].map(|a| corner[a] + nd.centroid[a] * dx);
        let _ = writeln!(
            out,
            "    {:?} ({:+.4}, {:+.4}, {:+.4}) c {:?} C {:.3e} (V {:.3}) d {:.2} / {:.2} {}",
            nd.cell, xm[0], xm[1], xm[2], C[u.p], u.volume, nd.volume, u.d_rule, u.d_any, u.own
        );
    }
    out
}

#[test]
#[ignore = "decision data on the RAE box (minutes, several GB)"]
fn uncovered_collected_volume_on_the_rae_box() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let case = root.join("runs/pool/rae2/rae_l5.toml");
    let config = Config::load(&case).expect("case");
    let dir = case.parent().expect("case dir").to_path_buf();
    let levels: Vec<u32> = std::env::var("LBM_WALL_LEVELS")
        .unwrap_or_else(|_| "3,4".into())
        .split(',')
        .map(|s| s.trim().parse().expect("level"))
        .collect();
    for lw in levels {
        let t = std::time::Instant::now();
        let (geo, dx, corner) = wall_box(&config, &dir, lw);
        let built = t.elapsed().as_secs_f64();
        let text = format!("wall level {lw} (built in {built:.1} s)\n{}", analyse(&geo, dx, corner));
        print!("{text}");
        let out = root.join(format!("runs/wall/surfel_uncovered_l{lw}.txt"));
        std::fs::write(&out, &text).expect("write");
    }
}
