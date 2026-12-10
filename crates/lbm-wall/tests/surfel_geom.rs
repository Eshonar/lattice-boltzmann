//! Wall elements (surfels) and their prism overlaps (`lbm_wall::surfel`): areas, overlaps
//! against the collected volumes, scaling, and the cost of building them.

mod common;

use common::{Channel, geometry};
use lbm_core::{C, Q};
use lbm_geom::{GridFrame, Surface, SurfaceOptions, shapes, vec3};
use lbm_wall::{AxisKind, WallGeometry};

const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];

/// Overlap statistics: (surfels, area, largest |sum scaled - C| / C, uncovered / sum C,
/// percentiles of sum raw / C over (node, direction) with C > 0).
fn stats(geo: &WallGeometry) -> (usize, f64, f64, f64, [f64; 3]) {
    let nn = geo.nodes.len();
    let mut raw = vec![[0.0; Q]; nn];
    for e in geo.surfel_raw() {
        raw[e.node as usize][e.p as usize] += e.volume;
    }
    let mut scaled = vec![[0.0; Q]; nn];
    for e in geo.all_surfel_entries() {
        scaled[e.node as usize][e.p as usize] += e.volume;
    }
    let mut worst: f64 = 0.0;
    let mut ctot = 0.0;
    let mut ratios = Vec::new();
    for b in 0..nn {
        if geo.nodes[b].ghost {
            continue;
        }
        for p in 0..Q {
            let c = geo.collected[b][p];
            if c > 0.0 {
                worst = worst.max((scaled[b][p] - c).abs() / c);
                ctot += c;
                ratios.push(raw[b][p] / c);
            } else {
                assert!(scaled[b][p] == 0.0, "node {b} dir {p} takes {} without C", scaled[b][p]);
            }
        }
    }
    ratios.sort_by(f64::total_cmp);
    let pct = |f: f64| ratios.get(((ratios.len() as f64 - 1.0) * f) as usize).copied().unwrap_or(0.0);
    let area: f64 = geo.surfels.iter().map(|s| s.piece_area).sum();
    (geo.surfels.len(), area, worst, geo.surfel_uncovered / ctot, [pct(0.05), pct(0.5), pct(0.95)])
}

#[test]
fn inclined_channel_overlaps_match_collected() {
    for (p, q, k) in [(1u32, 2u32, 8usize), (1, 3, 8), (1, 1, 8), (2, 3, 4)] {
        let r = f64::from(p * p + q * q).sqrt();
        let alpha = f64::from(p).atan2(f64::from(q));
        let n = [q as usize * k, p as usize * k, 1];
        let period = f64::from(p * q) * k as f64 / r;
        for a in [0.0, 0.3] {
            let ch = Channel {
                alpha,
                a,
                h: 0.75 * period,
                period,
            };
            let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
            let t0 = std::time::Instant::now();
            let geo = geometry(&mesh, n, P3, 1, |_| [0.0; 3]);
            let dt = t0.elapsed().as_secs_f64();
            let (ns, area, worst, unc, pct) = stats(&geo);
            // two walls per period across the box
            let want = 2.0 * (n[0] * n[1]) as f64 / period;
            println!(
                "tan {p}/{q} a {a}: {ns} surfels, area {area:.4} (plane {want:.4}), scaled err {worst:.1e}, \
                 uncovered {unc:.2e}, raw/C p5 {:.4} p50 {:.4} p95 {:.4}, {dt:.3} s",
                pct[0], pct[1], pct[2]
            );
            assert!(worst < 1e-12);
            assert!((area - want).abs() < 1e-9 * want, "area {area} vs {want}");
        }
    }
}

#[test]
fn sphere_overlaps() {
    for s in [1u32, 2, 4] {
        let (n, r) = (24usize, 6.3);
        let cen = 0.5 * n as f64;
        let mesh = shapes::icosphere(vec3(cen + 0.13, cen - 0.21, cen + 0.07), r, 4);
        let surface = Surface::new(&mesh, SurfaceOptions::default());
        let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
        let t0 = std::time::Instant::now();
        let geo = WallGeometry::from_surface(&surface, &frame, s, [n, n, n], P3, |_| [0.0; 3]);
        let dt = t0.elapsed().as_secs_f64();
        let (ns, area, worst, unc, pct) = stats(&geo);
        let wall_area: f64 = geo.nodes.iter().map(|x| x.wall_area).sum();
        // directions each surfel takes, and the largest normal deviation from the radial
        let mut dirs = 0usize;
        let mut dev: f64 = 0.0;
        // area of the surfels deviating more than 30 degrees
        let mut dev_area = 0.0;
        for (i, sf) in geo.surfels.iter().enumerate() {
            let e = geo.surfel_entries(i);
            let mut ps: Vec<u8> = e.iter().map(|x| x.p).collect();
            ps.dedup();
            dirs += ps.len();
            let d = [0, 1, 2].map(|a| sf.centroid[a] - [cen + 0.13, cen - 0.21, cen + 0.07][a]);
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let cosang = (d[0] * sf.normal[0] + d[1] * sf.normal[1] + d[2] * sf.normal[2]) / l;
            let ang = cosang.clamp(-1.0, 1.0).acos().to_degrees();
            dev = dev.max(ang);
            if ang > 30.0 {
                dev_area += sf.area;
            }
        }
        println!(
            "s {s}: {} nodes, {ns} surfels, area {area:.3} (node wall area {wall_area:.3}), \
             {:.1} dirs per surfel, normal dev {dev:.1} deg (area over 30 deg {dev_area:.3}), scaled err {worst:.1e}, uncovered {unc:.2e}, \
             raw/C p5 {:.3} p50 {:.3} p95 {:.3}, {dt:.2} s",
            geo.nodes.len(),
            dirs as f64 / ns as f64,
            pct[0],
            pct[1],
            pct[2]
        );
        assert!(worst < 1e-12);
        let _ = C;
    }
}
