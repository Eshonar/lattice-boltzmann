//! The kernel table of the compressible walls on a part box (a box of wall nodes cut out of a
//! larger periodic level, with a boundary layer on its open faces) against the table of the
//! whole periodic box (`docs/spec/wall_kernel.md` 8.9, W4b): with the cells mapped to the
//! same slots and the same lower corner, every node, link and wall element has the same
//! values. (The geometry of the cut is computed relative to the lower corner of the box: a
//! box starting elsewhere has other rounding in wall distances and overlap volumes.)

use lbm_comp::CompParams as RefParams;
use lbm_geom::{GridFrame, Surface, SurfaceOptions, shapes, vec3};
use lbm_wall::sim::comp::CompKernelTable;
use lbm_wall::{AxisKind, CompWallSim, Face, KernelTable, Spalding, WallGeometry, WallRule, WallSim};

const Q: usize = 27;
const N: i64 = 32;

fn tables(rule: WallRule, part: bool) -> (KernelTable, CompKernelTable) {
    let mesh = shapes::icosphere(vec3(16.137, 15.927, 16.273), 3.3, 4);
    let surface = Surface::new(&mesh, SurfaceOptions::default());
    // both boxes start at cell 7 of the level (the whole one wraps around): the geometry is
    // computed relative to the lower corner, and its rounding depends on where that is
    let lo = 7i64;
    let (n, axes, faces) = if part {
        (18usize, [AxisKind::Open; 3], [[Face::Outflow; 2]; 3])
    } else {
        (N as usize, [AxisKind::Periodic; 3], [[Face::Periodic; 2]; 3])
    };
    let frame = GridFrame::new(vec3(lo as f64, lo as f64, lo as f64), 1.0);
    let geo = WallGeometry::from_surface(&surface, &frame, 4, [n; 3], axes, |_| [0.0; 3]);
    let par = RefParams::air(0.02, 0.6);
    let sim = WallSim::new(geo, par.base, faces, rule);
    let comp = CompWallSim::new(sim, par);
    // the slot of a cell: its index in the whole box
    comp.kernel_table(|c| {
        let g = c.map(|v| (v + lo).rem_euclid(N));
        g[0] + N * (g[1] + N * g[2])
    })
    .expect("kernel table")
}

#[test]
fn the_part_box_has_the_table_of_the_whole_box() {
    let mut report = Vec::new();
    for (name, rule) in [
        ("bounce-back", WallRule::BounceBack),
        (
            "wall model",
            WallRule::WallModel {
                law: Spalding::default(),
                y_min: 0.75,
            },
        ),
    ] {
        let (pt, pc) = tables(rule, true);
        let (wt, wc) = tables(rule, false);
        assert_eq!(pt.len(), wt.len(), "{name}: table nodes");
        let index: std::collections::HashMap<i64, usize> =
            wt.node_slot.iter().enumerate().map(|(i, &s)| (s, i)).collect();
        let map: Vec<usize> = pt.node_slot.iter().map(|s| index[s]).collect();
        let ordered = map.windows(2).all(|w| w[0] < w[1]);
        let mut diffs: Vec<String> = Vec::new();
        let mut note = |what: &str, i: usize, a: String, b: String| {
            if a != b && diffs.iter().filter(|d| d.starts_with(what)).count() < 3 {
                diffs.push(format!("{what} node {i} (slot {}): part {a} whole {b}", pt.node_slot[i]));
            }
        };
        let slot_p = |t: i64| if t >= 0 { pt.node_slot[t as usize] } else { t };
        let slot_w = |t: i64| if t >= 0 { wt.node_slot[t as usize] } else { t };
        for (i, &j) in map.iter().enumerate() {
            let bits = |v: &[f64]| format!("{:?}", v.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            note("kind", i, format!("{}", pt.kind[i]), format!("{}", wt.kind[j]));
            note("volume", i, bits(&[pt.volume[i]]), bits(&[wt.volume[j]]));
            note("in_case", i, format!("{:?}", &pt.in_case[i * Q..(i + 1) * Q]), format!("{:?}", &wt.in_case[j * Q..(j + 1) * Q]));
            let ins = |t: &KernelTable, k: usize, sl: &dyn Fn(i64) -> i64| {
                let r = t.in_start[k * Q] as usize..t.in_start[(k + 1) * Q] as usize;
                (r.clone().map(|e| sl(t.in_node[e])).collect::<Vec<_>>(), bits(&t.in_w[r]))
            };
            note("in_node", i, format!("{:?}", ins(&pt, i, &slot_p)), format!("{:?}", ins(&wt, j, &slot_w)));
            note("refl_w", i, bits(&pt.refl_w[i * Q..(i + 1) * Q]), bits(&wt.refl_w[j * Q..(j + 1) * Q]));
            let cols = |t: &KernelTable, k: usize| {
                let r = t.col_start[k] as usize..t.col_start[k + 1] as usize;
                (t.col_dir[r.clone()].to_vec(), bits(&t.col_vol[r]))
            };
            note("collected", i, format!("{:?}", cols(&pt, i)), format!("{:?}", cols(&wt, j)));
            note("geom", i, bits(&pt.geom[i]), bits(&wt.geom[j]));
            note("frame", i, bits(&pt.frame[i]), bits(&wt.frame[j]));
            note("cap_inv", i, bits(&pt.cap_inv[i]), bits(&wt.cap_inv[j]));
            note("wall_y", i, bits(&[pt.wall_y[i]]), bits(&[wt.wall_y[j]]));
            note("area", i, bits(&[pt.area[i]]), bits(&[wt.area[j]]));
            note("sample", i, format!("{} {}", pt.sample_ref[i], pt.sample_y[i].to_bits()), format!("{} {}", wt.sample_ref[j], wt.sample_y[j].to_bits()));
            note("grad_ref", i, format!("{:?}", pt.grad_ref[i]), format!("{:?}", wt.grad_ref[j]));
            note("mass_g", i, bits(&pt.mass_g[i]), bits(&wt.mass_g[j]));
            note("out_slot", i, format!("{:?}", &pt.out_slot[i * Q..(i + 1) * Q]), format!("{:?}", &wt.out_slot[j * Q..(j + 1) * Q]));
            let nd = |t: &KernelTable, k: usize| {
                if t.nd_start.is_empty() {
                    return (Vec::new(), String::new());
                }
                let r = t.nd_start[k] as usize..t.nd_start[k + 1] as usize;
                let owner = |s: i64| t.node_slot[t.sf_owner[s as usize] as usize];
                (
                    r.clone().map(|e| (owner(t.nd_surfel[e]), t.nd_dir[e])).collect::<Vec<_>>(),
                    bits(&t.nd_vol[r]),
                )
            };
            note("node overlaps", i, format!("{:?}", nd(&pt, i)), format!("{:?}", nd(&wt, j)));
        }
        // wall elements, by owner
        let surfels = |t: &KernelTable| {
            let mut v: Vec<(i64, String)> = (0..t.n_surfels())
                .map(|s| {
                    let r = t.sf_start[s] as usize..t.sf_start[s + 1] as usize;
                    let entries: Vec<(i64, u8, u64)> =
                        r.map(|e| (t.node_slot[t.sf_node[e] as usize], t.sf_dir[e], t.sf_vol[e].to_bits())).collect();
                    (
                        t.node_slot[t.sf_owner[s] as usize],
                        format!("{:?} {} {:?}", t.sf_normal[s].map(f64::to_bits), t.sf_area[s].to_bits(), entries),
                    )
                })
                .collect();
            v.sort();
            v
        };
        let (sp, sw) = (surfels(&pt), surfels(&wt));
        let surfel_diff = sp.len().abs_diff(sw.len()) + sp.iter().zip(&sw).filter(|(a, b)| a != b).count();
        // compressible part: ring cells, links and the mask as sets of slots
        let masked = |t: &KernelTable, c: &CompKernelTable, m: i64| {
            let n = t.len() as i64;
            if m < n { t.node_slot[m as usize] } else { c.ring_slot[(m - n) as usize] }
        };
        let mut rp = pc.ring_slot.clone();
        let mut rw = wc.ring_slot.clone();
        rp.sort();
        rw.sort();
        let links = |t: &KernelTable, c: &CompKernelTable| {
            let mut v: Vec<(i64, i64, u8, u64)> = (0..c.lk_a.len())
                .map(|k| (masked(t, c, c.lk_a[k]), masked(t, c, c.lk_b[k]), c.lk_q[k], c.lk_o[k].to_bits()))
                .collect();
            v.sort();
            v
        };
        let (lp, lw) = (links(&pt, &pc), links(&wt, &wc));
        let link_diff = lp.len().abs_diff(lw.len()) + lp.iter().zip(&lw).filter(|(a, b)| a != b).count();
        let line = format!(
            "{name}: {} table nodes (order kept: {ordered}), {} ring cells (same: {}), {} links ({link_diff} differ), {} surfels ({surfel_diff} differ), mixing slots {} / {}, energy items {} / {}; node differences {}",
            pt.len(),
            pc.ring_slot.len(),
            rp == rw,
            lp.len(),
            sp.len(),
            pc.mx_node.len(),
            wc.mx_node.len(),
            pc.eg_item.len(),
            wc.eg_item.len(),
            diffs.len()
        );
        println!("{line}");
        for d in &diffs {
            println!("  {d}");
        }
        report.push((line, diffs.is_empty() && rp == rw && link_diff == 0 && surfel_diff == 0));
    }
    for (line, ok) in report {
        assert!(ok, "{line}");
    }
}
