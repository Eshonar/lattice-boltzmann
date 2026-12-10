//! The static grid of a straight-wing case: the wall band of one body at its wall level
//! (`lbm_mesh::Bands`) around a surface file, optionally nested shells around the body and a
//! wake box (`refine_to_rules_pinned`), and what it costs per level.
//!
//! ```text
//! airfoil_grid <stl> <alpha deg> <xmin> <xmax> <ymin> <ymax> <zmin> <zmax> <dx0> <wall level>
//!              [margin=2] [solid=M] [interior=filled|holes] [near=B] [wake=LEVEL,XEND,HALF] [check]
//!              [rule=sphere|box] [vtk=DIR] [window=X0,X1,Y0,Y1]
//! ```
//!
//! Lengths in the units of the file (the box must be a whole number of level-0 patches wide,
//! z periodic). The body is turned about z by `-alpha` (nose up for alpha > 0).
//!
//! - `margin`: layers of wall-level patches around the wall patches (`Pinned::margin`).
//! - `solid`: of those, the layers kept on the solid side (`Pinned::solid_margin`, default
//!   `margin`); with `interior=holes` the patches farther inside are absent.
//! - `interior=holes` leaves the inside of the body without patches; `filled` meshes it.
//! - `near=B`: every patch within `B` cells of its level from the surface is at least on that
//!   level (shells of `B` cells per level around the band, up to the wall level minus one).
//! - `wake=LEVEL,XEND,HALF`: the box from x = 0 to `XEND`, `HALF` above and below the trailing
//!   edge, is at least on `LEVEL`.
//! - `check`: runs `check_topology` and `check_pinned` on the result (seconds to minutes).
//! - `rule`: how a patch is put on a side of the wall. `sphere` (default): `patch_side` alone,
//!   one distance query; a patch whose circumscribed ball reaches the wall counts as touching
//!   it, so some patches entirely inside the body stay as wall patches or as grid. `box`: such
//!   a patch is checked against the triangles; if its box misses the wall it is fluid or solid
//!   by the sign at its centre. Both are exact for the far side and hereditary.
//! - `vtk=DIR`: writes the grid for ParaView (VTK XML, binary), one file per level.
//!   `grid.vtm` opens every cell in memory, level by level: `cells/level0.vti` is level 0,
//!   the uniform root grid, as an image (cells where a refined level-0 position is not kept
//!   are hidden by `vtkGhostType`); `cells/levelL.vtu` holds the cells of the real, ghost and
//!   covered patches of level L as hexahedra (corner points shared within a patch), and every
//!   absent position as one box. `patches.vtm` opens the patches as boxes (the memory blocks).
//!   `surface.vtu`, the turned surface, is apart. Cell data: `level`, `role` (0 real, 1 ghost,
//!   2 covered, 3 absent), `band` (1 band, 2 wall patch), and `solid` (centre of the cell in
//!   the body) on the cells or `side` (0 fluid, 1 wall, 2 solid, by `rule`) on the boxes.
//! - `window=X0,X1,Y0,Y1`: only the cells of the patches that reach into this window (default:
//!   the whole box).
//!
//! Prints the real, ghost and covered patches of every level and the memory at 470 bytes per
//! cell (two distribution buffers) and 260 (one buffer). Without `near` and `wake` this is
//! `Bands::base()`: the coarsest grid that holds the band, with the 2:1 rule.
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use lbm_geom::TriMesh;
use lbm_geom::{
    Aabb, GridFrame, LoadOptions, PatchSide, Surface, SurfaceOptions, Transform, load_mesh, vec3,
};
use lbm_mesh::{
    Bands, Domain, ForcedLevel, Limits, PatchKey, Pinned, RegridConfig, Role, Topology, Tuning,
    check_pinned, check_topology, refine_to_rules_pinned,
};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 11 {
        eprintln!(
            "usage: airfoil_grid <stl> <alpha deg> <xmin> <xmax> <ymin> <ymax> <zmin> <zmax> <dx0> <wall level> [margin=2] [solid=M] [interior=filled|holes] [near=B] [wake=LEVEL,XEND,HALF] [check] [vtk=DIR] [window=X0,X1,Y0,Y1]"
        );
        std::process::exit(2);
    }
    let f = |i: usize| a[i].parse::<f64>().expect("number");
    let alpha = f(2);
    let lo = [f(3), f(5), f(7)];
    let hi = [f(4), f(6), f(8)];
    let dx0 = f(9);
    let level: u8 = a[10].parse().expect("level");
    let (mut margin, mut solid, mut holes, mut near, mut wake, mut check) = (
        2u8,
        None::<u8>,
        false,
        None::<f64>,
        None::<(u8, f64, f64)>,
        false,
    );
    let (mut vtk, mut window, mut rule) = (None::<String>, None::<[f64; 4]>, "sphere");
    for opt in &a[11..] {
        if opt == "check" {
            check = true;
            continue;
        }
        let (k, v) = opt.split_once('=').expect("options are key=value");
        match k {
            "margin" => margin = v.parse().expect("margin"),
            "solid" => solid = Some(v.parse().expect("solid")),
            "vtk" => vtk = Some(v.to_string()),
            "rule" => {
                rule = match v {
                    "sphere" => "sphere",
                    "box" => "box",
                    _ => panic!("rule is sphere or box"),
                }
            }
            "window" => {
                let p: Vec<f64> = v.split(',').map(|s| s.parse().expect("window")).collect();
                window = Some([p[0], p[1], p[2], p[3]]);
            }
            "interior" => holes = v == "holes",
            "near" => near = Some(v.parse().expect("near")),
            "wake" => {
                let p: Vec<f64> = v.split(',').map(|s| s.parse().expect("wake")).collect();
                wake = Some((p[0] as u8, p[1], p[2]));
            }
            _ => panic!("unknown option {k}"),
        }
    }
    let solid_margin = solid.unwrap_or(margin);
    let patch = 4.0 * dx0;
    let mut n0 = [0u32; 3];
    for k in 0..3 {
        let n = (hi[k] - lo[k]) / patch;
        assert!(
            (n - n.round()).abs() < 1e-9,
            "axis {k}: {n} level-0 patches is not whole"
        );
        n0[k] = n.round() as u32;
    }
    let t0 = Instant::now();
    let opts = LoadOptions {
        transform: Transform::from_euler_xyz_deg(0.0, 0.0, -alpha),
        ..LoadOptions::default()
    };
    let loaded = load_mesh(&a[1], &opts).expect("surface file");
    let surface = Surface::new(&loaded.mesh, SurfaceOptions::default());
    println!(
        "{}: {} triangles, alpha {alpha} deg; box {lo:?} .. {hi:?}, dx0 {dx0}, level-0 patches {n0:?}, wall level {level} (dx {:.6e}), margin {margin} (solid side {solid_margin}), rule {rule}, inside of the body {}, near {near:?}, wake {wake:?}",
        a[1],
        loaded.mesh.triangles.len(),
        dx0 / f64::from(1u32 << level),
        if holes { "without patches" } else { "meshed" }
    );
    let origin = vec3(lo[0], lo[1], lo[2]);
    let dx_of = |l: u8| dx0 / (1u64 << l) as f64;
    let side = |k: PatchKey| {
        let fr = GridFrame::new(origin, dx_of(k.level));
        let c = k.coords.map(i64::from);
        let s = surface.patch_side(&fr, c, 0.0);
        if rule != "box" || s != PatchSide::Wall {
            return s;
        }
        // The ball around the patch reaches the wall; the box itself may not. A box that no
        // triangle meets lies on one side (padded by a hair so that a touch counts).
        let w = 4.0 * dx_of(k.level);
        let pad = 1e-9 * w;
        let min = [0, 1, 2].map(|i| lo[i] + w * c[i] as f64);
        let bx = Aabb {
            min: vec3(min[0] - pad, min[1] - pad, min[2] - pad),
            max: vec3(min[0] + w + pad, min[1] + w + pad, min[2] + w + pad),
        };
        if surface.intersects_box(&bx) {
            PatchSide::Wall
        } else if surface.distance(vec3(min[0] + 0.5 * w, min[1] + 0.5 * w, min[2] + 0.5 * w)) < 0.0
        {
            PatchSide::Solid
        } else {
            PatchSide::Fluid
        }
    };
    let touches = |k: PatchKey| side(k) == PatchSide::Wall;
    let absent = |k: PatchKey| side(k) == PatchSide::Solid;
    let domain = Domain::new(n0, [false, false, true]).expect("domain");
    let wall = Pinned {
        level,
        margin,
        solid_margin,
        touches: &touches,
        absent: if holes { Some(&absent) } else { None },
    };
    let bands = Bands::build(domain, &[wall]).expect("bands");
    println!("band built in {:.1} s", t0.elapsed().as_secs_f64());

    // Nested shells: level l wherever the patch comes within `b` cells of level l of the wall.
    let shells = |k: PatchKey| -> u8 {
        let Some(b) = near else { return 0 };
        let dx = dx_of(k.level);
        let c = [0, 1, 2].map(|i| lo[i] + (4.0 * k.coords[i] as f64 + 2.0) * dx);
        // Signed distance of the centre (positive in the fluid); the patch reaches half its
        // diagonal farther. Patches entirely inside the body are left to the band.
        let half = 2.0 * 3f64.sqrt() * dx;
        let d = surface
            .sample(vec3(c[0], c[1], c[2]))
            .map_or(f64::INFINITY, |s| s.distance);
        if d < -half {
            return 0;
        }
        let d = (d - half).max(0.0);
        if d == 0.0 {
            return level.saturating_sub(1);
        }
        let l = (b * dx0 / d).log2().floor();
        if l < 0.0 {
            0
        } else {
            (l as u8).min(level.saturating_sub(1))
        }
    };
    // The trailing edge of the turned body: chord 1 along +x before the turn.
    let te = [alpha.to_radians().cos(), -alpha.to_radians().sin()];
    let wake_rule = |k: PatchKey| -> u8 {
        let Some((lw, xend, half)) = wake else {
            return 0;
        };
        let dx = dx_of(k.level);
        let x0 = lo[0] + 4.0 * k.coords[0] as f64 * dx;
        let y0 = lo[1] + 4.0 * k.coords[1] as f64 * dx;
        let (x1, y1) = (x0 + 4.0 * dx, y0 + 4.0 * dx);
        if x1 >= 0.0 && x0 <= xend && y1 >= te[1] - half && y0 <= te[1] + half {
            lw
        } else {
            0
        }
    };
    let topo: Topology = if near.is_some() || wake.is_some() {
        let t1 = Instant::now();
        let cfg = RegridConfig::new(level, Limits::UNLIMITED, Tuning::balanced());
        let rules: [&ForcedLevel<'_>; 2] = [&shells, &wake_rule];
        let t = refine_to_rules_pinned(bands.base(), &cfg, &rules, &bands).expect("refine");
        println!("refined in {:.1} s", t1.elapsed().as_secs_f64());
        t
    } else {
        bands.base().clone()
    };
    println!("| level | dx | real | ghost | covered | cells | GB at 470 B | GB at 260 B |");
    println!("|---|---|---|---|---|---|---|---|");
    let (mut cells_all, mut real_all, mut work_real) = (0u64, 0u64, 0f64);
    for l in 0..topo.num_levels() {
        let c = topo.level_counts(l);
        let cells = c.cells();
        cells_all += cells;
        real_all += c.real * 64;
        work_real += (c.real * 64) as f64 * (1u64 << l) as f64;
        println!(
            "| {l} | {:.4e} | {} | {} | {} | {} | {:.2} | {:.2} |",
            dx_of(l as u8),
            c.real,
            c.ghost,
            c.covered,
            cells,
            cells as f64 * 470e-9,
            cells as f64 * 260e-9
        );
    }
    let inside: Vec<u64> = (0..topo.num_levels())
        .map(|l| {
            topo.leaves()
                .iter()
                .filter(|k| k.level as usize == l && absent(**k))
                .count() as u64
        })
        .collect();
    let inside_cells: u64 = inside.iter().sum::<u64>() * 64;
    println!(
        "real patches entirely inside the body, per level: {inside:?} = {inside_cells} cells, {:.2} GB at 470 B",
        inside_cells as f64 * 470e-9
    );
    if let Some(dir) = &vtk {
        let t3 = Instant::now();
        let dir = Path::new(dir);
        std::fs::create_dir_all(dir).expect("output directory");
        let grid = GridOut {
            topo: &topo,
            bands: &bands,
            lo,
            dx0,
            n0,
        };
        let side_code = |k: PatchKey| match side(k) {
            PatchSide::Fluid => 0u8,
            PatchSide::Wall => 1,
            PatchSide::Solid => 2,
        };
        let inside = |p: [f64; 3]| {
            surface
                .sample(vec3(p[0], p[1], p[2]))
                .is_some_and(|s| s.distance < 0.0)
        };
        let report = |path: &Path, cells: usize| {
            println!(
                "{}: {cells} cells, {:.1} MB",
                path.display(),
                std::fs::metadata(path).map_or(0, |m| m.len()) as f64 / 1e6
            );
        };
        // Every cell in memory, one file per level: level 0 (the uniform root grid) as an
        // image, the others as hexahedra.
        std::fs::create_dir_all(dir.join("cells")).expect("output directory");
        let mut cell_files = Vec::new();
        let file = "cells/level0.vti".to_string();
        let n = grid
            .level0_image(&dir.join(&file), window, &side_code, &inside)
            .expect("write vti");
        report(&dir.join(&file), n);
        cell_files.push(("level 0".to_string(), file));
        for l in 1..topo.num_levels() as u8 {
            let v = grid.cells(l, window, &side_code, &inside);
            if v.types.is_empty() {
                continue;
            }
            let file = format!("cells/level{l}.vtu");
            v.write(&dir.join(&file)).expect("write vtu");
            report(&dir.join(&file), v.types.len());
            cell_files.push((format!("level {l}"), file));
        }
        // The patches as boxes (the memory blocks), one file per level.
        std::fs::create_dir_all(dir.join("patches")).expect("output directory");
        let mut patch_files = Vec::new();
        for l in 0..topo.num_levels() as u8 {
            let v = grid.patches(l, &side_code);
            let file = format!("patches/level{l}.vtu");
            v.write(&dir.join(&file)).expect("write vtu");
            report(&dir.join(&file), v.types.len());
            patch_files.push((format!("level {l}"), file));
        }
        let path = dir.join("surface.vtu");
        let v = surface_vtu(&loaded.mesh);
        v.write(&path).expect("write vtu");
        report(&path, v.types.len());
        write_vtm(&dir.join("grid.vtm"), &[("cells", &cell_files)]).expect("write vtm");
        write_vtm(&dir.join("patches.vtm"), &[("patches", &patch_files)]).expect("write vtm");
        println!(
            "grid.vtm: every cell by level; patches.vtm: the patches as boxes by level; surface.vtu apart"
        );
        println!("vtk written in {:.1} s", t3.elapsed().as_secs_f64());
    }
    if check {
        let t2 = Instant::now();
        let r = check_topology(&topo).expect("check_topology");
        println!("check_topology: {r:?}");
        let p = check_pinned(&topo, &[wall]).expect("check_pinned");
        println!("check_pinned: {p:?} ({:.1} s)", t2.elapsed().as_secs_f64());
    }
    println!(
        "total: {cells_all} cells ({real_all} in real patches), {:.1} GB at 470 B, {:.1} GB at 260 B; real cell updates per level-0 step {work_real:.4e}; absent volume {:.4e}",
        cells_all as f64 * 470e-9,
        cells_all as f64 * 260e-9,
        topo.absent_volume()
    );
}

const VTK_TRIANGLE: u8 = 5;
const VTK_HEXAHEDRON: u8 = 12;

/// A VTK XML unstructured grid in one piece, binary appended (raw), with `u8` cell data.
/// Points are shared only among the cells of one patch.
struct Vtu {
    points: Vec<[f32; 3]>,
    conn: Vec<i32>,
    offsets: Vec<i32>,
    types: Vec<u8>,
    data: Vec<(&'static str, Vec<u8>)>,
}

impl Vtu {
    fn new(names: &[&'static str]) -> Vtu {
        Vtu {
            points: Vec::new(),
            conn: Vec::new(),
            offsets: Vec::new(),
            types: Vec::new(),
            data: names.iter().map(|&n| (n, Vec::new())).collect(),
        }
    }

    /// Closes a cell whose points are already in `conn`: VTK offsets are the cell ends.
    fn push_values(&mut self, kind: u8, values: &[u8]) {
        assert_eq!(values.len(), self.data.len());
        self.offsets.push(self.conn.len() as i32);
        self.types.push(kind);
        for (d, &v) in self.data.iter_mut().zip(values) {
            d.1.push(v);
        }
    }

    /// One cell with its own points.
    fn cell(&mut self, kind: u8, corners: &[[f64; 3]], values: &[u8]) {
        let base = self.points.len() as i32;
        self.points
            .extend(corners.iter().map(|p| p.map(|v| v as f32)));
        self.conn.extend(base..base + corners.len() as i32);
        self.push_values(kind, values);
    }

    /// The 4 x 4 x 4 cells of one patch, lower corner `a`, cell size `dx`, on 5 x 5 x 5 shared
    /// points; `values(i, j, k)` for the cell `i` along x, `j` along y and `k` along z.
    fn patch_hexes(
        &mut self,
        a: [f64; 3],
        dx: f64,
        values: impl Fn(usize, usize, usize) -> [u8; 4],
    ) {
        let base = self.points.len() as i32;
        for k in 0..5 {
            for j in 0..5 {
                for i in 0..5 {
                    let p = [
                        a[0] + dx * i as f64,
                        a[1] + dx * j as f64,
                        a[2] + dx * k as f64,
                    ];
                    self.points.push(p.map(|v| v as f32));
                }
            }
        }
        let at = |i: usize, j: usize, k: usize| base + (i + 5 * j + 25 * k) as i32;
        for k in 0..4 {
            for j in 0..4 {
                for i in 0..4 {
                    self.conn.extend([
                        at(i, j, k),
                        at(i + 1, j, k),
                        at(i + 1, j + 1, k),
                        at(i, j + 1, k),
                        at(i, j, k + 1),
                        at(i + 1, j, k + 1),
                        at(i + 1, j + 1, k + 1),
                        at(i, j + 1, k + 1),
                    ]);
                    self.push_values(VTK_HEXAHEDRON, &values(i, j, k));
                }
            }
        }
    }

    fn write(&self, path: &Path) -> std::io::Result<()> {
        let np = self.points.len();
        let nc = self.types.len();
        let nk = self.conn.len();
        // Opening tag (without the offset) and byte length of every appended block, in order.
        let mut blocks: Vec<(String, usize)> = vec![
            (
                r#"<DataArray type="Float32" NumberOfComponents="3" format="appended""#.into(),
                np * 12,
            ),
            (
                r#"<DataArray type="Int32" Name="connectivity" format="appended""#.into(),
                nk * 4,
            ),
            (
                r#"<DataArray type="Int32" Name="offsets" format="appended""#.into(),
                nc * 4,
            ),
            (
                r#"<DataArray type="UInt8" Name="types" format="appended""#.into(),
                nc,
            ),
        ];
        for (name, _) in &self.data {
            blocks.push((
                format!(r#"<DataArray type="UInt8" Name="{name}" format="appended""#),
                nc,
            ));
        }
        let mut offset = 0usize;
        let tags: Vec<String> = blocks
            .iter()
            .map(|(open, len)| {
                let t = format!(r#"{open} offset="{offset}"/>"#);
                offset += 8 + len;
                t
            })
            .collect();
        let mut w = BufWriter::with_capacity(1 << 22, File::create(path)?);
        writeln!(w, r#"<?xml version="1.0"?>"#)?;
        writeln!(
            w,
            r#"<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">"#
        )?;
        writeln!(w, "<UnstructuredGrid>")?;
        writeln!(w, r#"<Piece NumberOfPoints="{np}" NumberOfCells="{nc}">"#)?;
        writeln!(w, "<Points>\n{}\n</Points>", tags[0])?;
        writeln!(
            w,
            "<Cells>\n{}\n{}\n{}\n</Cells>",
            tags[1], tags[2], tags[3]
        )?;
        if let Some((first, _)) = self.data.first() {
            writeln!(w, r#"<CellData Scalars="{first}">"#)?;
            for t in &tags[4..] {
                writeln!(w, "{t}")?;
            }
            writeln!(w, "</CellData>")?;
        }
        writeln!(w, "</Piece>\n</UnstructuredGrid>")?;
        w.write_all(b"<AppendedData encoding=\"raw\">\n_")?;
        let header =
            |w: &mut BufWriter<File>, bytes: usize| w.write_all(&(bytes as u64).to_le_bytes());
        header(&mut w, np * 12)?;
        for p in &self.points {
            for v in p {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        header(&mut w, nk * 4)?;
        for c in &self.conn {
            w.write_all(&c.to_le_bytes())?;
        }
        header(&mut w, nc * 4)?;
        for o in &self.offsets {
            w.write_all(&o.to_le_bytes())?;
        }
        header(&mut w, nc)?;
        w.write_all(&self.types)?;
        for (_, d) in &self.data {
            header(&mut w, nc)?;
            w.write_all(d)?;
        }
        w.write_all(b"\n</AppendedData>\n</VTKFile>\n")?;
        w.flush()
    }
}

/// The surface as triangles.
fn surface_vtu(mesh: &TriMesh) -> Vtu {
    let mut v = Vtu::new(&[]);
    for t in &mesh.triangles {
        let c = t.map(|i| {
            let p = mesh.vertices[i as usize];
            [p.x, p.y, p.z]
        });
        v.cell(VTK_TRIANGLE, &c, &[]);
    }
    v
}

/// What the grid files are made from.
struct GridOut<'a> {
    topo: &'a Topology,
    bands: &'a Bands,
    lo: [f64; 3],
    dx0: f64,
    /// Level-0 patches per axis.
    n0: [u32; 3],
}

impl GridOut<'_> {
    /// Lower and upper corner of the box of a patch position.
    fn bounds(&self, k: PatchKey) -> ([f64; 3], [f64; 3]) {
        let w = 4.0 * self.dx0 / f64::from(1u32 << k.level);
        let a = [0, 1, 2].map(|i| self.lo[i] + w * f64::from(k.coords[i]));
        (a, a.map(|v| v + w))
    }

    /// 1 for a band patch, 2 for a wall patch, 0 otherwise.
    fn band(&self, k: PatchKey) -> u8 {
        let l = k.level as usize;
        let m = k.morton();
        if self.bands.wall(l).binary_search(&m).is_ok() {
            2
        } else if self.bands.band(l).binary_search(&m).is_ok() {
            1
        } else {
            0
        }
    }

    /// Every patch and absent position of one level with its role code.
    fn all(&self, level: u8) -> Vec<(PatchKey, u8)> {
        let mut out: Vec<(PatchKey, u8)> = self
            .topo
            .level_range(level as usize)
            .map(|p| {
                let role = match self.topo.role_of(p) {
                    Role::Real => 0,
                    Role::Ghost => 1,
                    Role::Covered => 2,
                };
                (self.topo.key(p), role)
            })
            .collect();
        out.extend(
            self.topo
                .holes()
                .into_iter()
                .filter(|k| k.level == level)
                .map(|k| (k, 3)),
        );
        out
    }

    fn patches(&self, level: u8, side: &dyn Fn(PatchKey) -> u8) -> Vtu {
        let mut v = Vtu::new(&["level", "role", "band", "side"]);
        for (k, role) in self.all(level) {
            let (a, b) = self.bounds(k);
            v.cell(
                VTK_HEXAHEDRON,
                &box_corners(a, b),
                &[k.level, role, self.band(k), side(k)],
            );
        }
        v
    }

    /// Every cell of the patches of one level that are in memory (real, ghost and covered) as
    /// hexahedra, of the patches that reach into `window` (x0, x1, y0, y1) when one is given.
    /// An absent position has no cells and is one box (`role` 3). `solid`: the centre of the
    /// cell lies in the body; taken from `side` for a whole patch, asked per cell on the wall.
    fn cells(
        &self,
        level: u8,
        window: Option<[f64; 4]>,
        side: &dyn Fn(PatchKey) -> u8,
        inside: &dyn Fn([f64; 3]) -> bool,
    ) -> Vtu {
        let mut v = Vtu::new(&["level", "role", "band", "solid"]);
        for (k, role) in self.all(level) {
            let (a, b) = self.bounds(k);
            if let Some(w) = window
                && (b[0] < w[0] || a[0] > w[1] || b[1] < w[2] || a[1] > w[3])
            {
                continue;
            }
            if role == 3 {
                v.cell(VTK_HEXAHEDRON, &box_corners(a, b), &[k.level, 3, 0, 1]);
                continue;
            }
            let band = self.band(k);
            let dx = (b[0] - a[0]) / 4.0;
            let s = side(k);
            v.patch_hexes(a, dx, |i, j, kk| {
                let solid = match s {
                    0 => 0,
                    2 => 1,
                    _ => inside([
                        a[0] + dx * (i as f64 + 0.5),
                        a[1] + dx * (j as f64 + 0.5),
                        a[2] + dx * (kk as f64 + 0.5),
                    ]) as u8,
                };
                [k.level, role, band, solid]
            });
        }
        v
    }

    /// Level 0, the uniform root grid, as one image (VTK ImageData) of cells, cut to the
    /// level-0 patches that reach into `window`. Cells of level-0 patches in memory (real and
    /// covered) and of absent level-0 positions (`role` 3) are shown; where a refined position
    /// is not kept the cells are hidden (`vtkGhostType` 32). Returns the number of cells.
    fn level0_image(
        &self,
        path: &Path,
        window: Option<[f64; 4]>,
        side: &dyn Fn(PatchKey) -> u8,
        inside: &dyn Fn([f64; 3]) -> bool,
    ) -> std::io::Result<usize> {
        let w0 = 4.0 * self.dx0;
        // Level-0 patch range per axis.
        let mut p0 = [0u32; 3];
        let mut p1 = self.n0;
        if let Some(w) = window {
            for (a, (lo, hi)) in [(w[0], w[1]), (w[2], w[3])].into_iter().enumerate() {
                p0[a] = ((lo - self.lo[a]) / w0)
                    .floor()
                    .clamp(0.0, self.n0[a] as f64) as u32;
                p1[a] = ((hi - self.lo[a]) / w0)
                    .ceil()
                    .clamp(0.0, self.n0[a] as f64) as u32;
                p1[a] = p1[a].max(p0[a] + 1).min(self.n0[a]);
            }
        }
        let n = [0, 1, 2].map(|a| 4 * (p1[a] - p0[a]) as usize);
        let nc = n[0] * n[1] * n[2];
        let names = ["level", "role", "band", "solid", "vtkGhostType"];
        let mut arr: Vec<Vec<u8>> = vec![vec![0u8; nc]; names.len()];
        arr[4].fill(32);
        for (k, role) in self.all(0) {
            let c = k.coords;
            if (0..3).any(|a| c[a] < p0[a] || c[a] >= p1[a]) {
                continue;
            }
            let (a, _) = self.bounds(k);
            let s = side(k);
            let band = self.band(k);
            for kk in 0..4 {
                for j in 0..4 {
                    for i in 0..4 {
                        let ci = 4 * (c[0] - p0[0]) as usize + i;
                        let cj = 4 * (c[1] - p0[1]) as usize + j;
                        let ck = 4 * (c[2] - p0[2]) as usize + kk;
                        let idx = ci + n[0] * (cj + n[1] * ck);
                        let solid = match (role, s) {
                            (3, _) | (_, 2) => 1,
                            (_, 0) => 0,
                            _ => inside([
                                a[0] + self.dx0 * (i as f64 + 0.5),
                                a[1] + self.dx0 * (j as f64 + 0.5),
                                a[2] + self.dx0 * (kk as f64 + 0.5),
                            ]) as u8,
                        };
                        arr[1][idx] = role;
                        arr[2][idx] = band;
                        arr[3][idx] = solid;
                        arr[4][idx] = 0;
                    }
                }
            }
        }
        let origin = [0, 1, 2].map(|a| self.lo[a] + w0 * p0[a] as f64);
        let mut w = BufWriter::with_capacity(1 << 22, File::create(path)?);
        writeln!(w, r#"<?xml version="1.0"?>"#)?;
        writeln!(
            w,
            r#"<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">"#
        )?;
        let extent = format!("0 {} 0 {} 0 {}", n[0], n[1], n[2]);
        writeln!(
            w,
            r#"<ImageData WholeExtent="{extent}" Origin="{} {} {}" Spacing="{} {} {}">"#,
            origin[0], origin[1], origin[2], self.dx0, self.dx0, self.dx0
        )?;
        writeln!(w, r#"<Piece Extent="{extent}">"#)?;
        writeln!(w, r#"<CellData Scalars="level">"#)?;
        for (i, name) in names.iter().enumerate() {
            writeln!(
                w,
                r#"<DataArray type="UInt8" Name="{name}" format="appended" offset="{}"/>"#,
                i * (8 + nc)
            )?;
        }
        writeln!(w, "</CellData>\n</Piece>\n</ImageData>")?;
        w.write_all(b"<AppendedData encoding=\"raw\">\n_")?;
        for a in &arr {
            w.write_all(&(nc as u64).to_le_bytes())?;
            w.write_all(a)?;
        }
        w.write_all(b"\n</AppendedData>\n</VTKFile>\n")?;
        w.flush()?;
        Ok(nc)
    }
}

/// The eight corners of a box in VTK hexahedron order.
fn box_corners(a: [f64; 3], b: [f64; 3]) -> [[f64; 3]; 8] {
    [
        [a[0], a[1], a[2]],
        [b[0], a[1], a[2]],
        [b[0], b[1], a[2]],
        [a[0], b[1], a[2]],
        [a[0], a[1], b[2]],
        [b[0], a[1], b[2]],
        [b[0], b[1], b[2]],
        [a[0], b[1], b[2]],
    ]
}

/// A multiblock file: one block per entry, each a list of (name, file) data sets. Paths are
/// relative to the .vtm.
fn write_vtm(path: &Path, entries: &[(&str, &Vec<(String, String)>)]) -> std::io::Result<()> {
    let mut x = String::from("<?xml version=\"1.0\"?>\n");
    x.push_str("<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\">\n<vtkMultiBlockDataSet>\n");
    for (i, (name, files)) in entries.iter().enumerate() {
        x.push_str(&format!("  <Block index=\"{i}\" name=\"{name}\">\n"));
        for (j, (n, f)) in files.iter().enumerate() {
            x.push_str(&format!(
                "    <DataSet index=\"{j}\" name=\"{n}\" file=\"{f}\"/>\n"
            ));
        }
        x.push_str("  </Block>\n");
    }
    x.push_str("</vtkMultiBlockDataSet>\n</VTKFile>\n");
    std::fs::write(path, x)
}
