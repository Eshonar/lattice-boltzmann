//! Shared helpers: slab meshes, channel geometry, output files.
#![allow(dead_code)]

use lbm_geom::airfoil::extrude;
use lbm_geom::{GridFrame, Surface, SurfaceOptions, TriMesh, vec3};
use lbm_wall::{AxisKind, WallGeometry};
use std::io::Write;

/// A prism over the counter-clockwise polygon `poly` (x, y), from `z0` to `z1`.
pub fn prism(poly: &[(f64, f64)], z0: f64, z1: f64) -> TriMesh {
    let mut p = poly.to_vec();
    if lbm_geom::airfoil::signed_area(&p) < 0.0 {
        p.reverse();
    }
    extrude(&p, 1.0, z0, z1).expect("valid prism")
}

/// Periodic stack of plane channels in the x-y plane. The fluid is where
/// `s = (n . x - a) mod period` lies in `[0, h]`, with `n = (-sin alpha, cos alpha, 0)`.
#[derive(Clone, Copy, Debug)]
pub struct Channel {
    pub alpha: f64,
    pub a: f64,
    pub h: f64,
    pub period: f64,
}

impl Channel {
    pub fn normal(&self) -> [f64; 3] {
        [-self.alpha.sin(), self.alpha.cos(), 0.0]
    }
    pub fn tangent(&self) -> [f64; 3] {
        [self.alpha.cos(), self.alpha.sin(), 0.0]
    }
    /// Coordinate across the channel, in `[0, period)`.
    pub fn s(&self, x: [f64; 3]) -> f64 {
        let n = self.normal();
        (n[0] * x[0] + n[1] * x[1] - self.a).rem_euclid(self.period)
    }
    /// True near the upper wall (`s = h`), false near the lower wall.
    pub fn upper(&self, x: [f64; 3]) -> bool {
        let s = self.s(x);
        s >= 0.5 * self.h && s < 0.5 * (self.h + self.period)
    }
    /// Solid slabs covering the box `[0, lx] x [0, ly]` with margin, extruded in z.
    pub fn mesh(&self, lx: f64, ly: f64, z0: f64, z1: f64) -> TriMesh {
        let n = self.normal();
        let t = self.tangent();
        let big = 3.0 * (lx + ly) + 20.0;
        let c = [0.5 * lx, 0.5 * ly];
        let nc = n[0] * c[0] + n[1] * c[1];
        let reach = 0.5 * (lx + ly) + 2.0 * self.period + 4.0;
        let m0 = ((nc - reach - self.a) / self.period).floor() as i64;
        let m1 = ((nc + reach - self.a) / self.period).ceil() as i64;
        let mut mesh = TriMesh::new(Vec::new(), Vec::new());
        for m in m0..=m1 {
            let lo = self.a + self.h + m as f64 * self.period;
            let hi = self.a + (m + 1) as f64 * self.period;
            // the point of the line n.x = v closest to the box centre
            let p = |v: f64, sgn: f64| {
                let base = [c[0] + (v - nc) * n[0], c[1] + (v - nc) * n[1]];
                (base[0] + sgn * big * t[0], base[1] + sgn * big * t[1])
            };
            let poly = [p(lo, -1.0), p(lo, 1.0), p(hi, 1.0), p(hi, -1.0)];
            mesh.append(&prism(&poly, z0, z1));
        }
        mesh
    }
}

/// Geometry of a periodic box `n` with the given mesh (fluid outside), `s` fine cells per
/// cell edge, lattice frame with origin 0 and spacing 1.
pub fn geometry(
    mesh: &TriMesh,
    n: [usize; 3],
    axes: [AxisKind; 3],
    s: u32,
    u_wall: impl Fn([f64; 3]) -> [f64; 3],
) -> WallGeometry {
    let surface = Surface::new(mesh, SurfaceOptions::default());
    let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
    WallGeometry::from_surface(&surface, &frame, s, n, axes, u_wall)
}

/// Opens `runs/wall/<name>` for writing (creating the directory).
pub fn out_file(name: &str) -> std::fs::File {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/wall");
    std::fs::create_dir_all(dir).expect("create runs/wall");
    std::fs::File::create(format!("{dir}/{name}")).expect("create output file")
}

/// Writes a line to both stdout and the file.
pub fn tee(f: &mut std::fs::File, line: &str) {
    println!("{line}");
    let _ = writeln!(f, "{line}");
}

/// Flat plate along x with its surface at `y = y_wall`, from `x_le` to past the outlet, in
/// a box `nx x ny x 1` open in x and y and periodic in z. Upstream of the plate the bottom
/// is a symmetry plane; inflow is a far field with speed `u`, the outlet and the top are
/// pressure faces.
pub fn plate_sim(
    nx: usize,
    ny: usize,
    x_le: f64,
    y_wall: f64,
    u: f64,
    params: lbm_ref::Params<f64>,
    rule: lbm_wall::WallRule,
) -> lbm_wall::WallSim {
    use lbm_wall::Face;
    let mesh =
        lbm_geom::shapes::cuboid(vec3(x_le, -20.0, -2.0), vec3(nx as f64 + 20.0, y_wall, 3.0));
    let n = [nx, ny, 1];
    let axes = [AxisKind::Open, AxisKind::Open, AxisKind::Periodic];
    let geo = geometry(&mesh, n, axes, 1, |_| [0.0; 3]);
    let faces = [
        [
            Face::FarField {
                drho: 0.0,
                u: [u, 0.0, 0.0],
            },
            Face::Pressure { drho: 0.0 },
        ],
        [Face::Symmetry, Face::Pressure { drho: 0.0 }],
        [Face::Periodic, Face::Periodic],
    ];
    let mut sim = lbm_wall::WallSim::new(geo, params, faces, rule);
    sim.set_equilibrium(|_| (0.0, [u, 0.0, 0.0]));
    sim
}

/// Wall shear stress per x column of the plate (x component of the momentum given to the
/// wall per step, per unit plate length), averaged over the calls.
pub struct ColumnStress {
    pub sum: Vec<f64>,
    pub count: usize,
}

impl ColumnStress {
    pub fn new(nx: usize) -> Self {
        ColumnStress {
            sum: vec![0.0; nx],
            count: 0,
        }
    }
    pub fn add(&mut self, sim: &lbm_wall::WallSim) {
        let geo = sim.geometry();
        for (b, w) in sim.node_walls().iter().enumerate() {
            let node = &geo.nodes[b];
            if node.ghost {
                continue;
            }
            self.sum[node.cell[0] as usize] += w.exchange[0];
        }
        self.count += 1;
    }
    pub fn tau(&self, x: usize) -> f64 {
        self.sum[x] / self.count as f64
    }
}
