//! Volumes of a unit cube cut by half-spaces. The link volumes of the wall treatment are
//! intersections of a cell with at most two half-spaces (its own wall plane and the plane of
//! the neighbour, moved back by one lattice vector), so a small convex clipper is enough.

/// Half-space `m . x <= d` in the local coordinates of a unit cube `[0, 1]^3`. `m` is a unit
/// vector pointing into the solid; the fluid is where `m . x <= d`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HalfSpace {
    /// Unit normal pointing into the solid.
    pub m: [f64; 3],
    /// Offset.
    pub d: f64,
}

impl HalfSpace {
    fn eval(&self, p: &[f64; 3]) -> f64 {
        self.m[0] * p[0] + self.m[1] * p[1] + self.m[2] * p[2] - self.d
    }
}

type Poly = Vec<[f64; 3]>;

/// The unit cube as six outward-oriented faces.
fn unit_cube() -> Vec<Poly> {
    let c =
        |i: usize| -> [f64; 3] { [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64] };
    // counter-clockwise seen from outside
    let faces: [[usize; 4]; 6] = [
        [0, 4, 6, 2], // -x
        [1, 3, 7, 5], // +x
        [0, 1, 5, 4], // -y
        [2, 6, 7, 3], // +y
        [0, 2, 3, 1], // -z
        [4, 5, 7, 6], // +z
    ];
    faces
        .iter()
        .map(|f| f.iter().map(|&i| c(i)).collect())
        .collect()
}

fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Clips a closed convex polyhedron (outward-oriented faces) by `h`, keeping `h <= 0`.
fn clip(faces: Vec<Poly>, h: &HalfSpace) -> Vec<Poly> {
    let mut out = Vec::with_capacity(faces.len() + 1);
    let mut cut_points: Vec<[f64; 3]> = Vec::new();
    for face in faces {
        let n = face.len();
        let s: Vec<f64> = face.iter().map(|p| h.eval(p)).collect();
        if s.iter().all(|&v| v <= 0.0) {
            out.push(face);
            continue;
        }
        if s.iter().all(|&v| v >= 0.0) {
            // entirely outside (or on the plane, where the cap replaces it)
            for (p, v) in face.iter().zip(&s) {
                if *v == 0.0 {
                    cut_points.push(*p);
                }
            }
            continue;
        }
        let mut poly = Vec::with_capacity(n + 1);
        for i in 0..n {
            let (a, b) = (&face[i], &face[(i + 1) % n]);
            let (sa, sb) = (s[i], s[(i + 1) % n]);
            if sa <= 0.0 {
                poly.push(*a);
                if sa == 0.0 {
                    cut_points.push(*a);
                }
            }
            if (sa < 0.0 && sb > 0.0) || (sa > 0.0 && sb < 0.0) {
                let t = sa / (sa - sb);
                let p = [
                    a[0] + t * (b[0] - a[0]),
                    a[1] + t * (b[1] - a[1]),
                    a[2] + t * (b[2] - a[2]),
                ];
                poly.push(p);
                cut_points.push(p);
            }
        }
        if poly.len() >= 3 {
            out.push(poly);
        }
    }
    if cut_points.len() >= 3 {
        // cap polygon on the plane, ordered counter-clockwise about m (outward)
        let k = cut_points.len() as f64;
        let mut c = [0.0; 3];
        for p in &cut_points {
            for a in 0..3 {
                c[a] += p[a] / k;
            }
        }
        let m = h.m;
        let helper = if m[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let e1 = {
            let v = cross(&m, &helper);
            let l = dot(&v, &v).sqrt();
            [v[0] / l, v[1] / l, v[2] / l]
        };
        let e2 = cross(&m, &e1);
        let mut pts: Vec<(f64, [f64; 3])> = cut_points
            .iter()
            .map(|p| {
                let r = sub(p, &c);
                (dot(&r, &e2).atan2(dot(&r, &e1)), *p)
            })
            .collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut cap: Poly = Vec::with_capacity(pts.len());
        for (_, p) in pts {
            let dup = cap
                .last()
                .is_some_and(|q| dot(&sub(&p, q), &sub(&p, q)) < 1e-26);
            if !dup {
                cap.push(p);
            }
        }
        if cap.len() >= 3 {
            out.push(cap);
        }
    }
    out
}

/// Volume and centroid of a closed polyhedron with outward-oriented faces.
fn volume_centroid(faces: &[Poly]) -> (f64, [f64; 3]) {
    let o = [0.5, 0.5, 0.5];
    let mut v6 = 0.0;
    let mut c = [0.0; 3];
    for f in faces {
        if f.len() < 3 {
            continue;
        }
        let a = sub(&f[0], &o);
        for i in 1..f.len() - 1 {
            let b = sub(&f[i], &o);
            let d = sub(&f[i + 1], &o);
            let t = dot(&a, &cross(&b, &d));
            v6 += t;
            for k in 0..3 {
                c[k] += t * (a[k] + b[k] + d[k]);
            }
        }
    }
    let v = v6 / 6.0;
    if v6.abs() < 1e-300 {
        return (0.0, o);
    }
    let cen = [0, 1, 2].map(|k| o[k] + c[k] / (4.0 * v6));
    (v, cen)
}

/// Volume and centroid of the unit cube intersected with the given half-spaces.
pub fn cube_cut(halves: &[HalfSpace]) -> (f64, [f64; 3]) {
    let mut faces = unit_cube();
    for h in halves {
        faces = clip(faces, h);
        if faces.len() < 4 {
            return (0.0, [0.5; 3]);
        }
    }
    let (v, c) = volume_centroid(&faces);
    (v.clamp(0.0, 1.0), c)
}

/// The offset `d` for which `{m . x <= d}` holds the fraction `phi` of the unit cube
/// (piecewise-linear interface reconstruction).
pub fn plic_offset(m: [f64; 3], phi: f64) -> f64 {
    let lo0: f64 = m.iter().map(|v| v.min(0.0)).sum();
    let hi0: f64 = m.iter().map(|v| v.max(0.0)).sum();
    let (mut lo, mut hi) = (lo0, hi0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let (v, _) = cube_cut(&[HalfSpace { m, d: mid }]);
        if v < phi {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-15 {
            break;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_cube_and_half_cube() {
        let (v, c) = cube_cut(&[]);
        assert!((v - 1.0).abs() < 1e-15);
        assert!(c.iter().all(|x| (x - 0.5).abs() < 1e-15));
        let h = HalfSpace {
            m: [0.0, 1.0, 0.0],
            d: 0.25,
        };
        let (v, c) = cube_cut(&[h]);
        assert!((v - 0.25).abs() < 1e-14, "{v}");
        assert!((c[1] - 0.125).abs() < 1e-14);
    }

    #[test]
    fn diagonal_cut_and_two_planes() {
        let s = 1.0 / 2f64.sqrt();
        // x + y <= 1: half the cube
        let h = HalfSpace {
            m: [s, s, 0.0],
            d: s,
        };
        let (v, _) = cube_cut(&[h]);
        assert!((v - 0.5).abs() < 1e-14, "{v}");
        // corner tetrahedron x + y + z <= 1/2 has volume 1/48
        let t = 1.0 / 3f64.sqrt();
        let h = HalfSpace {
            m: [t, t, t],
            d: 0.5 * t,
        };
        let (v, _) = cube_cut(&[h]);
        assert!((v - 1.0 / 48.0).abs() < 1e-14, "{v}");
        // two planes: x <= 0.5 and y <= 0.5 give a quarter
        let a = HalfSpace {
            m: [1.0, 0.0, 0.0],
            d: 0.5,
        };
        let b = HalfSpace {
            m: [0.0, 1.0, 0.0],
            d: 0.5,
        };
        let (v, _) = cube_cut(&[a, b]);
        assert!((v - 0.25).abs() < 1e-14, "{v}");
    }

    #[test]
    fn plic_matches_fraction() {
        let m = {
            let v: [f64; 3] = [0.3, -0.8, 0.2];
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            v.map(|x| x / l)
        };
        for phi in [0.01, 0.2, 0.5, 0.77, 0.999] {
            let d = plic_offset(m, phi);
            let (v, _) = cube_cut(&[HalfSpace { m, d }]);
            assert!((v - phi).abs() < 1e-12, "phi {phi} got {v}");
        }
    }
}
