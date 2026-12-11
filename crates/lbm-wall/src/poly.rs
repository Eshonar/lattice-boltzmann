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

/// A number that grows with the angle of `(x, y)` as `atan2(y, x)` does, from -2 just above
/// the angle -pi to 2 at pi, made with `+ - /` alone, so that it has the same bits on every
/// platform. `atan2` is a function of the C runtime and its last bit differs between Windows
/// and Linux; the order of two nearly equal cut points, and with it the last places of the
/// link volumes, followed that bit (docs/spec/wall.md 3).
fn pseudo_angle(y: f64, x: f64) -> f64 {
    let s = x.abs() + y.abs();
    if s == 0.0 {
        return 0.0;
    }
    let p = 1.0 - x / s; // 0 at the angle 0, 1 at +-pi/2, 2 at +-pi
    if y < 0.0 { -p } else { p }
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
        // cap polygon on the plane, ordered counter-clockwise about m (outward); the order is
        // made without the math functions of the C runtime (`pseudo_angle`)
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
                (pseudo_angle(dot(&r, &e2), dot(&r, &e1)), *p)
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

    #[test]
    fn pseudo_angle_orders_as_atan2() {
        // every direction with whole components up to 4 once: the angles of two of them are
        // far apart, so the last bit of `atan2` does not decide their order
        let gcd = |a: i32, b: i32| {
            let (mut a, mut b) = (a.abs(), b.abs());
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let mut dirs: Vec<(f64, f64)> = Vec::new();
        for x in -4..=4 {
            for y in -4..=4 {
                if gcd(x, y) == 1 {
                    dirs.push((f64::from(y), f64::from(x)));
                }
            }
        }
        assert_eq!(dirs.len(), 48);
        for a in &dirs {
            let pa = pseudo_angle(a.0, a.1);
            assert!((-2.0..=2.0).contains(&pa), "{a:?} {pa}");
            for b in &dirs {
                let by_angle = a.0.atan2(a.1).total_cmp(&b.0.atan2(b.1));
                let by_pseudo = pa.total_cmp(&pseudo_angle(b.0, b.1));
                assert_eq!(by_angle, by_pseudo, "{a:?} {b:?}");
            }
        }
        assert_eq!(pseudo_angle(0.0, 1.0), 0.0);
        assert_eq!(pseudo_angle(1.0, 0.0), 1.0);
        assert_eq!(pseudo_angle(0.0, -1.0), 2.0);
        assert_eq!(pseudo_angle(-1.0, 0.0), -1.0);
        assert_eq!(pseudo_angle(0.0, 0.0), 0.0);
    }

    /// Cuts whose volumes had different last places on Windows and on Linux while the cut
    /// points were ordered by `atan2`. The values are those of both systems now: when a
    /// change of the code moves them on purpose, run this on both and put the common values
    /// here.
    #[test]
    fn cut_volumes_have_the_same_bits_on_every_platform() {
        // m, d of the cell's own plane, then m, d of the neighbour's plane; volume and
        // centroid behind the first plane, then behind both
        let cases: [([u64; 8], [u64; 8]); 3] = [
            (
                [
                    0x3fdfb794a6d1e98b,
                    0x3fe45be39d216784,
                    0xbfe2ebe168462fd4,
                    0x3feb6ec31bd56dec,
                    0x3fdefc291d0b353e,
                    0x3fdf8ccd5dd135e7,
                    0xbfe722068facd914,
                    0x3fe6b848d19fed65,
                ],
                [
                    0x3fef687b25e43580,
                    0x3fdf90622c3d21e8,
                    0x3fdf86ee8a836893,
                    0x3fe03b44d6ddadc1,
                    0x3fef57aa07484be1,
                    0x3fdf83a4ab2cc556,
                    0x3fdf800046da9e9d,
                    0x3fe043189173729c,
                ],
            ),
            (
                [
                    0xbfeecb5a7f2224e6,
                    0xbfc445688e26e495,
                    0x3fcc4aa0da61af66,
                    0xbfef9330bad87d37,
                    0xbfec0e50b9d80776,
                    0xbfd5bbf40f307412,
                    0x3fd5cbe5f516f7a8,
                    0xbff1fd19248db2b6,
                ],
                [
                    0x3f885dffb8e1eb1b,
                    0x3feee2e0f8c1395b,
                    0x3fe93b7662bee4d8,
                    0x3fc36583d9a94cd4,
                    0x3f55016a6bc0894b,
                    0x3fef28f93aa7d1ea,
                    0x3fedd4dc0c0d6366,
                    0x3fb14c6ec7c5b9c8,
                ],
            ),
            (
                [
                    0x3fe86b153a58e73e,
                    0x3fe2b475cf8c9e32,
                    0xbfd1a62cad0b9965,
                    0x3ff030464dbc71fd,
                    0x3fe86bc864dc90b0,
                    0x3fe19af83107cb01,
                    0xbfd5b1d8a086055c,
                    0x3ff339a5b58d2f59,
                ],
                [
                    0x3fee5e0a92e23259,
                    0x3fdea8f0d67b1b05,
                    0x3fdec6aeaa89f3bd,
                    0x3fe058080591c443,
                    0x3fee5e0a92e23259,
                    0x3fdea8f0d67b1b05,
                    0x3fdec6aeaa89f3bd,
                    0x3fe058080591c443,
                ],
            ),
        ];
        for (planes, expected) in cases {
            let p = planes.map(f64::from_bits);
            let own = HalfSpace {
                m: [p[0], p[1], p[2]],
                d: p[3],
            };
            let neighbour = HalfSpace {
                m: [p[4], p[5], p[6]],
                d: p[7],
            };
            let one = cube_cut(&[own]);
            let two = cube_cut(&[own, neighbour]);
            let got = [
                one.0, one.1[0], one.1[1], one.1[2], two.0, two.1[0], two.1[1], two.1[2],
            ]
            .map(f64::to_bits);
            assert_eq!(got, expected, "planes {planes:x?}");
        }
    }
}
