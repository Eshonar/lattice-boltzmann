//! Airfoil sections and straight extruded wings as closed triangle meshes.
//!
//! A section is a closed polygon in the (x, y) plane, chord along +x from the leading edge
//! at the origin, counter-clockwise seen from +z: trailing edge, upper surface to the
//! leading edge, lower surface back. It comes either from a NACA 4-digit formula, evaluated
//! exactly, or from a table of ordinates, through which a parametric cubic spline is laid.
//! In both cases points are added where the curve bends until no chord of the polygon is
//! farther than a tolerance from the curve; the table points themselves stay vertices.
//!
//! The wing is the section extruded along z, with both ends closed by flat caps, so that the
//! mesh is watertight and oriented outwards.

use crate::shapes::Naca4;
use crate::vec3::vec3;
use crate::{GeomError, Result, TriMesh};
use std::f64::consts::PI;

/// Points closer than this (in chord units) are taken as one point.
const SAME_POINT: f64 = 1e-12;

/// Deepest bisection of one interval when refining.
const MAX_DEPTH: u32 = 20;

/// Ordinates of an airfoil: both surfaces from the leading to the trailing edge, as
/// (x, y) in chord units.
#[derive(Clone, Debug, PartialEq)]
pub struct Ordinates {
    pub upper: Vec<(f64, f64)>,
    pub lower: Vec<(f64, f64)>,
}

impl Ordinates {
    /// Reads a table with three columns per line, `x  y_upper  y_lower`, all in chord units,
    /// the lower ordinate signed (negative below the chord). Lines starting with `#` and
    /// empty lines are skipped. Rows must run from the leading to the trailing edge.
    pub fn parse_columns(text: &str) -> Result<Ordinates> {
        let mut upper = Vec::new();
        let mut lower = Vec::new();
        for (no, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let v: Vec<f64> = line
                .split_whitespace()
                .map(str::parse)
                .collect::<std::result::Result<_, _>>()
                .map_err(|e| GeomError::Parse(format!("line {}: {e}", no + 1)))?;
            if v.len() != 3 {
                return Err(GeomError::Parse(format!(
                    "line {}: expected `x y_upper y_lower`, found {} numbers",
                    no + 1,
                    v.len()
                )));
            }
            upper.push((v[0], v[1]));
            lower.push((v[0], v[2]));
        }
        let o = Ordinates { upper, lower };
        o.check()?;
        Ok(o)
    }

    fn check(&self) -> Result<()> {
        for (name, s) in [("upper", &self.upper), ("lower", &self.lower)] {
            if s.len() < 4 {
                return Err(GeomError::Parse(format!(
                    "{name} surface: fewer than 4 points"
                )));
            }
            if s.windows(2).any(|w| w[1].0 <= w[0].0) {
                return Err(GeomError::Parse(format!(
                    "{name} surface: x must increase from the leading to the trailing edge"
                )));
            }
        }
        if dist(self.upper[0], self.lower[0]) > SAME_POINT {
            return Err(GeomError::Parse(
                "the two surfaces must start at the same leading-edge point".into(),
            ));
        }
        Ok(())
    }

    /// Whether both surfaces end in the same point.
    pub fn sharp_trailing_edge(&self) -> bool {
        dist(*self.upper.last().unwrap(), *self.lower.last().unwrap()) <= SAME_POINT
    }

    /// Closed section polygon (see the module comment) through every table point, refined
    /// along a cubic spline until each edge is within `tol` of the spline. The spline runs
    /// from the upper trailing edge round the leading edge to the lower trailing edge, so
    /// the leading edge is smooth and a sharp trailing edge stays a corner.
    pub fn section(&self, tol: f64) -> Vec<(f64, f64)> {
        let mut chain: Vec<(f64, f64)> = self.upper.iter().rev().copied().collect();
        chain.extend(self.lower.iter().skip(1).copied());
        let spline = Spline2::through(&chain);
        let mut pts = Vec::with_capacity(4 * chain.len());
        for i in 0..chain.len() - 1 {
            pts.push(chain[i]);
            let (ta, tb) = (spline.t[i], spline.t[i + 1]);
            refine(
                &|t| spline.at(t),
                ta,
                tb,
                chain[i],
                chain[i + 1],
                tol,
                0,
                &mut pts,
            );
        }
        pts.push(*chain.last().unwrap());
        close_loop(pts)
    }
}

/// Closed polygon of a NACA 4-digit section with a sharp trailing edge (the closed-edge
/// thickness of [`Naca4`]), evaluated on the formula and refined until each edge is within
/// `tol` of the surface. `n` cosine-spaced stations per surface are the starting points.
pub fn naca4_section(section: Naca4, n: usize, tol: f64) -> Vec<(f64, f64)> {
    let n = n.max(4);
    // theta = 0 at the leading edge, pi at the trailing edge; x = (1 - cos theta) / 2.
    let upper = |th: f64| section.surface_point(0.5 * (1.0 - th.cos()), true);
    let lower = |th: f64| section.surface_point(0.5 * (1.0 - th.cos()), false);
    let knots: Vec<f64> = (0..=n).map(|i| PI * i as f64 / n as f64).collect();
    let mut pts = Vec::with_capacity(8 * n);
    // upper surface from the trailing edge to the leading edge
    for i in (1..=n).rev() {
        let (ta, tb) = (knots[i], knots[i - 1]);
        let (pa, pb) = (upper(ta), upper(tb));
        pts.push(pa);
        refine(&upper, ta, tb, pa, pb, tol, 0, &mut pts);
    }
    // lower surface from the leading edge to the trailing edge
    for i in 0..n {
        let (ta, tb) = (knots[i], knots[i + 1]);
        let (pa, pb) = (lower(ta), lower(tb));
        pts.push(pa);
        refine(&lower, ta, tb, pa, pb, tol, 0, &mut pts);
    }
    pts.push(lower(PI));
    close_loop(pts)
}

/// Thickness of the section at chord station `x`, measured along y (perpendicular to the
/// chord), or `None` where the line `x = const` does not cross the polygon exactly twice.
pub fn thickness_at(section: &[(f64, f64)], x: f64) -> Option<f64> {
    let n = section.len();
    let mut ys = Vec::with_capacity(2);
    for i in 0..n {
        let (a, b) = (section[i], section[(i + 1) % n]);
        // half-open test, so that a vertex on the line is counted once
        if (a.0 <= x) != (b.0 <= x) {
            let s = (x - a.0) / (b.0 - a.0);
            ys.push(a.1 + s * (b.1 - a.1));
        }
    }
    (ys.len() == 2).then(|| (ys[0] - ys[1]).abs())
}

/// Cuts the trailing edge off a closed section (see the module comment) perpendicular to
/// the chord, where the thickness equals `thickness` (chord units), as wind-tunnel models
/// are made: the result ends in a flat base of that height at `x = x_cut`. The chord
/// coordinates are not rescaled, so stations keep their meaning; the model is `x_cut` long.
/// Returns the new polygon, starting at the upper end of the base, and `x_cut`.
pub fn cut_trailing_edge(section: &[(f64, f64)], thickness: f64) -> Result<(Vec<(f64, f64)>, f64)> {
    let bad = |why: &str| GeomError::InvalidMesh(format!("cut_trailing_edge: {why}"));
    // written so that NaN is refused too
    if thickness.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(bad("the base thickness must be positive"));
    }
    let x_max = section
        .iter()
        .map(|p| p.0)
        .fold(f64::NEG_INFINITY, f64::max);
    // Bracket: from the thickest station of the rear half to the trailing edge, where the
    // thickness falls monotonically on every airfoil this is meant for.
    let (mut lo, t_lo) = section
        .iter()
        .filter(|p| p.0 > 0.5 * x_max && p.0 < x_max)
        .filter_map(|p| thickness_at(section, p.0).map(|t| (p.0, t)))
        .fold(
            (f64::NAN, f64::NEG_INFINITY),
            |a, b| if b.1 > a.1 { b } else { a },
        );
    if t_lo <= thickness {
        return Err(bad("the rear half of the section is nowhere that thick"));
    }
    let mut hi = x_max;
    let t_te = thickness_at(section, x_max - 1e-12 * x_max.abs().max(1.0)).unwrap_or(0.0);
    if t_te >= thickness {
        return Err(bad("the trailing edge is already at least that thick"));
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        match thickness_at(section, mid) {
            Some(t) if t > thickness => lo = mid,
            Some(_) => hi = mid,
            None => return Err(bad("the section crosses the cut line more than twice")),
        }
    }
    let x_cut = hi;
    // clip against the half-plane x <= x_cut (Sutherland-Hodgman)
    let n = section.len();
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(n);
    for i in 0..n {
        let (a, b) = (section[i], section[(i + 1) % n]);
        let (a_in, b_in) = (a.0 < x_cut, b.0 < x_cut);
        if a_in {
            out.push(a);
        }
        if a_in != b_in {
            let s = (x_cut - a.0) / (b.0 - a.0);
            out.push((x_cut, a.1 + s * (b.1 - a.1)));
        }
    }
    // drop vertices that would make slivers next to the base, then start at its upper end
    out.retain(|p| p.0 == x_cut || x_cut - p.0 > 1e-9);
    let out = close_loop(out);
    let on_base: Vec<usize> = (0..out.len()).filter(|&i| out[i].0 == x_cut).collect();
    if on_base.len() != 2 {
        return Err(bad("the cut did not leave exactly one base edge"));
    }
    let top = if out[on_base[0]].1 > out[on_base[1]].1 {
        on_base[0]
    } else {
        on_base[1]
    };
    let mut poly = out[top..].to_vec();
    poly.extend_from_slice(&out[..top]);
    Ok((poly, x_cut))
}

/// Straight wing: the closed section polygon `section` (chord units, see the module
/// comment) scaled by `chord` and extruded from `z = z0` to `z = z1`, both ends capped.
/// The mesh is closed and its normals point outwards.
pub fn extrude(section: &[(f64, f64)], chord: f64, z0: f64, z1: f64) -> Result<TriMesh> {
    let m = section.len();
    // written so that NaN inputs are refused too
    let valid = m >= 3 && z1 > z0 && chord > 0.0;
    if !valid {
        return Err(GeomError::InvalidMesh(
            "extrude: need 3 points, z1 > z0 and chord > 0".into(),
        ));
    }
    if signed_area(section) <= 0.0 {
        return Err(GeomError::InvalidMesh(
            "extrude: the section is not counter-clockwise".into(),
        ));
    }
    let cap = triangulate(section)?;
    let mut verts = Vec::with_capacity(2 * m);
    for z in [z0, z1] {
        for &(x, y) in section {
            verts.push(vec3(x * chord, y * chord, z));
        }
    }
    let at = |j: usize, k: usize| (k * m + j % m) as u32;
    let mut tris = Vec::with_capacity(2 * m + 2 * cap.len());
    for j in 0..m {
        tris.push([at(j, 0), at(j + 1, 0), at(j + 1, 1)]);
        tris.push([at(j, 0), at(j + 1, 1), at(j, 1)]);
    }
    for [a, b, c] in cap {
        tris.push([at(a, 1), at(b, 1), at(c, 1)]); // z1 cap faces +z
        tris.push([at(a, 0), at(c, 0), at(b, 0)]); // z0 cap faces -z
    }
    Ok(TriMesh::new(verts, tris))
}

/// Area of a closed polygon, positive when counter-clockwise.
pub fn signed_area(p: &[(f64, f64)]) -> f64 {
    let n = p.len();
    0.5 * (0..n)
        .map(|i| {
            let (a, b) = (p[i], p[(i + 1) % n]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum::<f64>()
}

/// Distance of two points.
fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// Distance of `p` from the segment `a`-`b`.
fn dist_to_segment(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    if len2 == 0.0 {
        return dist(p, a);
    }
    let s = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0);
    dist(p, (a.0 + s * dx, a.1 + s * dy))
}

/// Pushes the points strictly between parameters `ta` and `tb` of `curve` (whose ends `pa`
/// and `pb` are known) needed for every chord to be within `tol` of the curve at its middle.
#[allow(clippy::too_many_arguments)]
fn refine(
    curve: &dyn Fn(f64) -> (f64, f64),
    ta: f64,
    tb: f64,
    pa: (f64, f64),
    pb: (f64, f64),
    tol: f64,
    depth: u32,
    out: &mut Vec<(f64, f64)>,
) {
    let tm = 0.5 * (ta + tb);
    let pm = curve(tm);
    // Also look at the quarter points, so that an S-shaped piece is not taken as straight.
    let q1 = curve(0.5 * (ta + tm));
    let q3 = curve(0.5 * (tm + tb));
    let dev = dist_to_segment(pm, pa, pb)
        .max(dist_to_segment(q1, pa, pb))
        .max(dist_to_segment(q3, pa, pb));
    if dev <= tol || depth >= MAX_DEPTH {
        return;
    }
    refine(curve, ta, tm, pa, pm, tol, depth + 1, out);
    out.push(pm);
    refine(curve, tm, tb, pm, pb, tol, depth + 1, out);
}

/// Drops the last point when it repeats the first (a sharp trailing edge reached from both
/// surfaces) and any point that repeats its predecessor.
fn close_loop(pts: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for p in pts {
        if out.last().is_none_or(|&q| dist(p, q) > SAME_POINT) {
            out.push(p);
        }
    }
    while out.len() > 1 && dist(out[0], *out.last().unwrap()) <= SAME_POINT {
        out.pop();
    }
    out
}

/// Parametric cubic spline through points, parameter = cumulative chord length, clamped
/// ends with the slopes of the parabola through the first and the last three points.
struct Spline2 {
    t: Vec<f64>,
    x: Cubic,
    y: Cubic,
}

impl Spline2 {
    fn through(p: &[(f64, f64)]) -> Spline2 {
        let mut t = Vec::with_capacity(p.len());
        t.push(0.0);
        for w in p.windows(2) {
            t.push(t.last().unwrap() + dist(w[0], w[1]));
        }
        let xs: Vec<f64> = p.iter().map(|q| q.0).collect();
        let ys: Vec<f64> = p.iter().map(|q| q.1).collect();
        Spline2 {
            x: Cubic::clamped(&t, &xs),
            y: Cubic::clamped(&t, &ys),
            t,
        }
    }

    fn at(&self, s: f64) -> (f64, f64) {
        let i = match self.t.partition_point(|&v| v <= s) {
            0 => 0,
            k => (k - 1).min(self.t.len() - 2),
        };
        (self.x.at(&self.t, i, s), self.y.at(&self.t, i, s))
    }
}

/// Values and second derivatives of a cubic spline at its knots.
struct Cubic {
    v: Vec<f64>,
    m: Vec<f64>,
}

impl Cubic {
    fn clamped(t: &[f64], v: &[f64]) -> Cubic {
        let n = t.len();
        let h: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
        let d0 = parabola_slope([t[0], t[1], t[2]], [v[0], v[1], v[2]]);
        let dn = parabola_slope(
            [t[n - 1], t[n - 2], t[n - 3]],
            [v[n - 1], v[n - 2], v[n - 3]],
        );
        // tridiagonal system for the second derivatives
        let mut a = vec![0.0; n];
        let mut b = vec![0.0; n];
        let mut c = vec![0.0; n];
        let mut r = vec![0.0; n];
        b[0] = 2.0 * h[0];
        c[0] = h[0];
        r[0] = 6.0 * ((v[1] - v[0]) / h[0] - d0);
        for i in 1..n - 1 {
            a[i] = h[i - 1];
            b[i] = 2.0 * (h[i - 1] + h[i]);
            c[i] = h[i];
            r[i] = 6.0 * ((v[i + 1] - v[i]) / h[i] - (v[i] - v[i - 1]) / h[i - 1]);
        }
        a[n - 1] = h[n - 2];
        b[n - 1] = 2.0 * h[n - 2];
        r[n - 1] = 6.0 * (dn - (v[n - 1] - v[n - 2]) / h[n - 2]);
        for i in 1..n {
            let f = a[i] / b[i - 1];
            b[i] -= f * c[i - 1];
            r[i] -= f * r[i - 1];
        }
        let mut m = vec![0.0; n];
        m[n - 1] = r[n - 1] / b[n - 1];
        for i in (0..n - 1).rev() {
            m[i] = (r[i] - c[i] * m[i + 1]) / b[i];
        }
        Cubic { v: v.to_vec(), m }
    }

    fn at(&self, t: &[f64], i: usize, s: f64) -> f64 {
        let h = t[i + 1] - t[i];
        let a = (t[i + 1] - s) / h;
        let b = (s - t[i]) / h;
        a * self.v[i]
            + b * self.v[i + 1]
            + ((a * a * a - a) * self.m[i] + (b * b * b - b) * self.m[i + 1]) * h * h / 6.0
    }
}

/// Slope at `t[0]` of the parabola through three points.
fn parabola_slope(t: [f64; 3], v: [f64; 3]) -> f64 {
    let (t0, t1, t2) = (t[0], t[1], t[2]);
    v[0] * (2.0 * t0 - t1 - t2) / ((t0 - t1) * (t0 - t2))
        + v[1] * (t0 - t2) / ((t1 - t0) * (t1 - t2))
        + v[2] * (t0 - t1) / ((t2 - t0) * (t2 - t1))
}

/// Triangles of a simple counter-clockwise polygon, by ear clipping. Each triangle is
/// counter-clockwise and uses the polygon's own vertex indices.
pub fn triangulate(p: &[(f64, f64)]) -> Result<Vec<[usize; 3]>> {
    let cross = |a: usize, b: usize, c: usize| {
        let (pa, pb, pc) = (p[a], p[b], p[c]);
        (pb.0 - pa.0) * (pc.1 - pa.1) - (pb.1 - pa.1) * (pc.0 - pa.0)
    };
    let mut idx: Vec<usize> = (0..p.len()).collect();
    let mut out = Vec::with_capacity(p.len().saturating_sub(2));
    while idx.len() > 3 {
        let n = idx.len();
        let mut clipped = false;
        for k in 0..n {
            let (a, b, c) = (idx[(k + n - 1) % n], idx[k], idx[(k + 1) % n]);
            if cross(a, b, c) <= 0.0 {
                continue; // reflex or straight
            }
            // no other remaining vertex inside or on the candidate triangle
            let blocked = idx.iter().any(|&q| {
                q != a
                    && q != b
                    && q != c
                    && cross(a, b, q) >= 0.0
                    && cross(b, c, q) >= 0.0
                    && cross(c, a, q) >= 0.0
            });
            if blocked {
                continue;
            }
            out.push([a, b, c]);
            idx.remove(k);
            clipped = true;
            break;
        }
        if !clipped {
            return Err(GeomError::InvalidMesh(format!(
                "triangulate: no ear among {n} remaining vertices (polygon not simple?)"
            )));
        }
    }
    if idx.len() == 3 && cross(idx[0], idx[1], idx[2]) > 0.0 {
        out.push([idx[0], idx[1], idx[2]]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn closed_and_outward(m: &TriMesh, what: &str) -> f64 {
        let d = m.diagnostics();
        assert!(d.is_closed_oriented(), "{what}: {d}");
        assert!(d.signed_volume > 0.0, "{what}: normals point inwards");
        d.signed_volume
    }

    #[test]
    fn naca0012_area_matches_the_formula_and_the_wing_is_closed() {
        let s = naca4_section(Naca4::parse("0012").unwrap(), 64, 1e-7);
        // integral of 2 y_t over the chord with the closed-edge coefficients
        let exact = 10.0
            * 0.12
            * (0.2969 * 2.0 / 3.0 - 0.1260 / 2.0 - 0.3516 / 3.0 + 0.2843 / 4.0 - 0.1036 / 5.0);
        let area = signed_area(&s);
        assert!((area - exact).abs() < 1e-6, "area {area} against {exact}");
        let wing = extrude(&s, 2.0, -0.5, 0.5).unwrap();
        let vol = closed_and_outward(&wing, "NACA 0012 wing");
        assert!(
            (vol - 4.0 * area).abs() < 1e-9 * vol.abs() + 1e-12,
            "volume {vol}"
        );
    }

    #[test]
    fn cambered_section_with_backward_leading_edge_is_capped() {
        // 4412: near the leading edge the upper surface runs to negative x first.
        let s = naca4_section(Naca4::parse("4412").unwrap(), 64, 1e-7);
        assert!(s.iter().any(|p| p.0 < 0.0));
        let wing = extrude(&s, 1.0, 0.0, 0.1).unwrap();
        let vol = closed_and_outward(&wing, "NACA 4412 wing");
        assert!((vol - 0.1 * signed_area(&s)).abs() < 1e-12);
    }

    /// Largest distance of the points `s` from the polygon `exact`, and where it occurs.
    fn worst_distance(s: &[(f64, f64)], exact: &[(f64, f64)]) -> (f64, (f64, f64)) {
        let n = exact.len();
        s.iter()
            .map(|&p| {
                let d = (0..n)
                    .map(|i| dist_to_segment(p, exact[i], exact[(i + 1) % n]))
                    .fold(f64::INFINITY, f64::min);
                (d, p)
            })
            .fold((0.0, (0.0, 0.0)), |a, b| if b.0 > a.0 { b } else { a })
    }

    #[test]
    fn table_points_stay_vertices_and_the_spline_is_close_to_the_formula() {
        // ordinates of NACA 0012 at 65 cosine stations, like the RAE 2822 table of AR 138;
        // the refined table section must stay close to the exact section everywhere
        let naca = Naca4::parse("0012").unwrap();
        let n = 64;
        let x = |i: usize| 0.5 * (1.0 - (PI * i as f64 / n as f64).cos());
        let upper: Vec<_> = (0..=n).map(|i| naca.surface_point(x(i), true)).collect();
        let lower: Vec<_> = (0..=n).map(|i| naca.surface_point(x(i), false)).collect();
        let o = Ordinates {
            upper: upper.clone(),
            lower,
        };
        assert!(o.sharp_trailing_edge());
        let s = o.section(1e-7);
        for p in &upper {
            assert!(
                s.iter().any(|q| dist(*p, *q) == 0.0),
                "table point {p:?} lost"
            );
        }
        let exact = naca4_section(naca, 256, 1e-9);
        let (worst, at) = worst_distance(&s, &exact);
        println!(
            "{} points; largest distance from the exact section {worst:.2e} at {at:?}",
            s.len()
        );
        assert!(
            worst < 5e-6,
            "spline is {worst:.2e} from the formula at {at:?}"
        );
        closed_and_outward(&extrude(&s, 1.0, 0.0, 1.0).unwrap(), "table wing");
    }

    #[test]
    fn cut_trailing_edge_leaves_a_base_of_the_requested_height() {
        for (code, t) in [("0012", 0.0025), ("4412", 0.005)] {
            let naca = Naca4::parse(code).unwrap();
            let s = naca4_section(naca, 64, 1e-8);
            let (cut, x_cut) = cut_trailing_edge(&s, t).unwrap();
            // the base is the closing edge, vertical, and as high as asked (within the
            // polygon tolerance)
            let (top, bottom) = (cut[0], *cut.last().unwrap());
            assert_eq!((top.0, bottom.0), (x_cut, x_cut));
            assert!(
                (top.1 - bottom.1 - t).abs() < 1e-7,
                "{code}: base {}",
                top.1 - bottom.1
            );
            assert!(cut.iter().all(|p| p.0 <= x_cut));
            // for the symmetric section the station follows from the formula
            if code == "0012" {
                let (mut a, mut b) = (0.5, 1.0);
                for _ in 0..100 {
                    let m = 0.5 * (a + b);
                    if 2.0 * naca.half_thickness(m) > t {
                        a = m
                    } else {
                        b = m
                    }
                }
                assert!((x_cut - a).abs() < 1e-5, "cut at {x_cut}, formula {a}");
            }
            let area = signed_area(&cut);
            assert!(area > 0.0 && area < signed_area(&s));
            let wing = extrude(&cut, 1.0, 0.0, 0.05).unwrap();
            closed_and_outward(&wing, code);
        }
        let s = naca4_section(Naca4::parse("0012").unwrap(), 64, 1e-7);
        assert!(cut_trailing_edge(&s, 0.5).is_err());
        assert!(cut_trailing_edge(&s, 0.0).is_err());
    }

    #[test]
    fn columns_are_parsed_and_checked() {
        let text = "# x yu yl\n0 0 0\n0.1 0.05 -0.04\n0.5 0.06 -0.03\n0.9 0.02 -0.01\n1 0 0\n";
        let o = Ordinates::parse_columns(text).unwrap();
        assert_eq!(o.upper.len(), 5);
        assert_eq!(o.lower[1], (0.1, -0.04));
        assert!(Ordinates::parse_columns("0 0 0\n0.5 0.1\n").is_err());
        assert!(Ordinates::parse_columns("0 0 0\n0.5 0 0\n0.4 0 0\n1 0 0\n").is_err());
    }
}
