//! Velocity and density gradients (section 7) and the WALE subgrid viscosity (section 8) of
//! `docs/spec/collision.md`.

use crate::lattice::Lattice;
use crate::real::Real;

/// What lies next to a cell along one axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Neighbor<R> {
    /// A fluid cell with this density deviation and velocity.
    Fluid {
        /// Density deviation of the neighbour.
        drho: R,
        /// Velocity of the neighbour.
        u: [R; 3],
    },
    /// A solid cell with this wall velocity. The wall is on the shared face, half a cell away.
    Solid {
        /// Wall velocity.
        u_wall: [R; 3],
    },
    /// No value to use: an inactive cell. A cell of a patch that is not in memory is not
    /// this but a solid at rest, `Solid { u_wall: [0; 3] }` (`docs/spec/layout.md` section 5).
    Missing,
}

/// The finite-difference inputs of the collision: `has_grad` of the spec is true exactly when
/// these are passed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gradients<R> {
    /// Velocity gradient `G[a][b] = d u_b / d x_a`.
    pub u: [[R; 3]; 3],
    /// Density gradient `grho[a] = d rho / d x_a`.
    pub rho: [R; 3],
}

impl<R: Real> Gradients<R> {
    /// Zero gradients.
    pub fn zero() -> Self {
        Gradients {
            u: [[R::zero(); 3]; 3],
            rho: [R::zero(); 3],
        }
    }

    /// A velocity gradient with zero density gradient.
    pub fn velocity_only(u: [[R; 3]; 3]) -> Self {
        Gradients {
            u,
            rho: [R::zero(); 3],
        }
    }
}

/// One row `G[axis][..]` of the velocity gradient: the derivative of the velocity along one
/// axis, from the cell's own velocity and its two neighbours on that axis.
///
/// When either neighbour is [`Neighbor::Missing`] (inactive) the row is zero.
pub fn gradient_row<R: Real>(
    lat: &Lattice<R>,
    center: &[R; 3],
    minus: &Neighbor<R>,
    plus: &Neighbor<R>,
) -> [R; 3] {
    use Neighbor::{Fluid, Solid};
    let (c, third, four_thirds) = (center, lat.third, lat.four_thirds);
    match (minus, plus) {
        (Fluid { u: m, .. }, Fluid { u: p, .. }) => [0, 1, 2].map(|b| (p[b] - m[b]).half()),
        (Solid { u_wall: w }, Fluid { u: p, .. }) => {
            [0, 1, 2].map(|b| -(four_thirds * w[b]) + c[b] + third * p[b])
        }
        (Fluid { u: m, .. }, Solid { u_wall: w }) => {
            [0, 1, 2].map(|b| four_thirds * w[b] - c[b] - third * m[b])
        }
        (Solid { u_wall: wm }, Solid { u_wall: wp }) => [0, 1, 2].map(|b| wp[b] - wm[b]),
        _ => [R::zero(); 3],
    }
}

/// One component of the density gradient: the central difference of the density deviation
/// along one axis. A solid neighbour counts with the cell's own value (zero normal gradient
/// at the wall); when either neighbour is [`Neighbor::Missing`] (inactive) the result is zero.
pub fn density_slope<R: Real>(center: R, minus: &Neighbor<R>, plus: &Neighbor<R>) -> R {
    let value = |n: &Neighbor<R>| match n {
        Neighbor::Fluid { drho, .. } => Some(*drho),
        Neighbor::Solid { .. } => Some(center),
        Neighbor::Missing => None,
    };
    match (value(minus), value(plus)) {
        (Some(m), Some(p)) => (p - m).half(),
        _ => R::zero(),
    }
}

/// WALE subgrid viscosity for the gradient `G[a][b] = d u_b / d x_a` and the constant `c_w`.
/// The filter width is one cell.
pub fn wale<R: Real>(grad: &[[R; 3]; 3], c_w: R) -> R {
    if R::WALE_IN_F64 {
        let g = grad.map(|row| row.map(R::to_f64));
        return R::from_f64(wale::<f64>(&g, c_w.to_f64()));
    }
    let zero = R::zero();
    // g(i, j) = d u_i / d x_j
    let g = |i: usize, j: usize| grad[j][i];
    let mut g2 = [[zero; 3]; 3];
    for (i, row) in g2.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = g(i, 0) * g(0, j) + g(i, 1) * g(1, j) + g(i, 2) * g(2, j);
        }
    }
    let trace_third = (g2[0][0] + g2[1][1] + g2[2][2]) * R::from_ratio(1, 3);
    let mut ss = zero;
    let mut sdsd = zero;
    for i in 0..3 {
        for j in 0..3 {
            let s = (g(i, j) + g(j, i)).half();
            let mut sd = (g2[i][j] + g2[j][i]).half();
            if i == j {
                sd = sd - trace_third;
            }
            ss = ss + s * s;
            sdsd = sdsd + sd * sd;
        }
    }
    // x^(3/2) = x sqrt(x), x^(5/2) = x^2 sqrt(x), x^(5/4) = x sqrt(sqrt(x))
    let op1 = sdsd * sdsd.sqrt();
    let op2 = ss * ss * ss.sqrt() + sdsd * sdsd.sqrt().sqrt();
    c_w * c_w * op1 / (op2 + R::from_f64(1e-30))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dd::Dd;
    use crate::fx::Fx64;

    /// The spec formula evaluated with `powf`.
    fn wale_powf(grad: &[[f64; 3]; 3], c_w: f64) -> f64 {
        let g = |i: usize, j: usize| grad[j][i];
        let mut g2 = [[0.0; 3]; 3];
        for (i, row) in g2.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (0..3).map(|k| g(i, k) * g(k, j)).sum();
            }
        }
        let tr: f64 = (0..3).map(|k| g2[k][k]).sum();
        let (mut ss, mut sdsd) = (0.0, 0.0);
        for i in 0..3 {
            for j in 0..3 {
                let s = 0.5 * (g(i, j) + g(j, i));
                let sd = 0.5 * (g2[i][j] + g2[j][i]) - if i == j { tr / 3.0 } else { 0.0 };
                ss += s * s;
                sdsd += sd * sd;
            }
        }
        c_w * c_w * sdsd.powf(1.5) / (ss.powf(2.5) + sdsd.powf(1.25) + 1e-30)
    }

    const G: [[f64; 3]; 3] = [
        [0.011, -0.004, 0.007],
        [0.002, -0.009, 0.013],
        [-0.006, 0.005, -0.001],
    ];

    #[test]
    fn wale_matches_the_formula_in_every_type() {
        let want = wale_powf(&G, 0.325);
        let got64 = wale(&G, 0.325);
        let got32 = f64::from(wale(&G.map(|r| r.map(|v| v as f32)), 0.325f32));
        let gdd = wale(&G.map(|r| r.map(Dd::from_f64)), Dd::from_f64(0.325)).to_f64();
        let gfx = wale(
            &G.map(|r| r.map(Fx64::<60>::from_f64)),
            Fx64::<60>::from_f64(0.325),
        )
        .to_f64();
        println!(
            "WALE nu_t: powf {want:.12e}, f64 {got64:.12e}, f32 {got32:.6e}, dd {gdd:.12e}, \
             fx64.60 {gfx:.12e} (tolerances 1e-13, 1e-4, 1e-13, 1e-12 relative)"
        );
        assert!((got64 / want - 1.0).abs() < 1e-13, "f64 {got64} vs {want}");
        assert!((gdd / want - 1.0).abs() < 1e-13, "dd {gdd} vs {want}");
        assert!((got32 / want - 1.0).abs() < 1e-4, "f32 {got32} vs {want}");
        assert!((gfx / want - 1.0).abs() < 1e-12, "fx {gfx} vs {want}");
        assert!(want > 0.0 && want < 1e-2);
    }

    #[test]
    fn wale_vanishes_for_pure_shear_and_zero_gradient() {
        let shear = [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.0, 0.0]]; // d u_x / d y
        assert_eq!(wale(&shear, 0.325), 0.0);
        assert_eq!(wale(&[[0.0f64; 3]; 3], 0.325), 0.0);
        assert_eq!(wale(&[[Dd::ZERO; 3]; 3], Dd::from_f64(0.325)), Dd::ZERO);
    }

    fn fluid(u: [f64; 3]) -> Neighbor<f64> {
        Neighbor::Fluid { drho: 0.0, u }
    }

    fn solid(u_wall: [f64; 3]) -> Neighbor<f64> {
        Neighbor::Solid { u_wall }
    }

    #[test]
    fn one_sided_rows_are_exact_for_parabolas() {
        // u_b(t) = c0 + c1 t + c2 t^2 along the axis, cell centre at t = 0, wall at -1/2 or +1/2.
        let lat = Lattice::<f64>::new();
        let prof = |t: f64| [0.3 + 0.2 * t - 0.05 * t * t, -0.1 * t + 0.02 * t * t, 0.07];
        let exact = [0.2, -0.1, 0.0];
        let c = prof(0.0);
        let rows = [
            gradient_row(&lat, &c, &solid(prof(-0.5)), &fluid(prof(1.0))),
            gradient_row(&lat, &c, &fluid(prof(-1.0)), &solid(prof(0.5))),
        ];
        for row in rows {
            for b in 0..3 {
                assert!((row[b] - exact[b]).abs() < 1e-15, "{row:?}");
            }
        }
        // central difference and the two-wall case
        let central = gradient_row(&lat, &c, &fluid(prof(-1.0)), &fluid(prof(1.0)));
        assert!((central[0] - 0.2).abs() < 1e-15);
        let walls = gradient_row(&lat, &c, &solid([0.0; 3]), &solid([0.5, 0.0, 0.0]));
        assert_eq!(walls, [0.5, 0.0, 0.0]);
        let none = gradient_row(&lat, &c, &Neighbor::Missing, &fluid(prof(1.0)));
        assert_eq!(none, [0.0; 3]);
    }

    #[test]
    fn density_slope_follows_section_7() {
        let f = |drho: f64| Neighbor::Fluid { drho, u: [0.0; 3] };
        let wall = solid([0.1, 0.0, 0.0]);
        // central difference
        assert_eq!(density_slope(0.5, &f(0.25), &f(1.0)), 0.375);
        // a solid neighbour counts with the cell's own value
        assert_eq!(density_slope(0.5, &wall, &f(1.0)), 0.25);
        assert_eq!(density_slope(0.5, &f(0.25), &wall), 0.125);
        assert_eq!(density_slope(0.5, &wall, &wall), 0.0);
        // a missing neighbour zeroes the axis
        assert_eq!(density_slope(0.5, &Neighbor::Missing, &f(1.0)), 0.0);
        assert_eq!(density_slope(0.5, &f(0.25), &Neighbor::Missing), 0.0);
    }
}
