//! Exact solution of the Riemann problem of the one-dimensional Euler equations for an
//! ideal gas (Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics", 3rd ed.,
//! Springer 2009, chapter 4).

/// Primitive state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prim {
    /// Density.
    pub rho: f64,
    /// Velocity.
    pub u: f64,
    /// Pressure.
    pub p: f64,
}

/// The solved problem: star-region pressure and velocity and the wave speeds.
#[derive(Clone, Copy, Debug)]
pub struct Riemann {
    /// Left state.
    pub left: Prim,
    /// Right state.
    pub right: Prim,
    /// Ratio of specific heats.
    pub gamma: f64,
    /// Pressure between the nonlinear waves.
    pub p_star: f64,
    /// Velocity between the nonlinear waves (contact speed).
    pub u_star: f64,
}

fn sound(s: &Prim, g: f64) -> f64 {
    (g * s.p / s.rho).sqrt()
}

/// Toro's pressure function `f_K(p)` and its derivative.
fn pressure_function(p: f64, s: &Prim, g: f64) -> (f64, f64) {
    let c = sound(s, g);
    if p > s.p {
        let a = 2.0 / ((g + 1.0) * s.rho);
        let b = (g - 1.0) / (g + 1.0) * s.p;
        let q = (a / (p + b)).sqrt();
        ((p - s.p) * q, q * (1.0 - 0.5 * (p - s.p) / (b + p)))
    } else {
        let r = p / s.p;
        let e = (g - 1.0) / (2.0 * g);
        (
            2.0 * c / (g - 1.0) * (r.powf(e) - 1.0),
            1.0 / (s.rho * c) * r.powf(-(g + 1.0) / (2.0 * g)),
        )
    }
}

impl Riemann {
    /// Solves the star region by Newton iteration.
    pub fn new(left: Prim, right: Prim, gamma: f64) -> Self {
        let g = gamma;
        let du = right.u - left.u;
        let (cl, cr) = (sound(&left, g), sound(&right, g));
        // two-rarefaction guess
        let e = (g - 1.0) / (2.0 * g);
        let mut p = ((cl + cr - 0.5 * (g - 1.0) * du)
            / (cl / left.p.powf(e) + cr / right.p.powf(e)))
        .powf(1.0 / e)
        .max(1e-12);
        for _ in 0..100 {
            let (fl, dl) = pressure_function(p, &left, g);
            let (fr, dr) = pressure_function(p, &right, g);
            let next = (p - (fl + fr + du) / (dl + dr)).max(1e-14);
            let done = (next - p).abs() / (0.5 * (next + p)) < 1e-15;
            p = next;
            if done {
                break;
            }
        }
        let (fl, _) = pressure_function(p, &left, g);
        let (fr, _) = pressure_function(p, &right, g);
        Riemann {
            left,
            right,
            gamma,
            p_star: p,
            u_star: 0.5 * (left.u + right.u) + 0.5 * (fr - fl),
        }
    }

    /// Speed of the right-going shock, if the right wave is a shock.
    pub fn right_shock_speed(&self) -> Option<f64> {
        let (g, s) = (self.gamma, &self.right);
        (self.p_star > s.p).then(|| {
            let c = sound(s, g);
            s.u + c * ((g + 1.0) / (2.0 * g) * self.p_star / s.p + (g - 1.0) / (2.0 * g)).sqrt()
        })
    }

    /// Density between the contact and the right wave.
    pub fn rho_star_right(&self) -> f64 {
        let (g, s) = (self.gamma, &self.right);
        let r = self.p_star / s.p;
        if self.p_star > s.p {
            let k = (g - 1.0) / (g + 1.0);
            s.rho * (r + k) / (r * k + 1.0)
        } else {
            s.rho * r.powf(1.0 / g)
        }
    }

    /// Density between the left wave and the contact.
    pub fn rho_star_left(&self) -> f64 {
        let (g, s) = (self.gamma, &self.left);
        let r = self.p_star / s.p;
        if self.p_star > s.p {
            let k = (g - 1.0) / (g + 1.0);
            s.rho * (r + k) / (r * k + 1.0)
        } else {
            s.rho * r.powf(1.0 / g)
        }
    }

    /// State at `xi = x / t` (Toro section 4.5).
    pub fn sample(&self, xi: f64) -> Prim {
        let g = self.gamma;
        let (l, r) = (&self.left, &self.right);
        let (ps, us) = (self.p_star, self.u_star);
        if xi <= us {
            let cl = sound(l, g);
            if ps > l.p {
                let sl =
                    l.u - cl * ((g + 1.0) / (2.0 * g) * ps / l.p + (g - 1.0) / (2.0 * g)).sqrt();
                if xi <= sl {
                    *l
                } else {
                    Prim {
                        rho: self.rho_star_left(),
                        u: us,
                        p: ps,
                    }
                }
            } else {
                let shl = l.u - cl;
                let cml = cl * (ps / l.p).powf((g - 1.0) / (2.0 * g));
                let stl = us - cml;
                if xi <= shl {
                    *l
                } else if xi > stl {
                    Prim {
                        rho: self.rho_star_left(),
                        u: us,
                        p: ps,
                    }
                } else {
                    let c = 2.0 / (g + 1.0) * (cl + (g - 1.0) / 2.0 * (l.u - xi));
                    let u = 2.0 / (g + 1.0) * (cl + (g - 1.0) / 2.0 * l.u + xi);
                    let rho = l.rho * (c / cl).powf(2.0 / (g - 1.0));
                    let p = l.p * (c / cl).powf(2.0 * g / (g - 1.0));
                    Prim { rho, u, p }
                }
            }
        } else {
            let cr = sound(r, g);
            if ps > r.p {
                let sr =
                    r.u + cr * ((g + 1.0) / (2.0 * g) * ps / r.p + (g - 1.0) / (2.0 * g)).sqrt();
                if xi >= sr {
                    *r
                } else {
                    Prim {
                        rho: self.rho_star_right(),
                        u: us,
                        p: ps,
                    }
                }
            } else {
                let shr = r.u + cr;
                let cmr = cr * (ps / r.p).powf((g - 1.0) / (2.0 * g));
                let str = us + cmr;
                if xi >= shr {
                    *r
                } else if xi < str {
                    Prim {
                        rho: self.rho_star_right(),
                        u: us,
                        p: ps,
                    }
                } else {
                    let c = 2.0 / (g + 1.0) * (cr - (g - 1.0) / 2.0 * (r.u - xi));
                    let u = 2.0 / (g + 1.0) * (-cr + (g - 1.0) / 2.0 * r.u + xi);
                    let rho = r.rho * (c / cr).powf(2.0 / (g - 1.0));
                    let p = r.p * (c / cr).powf(2.0 * g / (g - 1.0));
                    Prim { rho, u, p }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sod_star_state_matches_toro() {
        // Toro Table 4.3, test 1: p* = 0.30313, u* = 0.92745, rho*L = 0.42632, rho*R = 0.26557
        let r = Riemann::new(
            Prim {
                rho: 1.0,
                u: 0.0,
                p: 1.0,
            },
            Prim {
                rho: 0.125,
                u: 0.0,
                p: 0.1,
            },
            1.4,
        );
        println!(
            "Sod star state: p* {:.5} u* {:.5} rhoL* {:.5} rhoR* {:.5} shock {:.5} (Toro: 0.30313 0.92745 0.42632 0.26557, tol 1e-5)",
            r.p_star,
            r.u_star,
            r.rho_star_left(),
            r.rho_star_right(),
            r.right_shock_speed().unwrap()
        );
        assert!((r.p_star - 0.30313).abs() < 1e-5);
        assert!((r.u_star - 0.92745).abs() < 1e-5);
        assert!((r.rho_star_left() - 0.42632).abs() < 1e-5);
        assert!((r.rho_star_right() - 0.26557).abs() < 1e-5);
    }
}
