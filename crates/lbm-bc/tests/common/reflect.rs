//! Measurement of the reflection of a plane sound-wave packet from the upper x face.
//!
//! Two boxes start from the same state: the test box, which ends at the face under test
//! (with or without an absorbing layer in front of it), and a reference box that is the
//! same up to that place and continues far beyond it. Up to the time the wave could have
//! come back from the far end of the reference box, the difference of the two density
//! fields in the cells they share (outside the layer) is exactly what the face under test
//! sent back. The reflection coefficient is the largest difference over space and time
//! divided by the peak amplitude of the incident packet.

use std::f64::consts::PI;

use lbm_bc::{
    BoxSim, Condition, Face, FarFieldRule, Layer, PmlOptions, Prescribed, PressureRule, Source,
    SpongeMode, VelocityRule,
};
use rayon::prelude::*;

use super::{CS, params};

/// The incident packet: a plane wave under a Gaussian envelope in x, periodic in y.
#[derive(Clone, Copy, Debug)]
pub struct Packet {
    /// Wavelength in cells.
    pub lambda: f64,
    /// Angle between the wave vector and the x axis, in degrees.
    pub theta_deg: f64,
    /// Cells in y. It must hold a whole number of wavelengths along y.
    pub ny: usize,
    /// Mean-flow Mach number along +x (negative: flow into the box through the face).
    pub mach: f64,
    /// Mean-flow Mach number along +y, along the face.
    pub mach_t: f64,
    /// Peak density amplitude.
    pub amp: f64,
    /// 1/e half-width of the envelope along x, in cells.
    pub width: f64,
}

impl Packet {
    /// A packet of wavelength about 32 cells at `theta_deg` (0, 30 or 60). The wavelength
    /// is adjusted so that the wave fits the periodic direction: exactly 32 cells at 0 and
    /// 30 degrees, 32.04 cells at 60 degrees (37 cells in y).
    pub fn new(theta_deg: f64, mach: f64) -> Self {
        Self::with(32.0, theta_deg, mach, 0.0)
    }

    /// A packet of wavelength about `lambda` cells at `theta_deg`, on a mean flow of Mach
    /// number `mach` through the face and `mach_t` along it. The wavelength is adjusted so
    /// that the wave fits the periodic direction.
    pub fn with(lambda: f64, theta_deg: f64, mach: f64, mach_t: f64) -> Self {
        let theta = theta_deg.to_radians();
        let (ny, lambda) = if theta_deg == 0.0 {
            (1, lambda)
        } else {
            let ny = (lambda / theta.sin()).round();
            (ny as usize, ny * theta.sin())
        };
        Packet {
            lambda,
            theta_deg,
            ny,
            mach,
            mach_t,
            amp: 1e-5,
            width: 1.25 * lambda / theta.cos(),
        }
    }

    fn k(&self) -> [f64; 2] {
        let k = 2.0 * PI / self.lambda;
        let theta = self.theta_deg.to_radians();
        [k * theta.cos(), k * theta.sin()]
    }

    /// Mean-flow velocity.
    pub fn u0(&self) -> [f64; 3] {
        [self.mach * CS, self.mach_t * CS, 0.0]
    }

    /// Speed of the envelope along x.
    pub fn speed(&self) -> f64 {
        CS * (self.theta_deg.to_radians().cos() + self.mach)
    }

    /// Speed along x of the reflected packet (specular reflection, small Mach number).
    pub fn return_speed(&self) -> f64 {
        CS * (self.theta_deg.to_radians().cos() - self.mach)
    }

    /// Density and velocity at cell `(x, y)` with the packet centred at `x0`.
    pub fn state(&self, x0: f64, x: usize, y: usize) -> (f64, [f64; 3]) {
        let [kx, ky] = self.k();
        let dx = x as f64 - x0;
        let env = (-(dx / self.width).powi(2)).exp();
        let s = self.amp * env * (kx * dx + ky * y as f64).cos();
        let theta = self.theta_deg.to_radians();
        let u0 = self.u0();
        (
            1.0 + s,
            [
                u0[0] + CS * s * theta.cos(),
                u0[1] + CS * s * theta.sin(),
                0.0,
            ],
        )
    }
}

/// The condition on the face under test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Pressure,
    Velocity,
    FarField,
    Outflow,
}

impl Kind {
    pub const ALL: [Kind; 4] = [
        Kind::Pressure,
        Kind::Velocity,
        Kind::FarField,
        Kind::Outflow,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Pressure => "pressure",
            Kind::Velocity => "velocity",
            Kind::FarField => "far field",
            Kind::Outflow => "outflow",
        }
    }

    pub fn condition(self, u0: [f64; 3]) -> Condition {
        let mean = Source::constant(Prescribed::state(0.0, u0));
        match self {
            Kind::Pressure => Condition::Pressure(mean),
            Kind::Velocity => Condition::Velocity(mean),
            Kind::FarField => Condition::FarField(mean),
            Kind::Outflow => Condition::outflow(),
        }
    }
}

/// One test box: the face under test and the layer in front of it.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub kind: Kind,
    /// Thickness in cells, `sigma_max`, profile and added viscosity; `None` for no layer.
    pub layer: Option<Layer>,
    /// A second band in front of the same face, used to add viscosity over a depth of its
    /// own; it may be thicker than `layer`.
    pub viscous: Option<Layer>,
    /// `Some`: `layer` is a matched layer with these options, and `mode` is not used.
    pub pml: Option<PmlOptions>,
    pub mode: SpongeMode,
    pub velocity_rule: VelocityRule,
    pub pressure_rule: PressureRule,
    pub far_field_rule: FarFieldRule,
}

impl Case {
    pub fn bare(kind: Kind) -> Self {
        Case {
            kind,
            layer: None,
            viscous: None,
            pml: None,
            mode: SpongeMode::Both,
            velocity_rule: VelocityRule::Shift,
            pressure_rule: PressureRule::Shift,
            far_field_rule: FarFieldRule::Shift,
        }
    }

    pub fn with_layer(kind: Kind, thickness: f64, sigma_max: f64) -> Self {
        Case {
            layer: Some(Layer::new(Face::Xmax, thickness, sigma_max)),
            ..Case::bare(kind)
        }
    }

    /// Cells taken up by the bands in front of the face.
    fn depth(&self) -> f64 {
        [self.layer, self.viscous]
            .iter()
            .flatten()
            .map(|l| l.thickness)
            .fold(0.0, f64::max)
    }
}

fn build(packet: &Packet, nx: usize, x0: f64, upper: Condition, nu: f64) -> BoxSim {
    let u0 = packet.u0();
    let mut cond: [Condition; 6] = std::array::from_fn(|_| Condition::Periodic);
    cond[Face::Xmin.index()] = Kind::FarField.condition(u0);
    cond[Face::Xmax.index()] = upper;
    let mut sim = BoxSim::new([nx, packet.ny, 1], cond, params(nu)).expect("box");
    sim.set_parallel(false);
    sim.set_equilibrium(|x, y, _| packet.state(x0, x, y));
    sim
}

/// Result of one case.
#[derive(Clone, Copy, Debug)]
pub struct Reflection {
    /// Largest density difference to the reference divided by the incident peak.
    pub coefficient: f64,
    /// Step at which the largest difference occurred.
    pub at_step: usize,
    /// Steps run.
    pub steps: usize,
}

/// Reflection coefficients of `cases` for the packet.
///
/// The box has `interior` cells in front of the layer, chosen here: the packet starts near
/// the lower x face, and the interior is long enough that the run ends before anything the
/// lower x face sends back of the reflected packet can reach the measurement window.
pub fn measure(packet: &Packet, cases: &[Case], nu: f64) -> Vec<Reflection> {
    let thickest = cases.iter().map(Case::depth).fold(0.0, f64::max);
    let reach = 2.3 * packet.width;
    let x0 = (reach + 20.0).ceil();
    let (v_in, v_out) = (packet.speed(), packet.return_speed());
    let window = WINDOW as f64;
    let interior = (((thickest + 2.0 * reach + window) / v_in + (thickest + reach) / v_out)
        / (1.0 / v_in + 1.0 / v_out))
        .max(x0 + reach + window)
        .ceil() as usize
        + 8;
    // Until the tail of the reflected packet has come back out of the thickest layer.
    let steps = ((interior as f64 - x0 + thickest + reach) / v_in + (thickest + reach) / v_out)
        .ceil() as usize;
    // The reference box must be long enough that nothing returns from its far end: the
    // head of the packet travels `interior - x0 - reach + e` cells to the end and `e` back.
    let extension = ((steps as f64 - (interior as f64 - x0 - reach) / v_in)
        / (1.0 / v_in + 1.0 / v_out))
        .ceil() as usize
        + 16;
    let u0 = packet.u0();
    let target = Source::constant(Prescribed::state(0.0, u0));

    let mut reference = build(
        packet,
        interior + extension,
        x0,
        Kind::FarField.condition(u0),
        nu,
    );
    let mut boxes: Vec<BoxSim> = cases
        .iter()
        .map(|case| {
            let layer = case.depth().ceil() as usize;
            let mut sim = build(packet, interior + layer, x0, case.kind.condition(u0), nu);
            sim.set_velocity_rule(case.velocity_rule);
            sim.set_pressure_rule(case.pressure_rule);
            sim.set_far_field_rule(case.far_field_rule);
            let mut bands: Vec<Layer> = case.viscous.into_iter().collect();
            match (case.pml, case.layer) {
                (Some(options), Some(l)) => sim
                    .set_pml(&[l], target.clone(), options)
                    .expect("matched layer"),
                (_, l) => bands.extend(l),
            }
            if !bands.is_empty() {
                sim.set_sponge(&bands, target.clone(), case.mode)
                    .expect("layer");
            }
            sim
        })
        .collect();

    let ny = packet.ny;
    let mut worst = vec![(0.0f64, 0usize); cases.len()];
    let every = 2;
    for step in 1..=steps {
        rayon::join(
            || reference.step(),
            || boxes.par_iter_mut().for_each(BoxSim::step),
        );
        if step % every != 0 {
            continue;
        }
        let want: Vec<f64> = density(&reference, interior, ny);
        worst.par_iter_mut().zip(&boxes).for_each(|(w, sim)| {
            let got = density(sim, interior, ny);
            let d = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            if d > w.0 {
                *w = (d, step);
            }
        });
    }
    worst
        .into_iter()
        .map(|(d, at_step)| Reflection {
            coefficient: d / packet.amp,
            at_step,
            steps,
        })
        .collect()
}

/// Cells in front of the layer in which the difference is taken. The reflected packet has
/// to pass through them, and they are far enough from the lower x face that what that face
/// sends back of the reflected packet does not reach them during the run.
pub const WINDOW: usize = 32;

/// Density deviation of the cells with `interior - WINDOW <= x < interior`.
fn density(sim: &BoxSim, interior: usize, ny: usize) -> Vec<f64> {
    let f = sim.populations();
    let mut out = Vec::with_capacity(WINDOW * ny);
    for y in 0..ny {
        for x in interior - WINDOW..interior {
            out.push(f[sim.index(x, y, 0)].iter().sum());
        }
    }
    out
}

/// `20 log10(r)`.
pub fn db(r: f64) -> f64 {
    20.0 * r.log10()
}
