//! Amplitude reflection coefficients of the open faces, bare and behind an absorbing layer.
//!
//! Method (`tests/common/reflect.rs`): a plane-wave packet of wavelength 32 cells runs into
//! the upper x face. A reference box that continues past that face runs alongside from the
//! same state. The coefficient is the largest density difference between the two, in the
//! 32 cells in front of the layer, divided by the peak amplitude of the packet.

mod common;

use common::pool;
use common::reflect::{Case, Kind, Packet, Reflection, db, measure};
use lbm_bc::{Face, FarFieldRule, Layer, PressureRule, Profile, SpongeMode, VelocityRule};

const NU: f64 = 1e-5;

fn print(title: &str, names: &[String], results: &[Reflection]) {
    println!("{title}");
    for (name, r) in names.iter().zip(results) {
        println!(
            "  {name:<44} {:.3e} = {:7.1} dB   (step {} of {})",
            r.coefficient,
            db(r.coefficient),
            r.at_step,
            r.steps
        );
    }
}

fn layer_name(kind: Kind, thickness: f64, sigma: f64) -> String {
    format!(
        "{} + layer {thickness:.0} cells, sigma_max {sigma}",
        kind.name()
    )
}

#[test]
fn normal_incidence_without_and_with_a_layer() {
    let packet = Packet::new(0.0, 0.0);
    let mut cases = Vec::new();
    let mut names = Vec::new();
    for kind in Kind::ALL {
        cases.push(Case::bare(kind));
        names.push(format!("{}, no layer", kind.name()));
    }
    for (thickness, sigma) in [(16.0, 0.32), (32.0, 0.16), (64.0, 0.08)] {
        cases.push(Case::with_layer(Kind::FarField, thickness, sigma));
        names.push(layer_name(Kind::FarField, thickness, sigma));
    }
    for kind in [Kind::Pressure, Kind::Velocity, Kind::Outflow] {
        cases.push(Case::with_layer(kind, 32.0, 0.16));
        names.push(layer_name(kind, 32.0, 0.16));
    }
    cases.push(Case {
        far_field_rule: FarFieldRule::Equilibrium,
        ..Case::bare(Kind::FarField)
    });
    names.push("far field, equilibrium only (DESIGN 4.11)".to_string());
    let r = pool().install(|| measure(&packet, &cases, NU));
    print(
        "normal incidence, no mean flow, wavelength 32 cells, nu = 1e-5:",
        &names,
        &r,
    );
    println!(
        "  limits: pressure and velocity faces above 0.9, far field and outflow 0.2 to 0.35,\n  \
         layers of 16 / 32 / 64 cells below 3e-3 / 1e-3 / 1e-4"
    );
    assert!(r[0].coefficient > 0.9 && r[1].coefficient > 0.9);
    assert!((0.2..0.35).contains(&r[2].coefficient) && (0.2..0.35).contains(&r[3].coefficient));
    assert!(r[4].coefficient < 3e-3 && r[5].coefficient < 1e-3 && r[6].coefficient < 1e-4);
    assert!(r[7..10].iter().all(|x| x.coefficient < 1e-3));
}

/// The full table of the report. About ten minutes on twelve threads.
#[test]
#[ignore = "long: the full table of docs/reports/boundary.md"]
fn reflection_table() {
    let products = [0.64, 1.25, 2.5, 5.0];
    let mut cases = Vec::new();
    let mut names = Vec::new();
    for kind in Kind::ALL {
        cases.push(Case::bare(kind));
        names.push(format!("{}, no layer", kind.name()));
    }
    for thickness in [16.0, 32.0, 64.0] {
        for product in products {
            let sigma = product / thickness;
            cases.push(Case::with_layer(Kind::FarField, thickness, sigma));
            names.push(layer_name(Kind::FarField, thickness, sigma));
        }
    }
    for kind in [Kind::Pressure, Kind::Velocity, Kind::Outflow] {
        cases.push(Case::with_layer(kind, 32.0, 0.08));
        names.push(layer_name(kind, 32.0, 0.08));
    }
    for (theta, mach) in [
        (0.0, 0.0),
        (0.0, 0.1),
        (0.0, -0.1),
        (30.0, 0.0),
        (30.0, 0.1),
        (30.0, -0.1),
        (60.0, 0.0),
    ] {
        let packet = Packet::new(theta, mach);
        let r = pool().install(|| measure(&packet, &cases, NU));
        print(
            &format!("angle {theta} degrees, Mach {mach} towards the face:"),
            &names,
            &r,
        );
    }
}

/// Variants at normal incidence: profile, which part of the state is pulled, and the
/// rules of DESIGN 4.11 for the bare faces.
#[test]
#[ignore = "long: variants for docs/reports/boundary.md"]
fn reflection_variants() {
    let layer = |thickness: f64, sigma: f64, profile: Profile| Case {
        layer: Some(Layer::new(Face::Xmax, thickness, sigma).with_profile(profile)),
        ..Case::bare(Kind::FarField)
    };
    let mut cases = Vec::new();
    let mut names = Vec::new();
    for (thickness, sigma) in [(16.0, 0.32), (32.0, 0.16), (32.0, 0.32), (64.0, 0.08)] {
        for (name, profile) in [
            ("quintic", Profile::Quintic),
            ("square", Profile::Power(2.0)),
            ("cubic", Profile::Power(3.0)),
        ] {
            cases.push(layer(thickness, sigma, profile));
            names.push(format!(
                "{name} profile, {thickness:.0} cells, sigma_max {sigma}"
            ));
        }
    }
    for (name, mode) in [
        ("density and velocity", SpongeMode::Both),
        ("density only", SpongeMode::Density),
        ("velocity only", SpongeMode::Velocity),
    ] {
        for sigma in [0.04, 0.16] {
            cases.push(Case {
                mode,
                ..Case::with_layer(Kind::FarField, 32.0, sigma)
            });
            names.push(format!("pulls {name}, 32 cells, sigma_max {sigma}"));
        }
    }
    for mach in [0.0, 0.1] {
        let packet = Packet::new(0.0, mach);
        let r = pool().install(|| measure(&packet, &cases, NU));
        print(
            &format!("layer variants, normal incidence, Mach {mach}:"),
            &names,
            &r,
        );
    }

    let rules = [
        ("pressure, rule of the spec", Case::bare(Kind::Pressure)),
        (
            "pressure, anti-bounce-back (DESIGN 4.11)",
            Case {
                pressure_rule: PressureRule::AntiBounceBack,
                ..Case::bare(Kind::Pressure)
            },
        ),
        ("velocity, rule of the spec", Case::bare(Kind::Velocity)),
        (
            "velocity, reflection (DESIGN 4.11)",
            Case {
                velocity_rule: VelocityRule::Reflect,
                ..Case::bare(Kind::Velocity)
            },
        ),
    ];
    let names: Vec<String> = rules.iter().map(|r| r.0.to_string()).collect();
    let cases: Vec<Case> = rules.iter().map(|r| r.1).collect();
    for (theta, mach) in [
        (0.0, 0.0),
        (0.0, 0.1),
        (0.0, -0.1),
        (30.0, 0.0),
        (60.0, 0.0),
    ] {
        let packet = Packet::new(theta, mach);
        let r = pool().install(|| measure(&packet, &cases, NU));
        print(
            &format!("face rules, angle {theta} degrees, Mach {mach}:"),
            &names,
            &r,
        );
    }
}

/// A layer that leaves the velocity along the face alone, against the layer of the spec.
#[test]
#[ignore = "long: variant for docs/reports/boundary.md"]
fn layer_that_spares_the_tangential_velocity() {
    let mut cases = Vec::new();
    let mut names = Vec::new();
    for thickness in [32.0, 64.0] {
        for product in [0.64, 1.25, 2.5, 5.0] {
            let sigma = product / thickness;
            for (name, mode) in [
                ("spec", SpongeMode::Both),
                ("normal only", SpongeMode::Normal(0)),
            ] {
                cases.push(Case {
                    mode,
                    ..Case::with_layer(Kind::FarField, thickness, sigma)
                });
                names.push(format!(
                    "{name}, {thickness:.0} cells, sigma_max x cells {product}"
                ));
            }
        }
    }
    for theta in [0.0, 30.0, 60.0] {
        let packet = Packet::new(theta, 0.0);
        let r = pool().install(|| measure(&packet, &cases, NU));
        print(&format!("angle {theta} degrees, no mean flow:"), &names, &r);
    }
}

/// The arrangement that does best for a vortex (`tests/vortex.rs`): a band of added
/// viscosity with the absorbing layer in its outer half. Here: what it does to sound.
#[test]
#[ignore = "long: variant for docs/reports/boundary.md"]
fn layer_behind_a_band_of_added_viscosity() {
    let viscous = Some(Layer::new(Face::Xmax, 64.0, 0.0).with_viscosity(0.1));
    let cases = [
        Case::with_layer(Kind::FarField, 32.0, 0.04),
        Case {
            viscous,
            ..Case::with_layer(Kind::FarField, 32.0, 0.04)
        },
        Case::with_layer(Kind::FarField, 64.0, 0.02),
        Case {
            viscous,
            ..Case::with_layer(Kind::FarField, 64.0, 0.02)
        },
        Case {
            viscous,
            ..Case::bare(Kind::Outflow)
        },
    ];
    let names: Vec<String> = [
        "far field + layer 32 cells, sigma_max 0.04",
        "the same behind viscosity + 0.1 over 64 cells",
        "far field + layer 64 cells, sigma_max 0.02",
        "the same with viscosity + 0.1 over its 64 cells",
        "outflow + viscosity + 0.1 over 64 cells only",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for (theta, mach) in [(0.0, 0.0), (0.0, 0.1), (30.0, 0.0), (60.0, 0.0)] {
        let packet = Packet::new(theta, mach);
        let r = pool().install(|| measure(&packet, &cases, NU));
        print(&format!("angle {theta} degrees, Mach {mach}:"), &names, &r);
    }
}
