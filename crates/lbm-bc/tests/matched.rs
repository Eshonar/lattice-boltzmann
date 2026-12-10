//! The matched layer (`docs/spec/boundary.md` section 8): what comes back from it against
//! its thickness, the angle of incidence, the wavelength and the mean flow; edges where two
//! layers overlap; a point source in three dimensions; and whether anything grows.

mod common;

use common::pulse::{Design, Echo, LayerKind, Setup, long_run, measure as pulse};
use common::reflect::{Case, Kind, Packet, db, measure};
use common::{CS, Rng, params, pool};
use lbm_bc::{BoxSim, Condition, Face, Layer, PmlOptions, Prescribed, Profile, Source, SpongeMode};

const NU: f64 = 1e-5;

/// The matched layer with the strength rule of the spec: `sigma_max = PRODUCT / thickness`.
const PRODUCT: f64 = 8.0;

fn plain(thickness: f64, product: f64) -> Case {
    Case::with_layer(Kind::FarField, thickness, product / thickness)
}

/// The largest strength per step of a matched layer in the tables: 0.5, the bound of
/// section 11, or `LBM_BC_SIGMA_CAP` (the spec's 0.2 since 11.8).
fn sigma_cap() -> f64 {
    env_list("LBM_BC_SIGMA_CAP", &[0.5])[0]
}

/// The matched layer. The strength per step cannot exceed [`sigma_cap`]: a thin layer gets
/// less than `product` asks for.
fn matched(thickness: f64, product: f64) -> Case {
    Case {
        pml: Some(base_options()),
        ..Case::with_layer(Kind::FarField, thickness, (product / thickness).min(sigma_cap()))
    }
}

fn spare_tangential(thickness: f64, product: f64) -> Case {
    Case {
        mode: SpongeMode::Normal(0),
        ..plain(thickness, product)
    }
}

fn row(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{:7.1}", db(*v)))
        .collect::<Vec<_>>()
        .join(" ")
}

fn env_list(name: &str, default: &[f64]) -> Vec<f64> {
    match std::env::var(name) {
        Ok(v) => v.split(',').filter_map(|s| s.trim().parse().ok()).collect(),
        Err(_) => default.to_vec(),
    }
}

/// A pulse in the corner of a box whose other two faces carry layers that overlap in the
/// far corner.
fn corner(steps: usize) -> Setup {
    Setup {
        dims: 2,
        interior: [96, 24, 1],
        open_lower: [false; 3],
        mach: [0.0; 3],
        source: [-0.5, -0.5, 0.0],
        width: 6.0,
        amp: 1e-4,
        steps,
        nu: NU,
    }
}

fn design(thickness: usize, product: f64, kind: LayerKind) -> Design {
    let limit = match kind {
        LayerKind::Plain => 1.0,
        LayerKind::Matched(_) => sigma_cap(),
    };
    Design {
        thickness,
        sigma_max: (product / thickness as f64).min(limit),
        kind,
    }
}

/// The matched layer without the fourth-difference filter, the upstream rule and the leak,
/// as every table of section 11 of the report up to 11.5 was measured (the filter is on by
/// default since 11.6, the other two since 11.8).
fn unfiltered() -> PmlOptions {
    PmlOptions {
        hyper_tangential: 0.0,
        inflow_zero: false,
        leak: 0.0,
        ..PmlOptions::default()
    }
}

/// The options of the matched layer in the tables: [`unfiltered`], with the tangential
/// smoothing (`LBM_BC_SMOOTH_T`), the fourth-difference filter (`LBM_BC_HYPER_T`), the leak
/// (`LBM_BC_LEAK`) and the upstream rule (`LBM_BC_INFLOW_ZERO` = 1) from the environment
/// (all default 0) to rerun a table with them.
fn base_options() -> PmlOptions {
    PmlOptions {
        smooth_tangential: env_list("LBM_BC_SMOOTH_T", &[0.0])[0],
        hyper_tangential: env_list("LBM_BC_HYPER_T", &[0.0])[0],
        leak: env_list("LBM_BC_LEAK", &[0.0])[0],
        inflow_zero: env_list("LBM_BC_INFLOW_ZERO", &[0.0])[0] != 0.0,
        ..unfiltered()
    }
}

/// Growth rate per step from the sizes `a` before and `b` after `steps` steps. A run that
/// stopped being finite counts as `+inf`, so that a search for the fastest mode cannot skip it
/// (`NaN` compares false).
fn growth_rate(a: f64, b: f64, steps: usize) -> f64 {
    if b.is_finite() {
        (b / a).ln() / steps as f64
    } else {
        f64::INFINITY
    }
}

fn pml() -> LayerKind {
    LayerKind::Matched(base_options())
}

fn print_echo(name: &str, e: &Echo) {
    println!(
        "  {name:<46} {:7.1} {:7.1} | {}{}",
        db(e.overall),
        db(e.late),
        row(&e.by_angle),
        if e.blew_up { "  NOT FINITE" } else { "" }
    );
}

const ECHO_HEAD: &str = "                                                 overall    late |    0-30   30-60   60-75   75-90 degrees";

#[test]
fn matched_layer_beats_the_plain_layer_at_wide_angles() {
    let setup = corner(520);
    let designs = [
        design(16, 1.25, LayerKind::Plain),
        design(16, PRODUCT, LayerKind::Plain),
        design(16, PRODUCT, pml()),
    ];
    let r = pool().install(|| pulse(&setup, &designs));
    println!(
        "pulse (wavelength about 27 cells) in the corner of 96 x 24 cells, layers of 16 cells \
         on the two far faces: what comes back, in dB relative to the largest incident \
         amplitude (overall, and in the last eighth of the run) and per cell in front of the \
         layer by angle of incidence\n{ECHO_HEAD}"
    );
    print_echo("plain, sigma_max x thickness 1.25", &r[0]);
    print_echo(&format!("plain, sigma_max x thickness {PRODUCT}"), &r[1]);
    print_echo(&format!("matched, sigma_max x thickness {PRODUCT}"), &r[2]);
    println!("  limits: matched below -30 dB overall and 12 dB below both plain layers");
    assert!(r.iter().all(|e| !e.blew_up));
    assert!(db(r[2].overall) < -30.0);
    assert!(db(r[2].overall) < db(r[0].overall.min(r[1].overall)) - 12.0);
}

/// Reflection of plane-wave packets against the thickness of the layer, for the three
/// kinds of layer. `LBM_BC_ANGLES`, `LBM_BC_THICKNESS` and `LBM_BC_PRODUCTS` select a part
/// of the table or other strengths of the matched layer.
#[test]
#[ignore = "long: table of docs/reports/boundary.md"]
fn reflection_against_thickness() {
    let angles = env_list("LBM_BC_ANGLES", &[0.0, 30.0, 60.0, 75.0]);
    let thickness = env_list("LBM_BC_THICKNESS", &[8.0, 16.0, 24.0, 32.0, 48.0, 64.0]);
    let products = env_list("LBM_BC_PRODUCTS", &[PRODUCT]);
    let mut cases = Vec::new();
    for &l in &thickness {
        cases.push(plain(l, 1.25));
        cases.push(spare_tangential(l, 1.25));
        for &p in &products {
            cases.push(matched(l, p));
        }
    }
    let per = 2 + products.len();
    println!(
        "reflection in dB of a packet of wavelength 32 cells, far-field face behind the layer, \
         nu = {NU}; columns: plain and tangential-sparing layer with sigma_max x thickness \
         1.25, matched layer with sigma_max x thickness {products:?}"
    );
    for &theta in &angles {
        let packet = Packet::with(32.0, theta, 0.0, 0.0);
        let r = pool().install(|| measure(&packet, &cases, NU));
        println!("{theta} degrees:");
        for (k, &l) in thickness.iter().enumerate() {
            let v: Vec<f64> = r[k * per..(k + 1) * per]
                .iter()
                .map(|x| x.coefficient)
                .collect();
            println!("  thickness {l:>3}: {}", row(&v));
        }
    }
}

/// The same layer for three wavelengths.
#[test]
#[ignore = "long: table of docs/reports/boundary.md"]
fn reflection_against_wavelength() {
    let thickness = env_list("LBM_BC_THICKNESS", &[16.0, 32.0]);
    let mut cases = Vec::new();
    for &l in &thickness {
        cases.push(plain(l, 1.25));
        cases.push(matched(l, PRODUCT));
    }
    println!(
        "reflection in dB, far-field face behind the layer, nu = {NU}; columns: for each \
         thickness {thickness:?} the plain layer (sigma_max x thickness 1.25) and the matched \
         layer (sigma_max x thickness {PRODUCT})"
    );
    for lambda in [16.0, 32.0, 64.0] {
        for theta in [0.0, 30.0, 60.0] {
            let packet = Packet::with(lambda, theta, 0.0, 0.0);
            let r = pool().install(|| measure(&packet, &cases, NU));
            let v: Vec<f64> = r.iter().map(|x| x.coefficient).collect();
            println!(
                "  wavelength {:5.2}, {theta:>2} degrees: {}",
                packet.lambda,
                row(&v)
            );
        }
    }
}

/// Mean flow through the face (out of the box and into it) and along it.
#[test]
#[ignore = "long: table of docs/reports/boundary.md"]
fn reflection_with_mean_flow() {
    let l = 32.0;
    let without = |f: fn(&mut PmlOptions)| {
        let mut o = base_options();
        f(&mut o);
        Case {
            pml: Some(o),
            ..plain(l, PRODUCT)
        }
    };
    let cases = [
        plain(l, 1.25),
        matched(l, PRODUCT),
        without(|o| o.normal_flow = false),
        without(|o| o.tangential_flow = false),
    ];
    println!(
        "reflection in dB, wavelength 32 cells, layer of 32 cells in front of a far-field \
         face, nu = {NU}; columns: plain layer (sigma_max x thickness 1.25), matched layer \
         (sigma_max x thickness {PRODUCT}), the same without the terms of the flow through \
         the face, the same with integrals that do not move with the flow along the face"
    );
    for (mach, mach_t) in [
        (0.1, 0.0),
        (-0.1, 0.0),
        (0.3, 0.0),
        (-0.3, 0.0),
        (0.0, 0.1),
        (0.0, 0.3),
        (0.0, -0.3),
        (0.2, 0.2),
    ] {
        for theta in [0.0, 30.0, 60.0] {
            let packet = Packet::with(32.0, theta, mach, mach_t);
            let r = pool().install(|| measure(&packet, &cases, NU));
            let v: Vec<f64> = r.iter().map(|x| x.coefficient).collect();
            println!(
                "  Mach {mach:+.1} through, {mach_t:+.1} along, {theta:>2} degrees: {}",
                row(&v)
            );
        }
    }
}

/// Pulse in two dimensions: the edge where two layers overlap, at rest and with a mean flow
/// that crosses the faces at an angle.
#[test]
#[ignore = "long: table of docs/reports/boundary.md"]
fn pulse_where_two_layers_overlap() {
    let no_cross = LayerKind::Matched(PmlOptions {
        corner: false,
        ..base_options()
    });
    let mut designs = Vec::new();
    let mut names = Vec::new();
    for l in [8, 16, 32] {
        designs.push(design(l, 1.25, LayerKind::Plain));
        names.push(format!("thickness {l:>2}, plain"));
        designs.push(design(l, PRODUCT, pml()));
        names.push(format!("thickness {l:>2}, matched"));
        designs.push(design(l, PRODUCT, no_cross));
        names.push(format!(
            "thickness {l:>2}, matched, no term for the overlap"
        ));
    }
    let at_rest = corner(700);
    let moving = |mach: [f64; 3]| Setup {
        interior: [64, 64, 1],
        open_lower: [true, true, false],
        mach,
        source: [40.0, 20.0, 0.0],
        steps: 700,
        ..corner(0)
    };
    for (title, setup) in [
        (
            "at rest, source in the mirror corner of 96 x 24 cells",
            at_rest,
        ),
        (
            "Mach 0.1 along x, 64 x 64 cells with layers on four faces",
            moving([0.1, 0.0, 0.0]),
        ),
        (
            "Mach 0.3 along x, 64 x 64 cells with layers on four faces",
            moving([0.3, 0.0, 0.0]),
        ),
        (
            "Mach 0.3 at 30 degrees to x, 64 x 64 cells with layers on four faces",
            moving([0.26, 0.15, 0.0]),
        ),
    ] {
        let r = pool().install(|| pulse(&setup, &designs));
        println!("pulse of wavelength about 27 cells, {title}:\n{ECHO_HEAD}");
        for (name, e) in names.iter().zip(&r) {
            print_echo(name, e);
        }
    }
}

/// Pulse in three dimensions in the mirror corner of a flat box: every angle up to 80
/// degrees meets the upper z face, and three layers overlap in the far corner.
#[test]
#[ignore = "long: table of docs/reports/boundary.md"]
fn point_source_in_three_dimensions() {
    let setup = Setup {
        dims: 3,
        interior: [40, 40, 10],
        open_lower: [false; 3],
        mach: [0.0; 3],
        source: [-0.5; 3],
        width: 4.0,
        amp: 1e-4,
        // LBM_BC_STEPS_3D runs it longer, to see whether anything grows late. The reference
        // box grows with the steps along every axis: 3000 steps took more than 35 GB.
        steps: env_list("LBM_BC_STEPS_3D", &[260.0])[0] as usize,
        nu: NU,
    };
    let mut designs = Vec::new();
    let mut names = Vec::new();
    // Fixed, whatever LBM_BC_SMOOTH_T and LBM_BC_HYPER_T say (they set the "matched" rows).
    let smoothed = LayerKind::Matched(PmlOptions {
        smooth_tangential: 0.05,
        ..unfiltered()
    });
    for l in [8, 16] {
        designs.push(design(l, 1.25, LayerKind::Plain));
        names.push(format!("thickness {l:>2}, plain"));
        designs.push(design(l, PRODUCT, pml()));
        names.push(format!("thickness {l:>2}, matched"));
        designs.push(design(l, PRODUCT, smoothed));
        names.push(format!(
            "thickness {l:>2}, matched, tangential smoothing 0.05"
        ));
    }
    let r = pool().install(|| pulse(&setup, &designs));
    println!(
        "point source (wavelength about 18 cells) in the mirror corner of 40 x 40 x 10 cells, \
         layers on the three far faces, {} steps:\n{ECHO_HEAD}",
        setup.steps
    );
    for (name, e) in names.iter().zip(&r) {
        print_echo(name, e);
    }
}

/// A box with layers on all four faces and a mean flow that crosses them at an angle: a
/// pulse leaves, and then nothing may grow. `LBM_BC_LONG_STEPS` sets the length.
#[test]
#[ignore = "long: table of docs/reports/boundary.md"]
fn long_run_with_mean_flow() {
    use rayon::prelude::*;
    let steps = env_list("LBM_BC_LONG_STEPS", &[200_000.0])[0] as usize;
    let no_cross = LayerKind::Matched(PmlOptions {
        corner: false,
        ..base_options()
    });
    println!(
        "64 x 64 cells with layers on four faces, pulse of amplitude 1e-4, nu = {NU}: largest          density deviation / largest velocity deviation in the whole box after each {} steps",
        steps / 10
    );
    let at_30 = |mach: f64| [mach * 0.866, mach * 0.5, 0.0];
    let cases = [
        (
            "matched 16 cells, Mach 0.1 at 30 degrees",
            at_30(0.1),
            16,
            pml(),
            PRODUCT,
        ),
        (
            "matched 16 cells, Mach 0.3 at 30 degrees",
            at_30(0.3),
            16,
            pml(),
            PRODUCT,
        ),
        (
            "matched 16 cells, Mach 0.3 along x",
            [0.3, 0.0, 0.0],
            16,
            pml(),
            PRODUCT,
        ),
        (
            "matched 8 cells, Mach 0.3 along x",
            [0.3, 0.0, 0.0],
            8,
            pml(),
            PRODUCT,
        ),
        (
            "matched 32 cells, Mach 0.3 along x",
            [0.3, 0.0, 0.0],
            32,
            pml(),
            PRODUCT,
        ),
        (
            "matched 16 cells, no overlap term, Mach 0.3 along x",
            [0.3, 0.0, 0.0],
            16,
            no_cross,
            PRODUCT,
        ),
        (
            "plain 16 cells, Mach 0.3 at 30 degrees",
            at_30(0.3),
            16,
            LayerKind::Plain,
            1.25,
        ),
    ];
    let results: Vec<Vec<(f64, f64)>> = pool().install(|| {
        cases
            .par_iter()
            .map(|&(_, mach, thickness, kind, product)| {
                let setup = Setup {
                    interior: [64, 64, 1],
                    open_lower: [true, true, false],
                    mach,
                    source: [40.0, 20.0, 0.0],
                    steps,
                    ..corner(0)
                };
                long_run(&setup, &design(thickness, product, kind), 10)
            })
            .collect()
    });
    for ((name, ..), r) in cases.iter().zip(&results) {
        let line: Vec<String> = r
            .iter()
            .map(|(rho, u)| format!("{rho:.0e}/{u:.0e}"))
            .collect();
        println!("  {name:<52} {}", line.join(" "));
    }
}

/// Growth rate per step of single Fourier modes in a periodic box that is a layer of
/// constant strength everywhere: the worst mode of each case. The rate is the logarithm of
/// the ratio of the size of the disturbance (root of the sum of `drho^2 / 3 + du^2` over
/// the cells) at the end and at the start, divided by the number of steps. In a box
/// without layer the measure reads within 2e-4 of zero for all modes; a mode that a layer
/// damps to rounding reads about -0.015.
#[test]
#[ignore = "long: table of docs/reports/boundary.md"]
fn growth_of_single_modes_in_a_uniform_layer() {
    use rayon::prelude::*;
    use std::f64::consts::PI;
    let n = 16usize;
    let steps = 1200usize;
    let worst = |sigma: f64, mach: f64, mach_t: f64, options: Option<PmlOptions>| {
        let u0 = [mach * CS, mach_t * CS, 0.0];
        let modes: Vec<(usize, usize)> = (0..=n / 2)
            .flat_map(|mx| (0..=n / 2).map(move |my| (mx, my)))
            .collect();
        let rates: Vec<(f64, usize, usize)> = modes
            .par_iter()
            .map(|&(mx, my)| {
                let cond: [Condition; 6] = std::array::from_fn(|_| Condition::Periodic);
                let mut sim = BoxSim::new([n, n, 1], cond, params(NU)).expect("box");
                sim.set_parallel(false);
                let (kx, ky) = (
                    2.0 * PI * mx as f64 / n as f64,
                    2.0 * PI * my as f64 / n as f64,
                );
                sim.set_equilibrium(|x, y, _| {
                    let ph = kx * x as f64 + ky * y as f64;
                    (
                        1.0 + 1e-8 * (ph + 0.3).cos(),
                        [
                            u0[0] + 1e-8 * (ph + 1.1).cos(),
                            u0[1] + 1e-8 * (ph + 2.3).cos(),
                            0.0,
                        ],
                    )
                });
                let layer =
                    Layer::new(Face::Xmax, 4.0 * n as f64, sigma).with_profile(Profile::Power(0.0));
                let target = Source::constant(Prescribed::state(0.0, u0));
                match options {
                    Some(o) => sim.set_pml(&[layer], target, o).expect("layer"),
                    None if sigma > 0.0 => sim
                        .set_sponge(&[layer], target, SpongeMode::Both)
                        .expect("layer"),
                    None => {}
                }
                let size = |sim: &BoxSim| {
                    sim.macroscopic()
                        .iter()
                        .map(|m| {
                            m[0] * m[0] / 3.0 + (m[1] - u0[0]).powi(2) + (m[2] - u0[1]).powi(2)
                        })
                        .sum::<f64>()
                        .sqrt()
                };
                let a = size(&sim);
                sim.run(steps);
                let b = size(&sim);
                (growth_rate(a, b, steps), mx, my)
            })
            .collect();
        rates.into_iter().fold(
            (f64::NEG_INFINITY, 0, 0),
            |w, r| if r.0 > w.0 { r } else { w },
        )
    };
    let options = |f: fn(&mut PmlOptions)| {
        let mut o = unfiltered();
        f(&mut o);
        Some(o)
    };
    println!(
        "growth rate per step of the fastest-growing Fourier mode (mx, my) of a {n} x {n}          periodic box that is a layer of constant strength sigma, nu = {NU}, over {steps} steps"
    );
    println!(
        "  {:<26} {:>22} {:>22} {:>22} {:>22} {:>22}",
        "",
        "plain layer",
        "matched, no smoothing",
        "no normal-flow term",
        "integrals at rest",
        "matched"
    );
    for (mach, mach_t) in [
        (0.0, 0.0),
        (0.1, 0.0),
        (0.3, 0.0),
        (-0.3, 0.0),
        (0.0, 0.3),
        (0.2, 0.2),
    ] {
        let none = pool().install(|| worst(0.0, mach, mach_t, None));
        println!(
            "  Mach {mach:+.1} through, {mach_t:+.1} along; without layer {:+.5} at ({}, {})",
            none.0, none.1, none.2
        );
        for sigma in env_list("LBM_BC_SIGMA", &[0.05, 0.2, 0.5]) {
            let cells: Vec<String> = pool().install(|| {
                [
                    worst(sigma, mach, mach_t, None),
                    worst(sigma, mach, mach_t, options(|o| o.smooth = 0.0)),
                    worst(sigma, mach, mach_t, options(|o| o.normal_flow = false)),
                    worst(sigma, mach, mach_t, options(|o| o.tangential_flow = false)),
                    worst(sigma, mach, mach_t, Some(unfiltered())),
                ]
                .iter()
                .map(|(r, mx, my)| format!("{r:+.5} at ({mx}, {my})"))
                .collect()
            });
            println!(
                "    sigma {sigma:<19} {:>22} {:>22} {:>22} {:>22} {:>22}",
                cells[0], cells[1], cells[2], cells[3], cells[4]
            );
        }
    }
}

/// The local operator of the matched layer in three dimensions: a periodic box that is a
/// layer of constant strength on one, two or three axes at once (a face, an edge and a corner
/// of a real box), and the fastest-growing Fourier mode. Without a tangential filter a face
/// layer already grows or stops being finite (section 11.4 of the report).
#[test]
#[ignore = "long: table of docs/reports/boundary.md (about 10 minutes with the defaults)"]
fn growth_of_single_modes_where_layers_overlap() {
    use rayon::prelude::*;
    use std::f64::consts::PI;
    let n = env_list("LBM_BC_N", &[12.0])[0] as usize;
    let steps = 600usize;
    let worst = |sigma: f64, axes: usize, options: PmlOptions| {
        let modes: Vec<[usize; 3]> = (0..=n / 2)
            .flat_map(|mx| (0..=n / 2).flat_map(move |my| (0..=n / 2).map(move |mz| [mx, my, mz])))
            .collect();
        let rates: Vec<(f64, [usize; 3])> = modes
            .par_iter()
            .map(|&m| {
                let cond: [Condition; 6] = std::array::from_fn(|_| Condition::Periodic);
                let mut sim = BoxSim::new([n, n, n], cond, params(NU)).expect("box");
                sim.set_parallel(false);
                let k = m.map(|v| 2.0 * PI * v as f64 / n as f64);
                sim.set_equilibrium(|x, y, z| {
                    let ph = k[0] * x as f64 + k[1] * y as f64 + k[2] * z as f64;
                    (
                        1.0 + 1e-8 * (ph + 0.3).cos(),
                        [
                            1e-8 * (ph + 1.1).cos(),
                            1e-8 * (ph + 2.3).cos(),
                            1e-8 * (ph + 0.7).cos(),
                        ],
                    )
                });
                let layers: Vec<Layer> = [Face::Xmax, Face::Ymax, Face::Zmax][..axes]
                    .iter()
                    .map(|&f| {
                        Layer::new(f, 4.0 * n as f64, sigma).with_profile(Profile::Power(0.0))
                    })
                    .collect();
                let target = Source::constant(Prescribed::state(0.0, [0.0; 3]));
                sim.set_pml(&layers, target, options).expect("layer");
                let size = |sim: &BoxSim| {
                    sim.macroscopic()
                        .iter()
                        .map(|m| m[0] * m[0] / 3.0 + m[1] * m[1] + m[2] * m[2] + m[3] * m[3])
                        .sum::<f64>()
                        .sqrt()
                };
                let a = size(&sim);
                sim.run(steps);
                let b = size(&sim);
                (growth_rate(a, b, steps), m)
            })
            .collect();
        let pick = |flat: bool| {
            rates.iter().filter(|r| !flat || r.1[2] == 0).fold(
                (f64::NEG_INFINITY, [0; 3]),
                |w, r| if r.0 > w.0 { *r } else { w },
            )
        };
        (pick(false), pick(true))
    };
    let tangential = |s: f64| PmlOptions {
        smooth_tangential: s,
        ..unfiltered()
    };
    let all: Vec<(String, PmlOptions)> = vec![
        ("matched".into(), unfiltered()),
        (
            "no overlap term".into(),
            PmlOptions {
                corner: false,
                ..unfiltered()
            },
        ),
        (
            "double integrals".into(),
            PmlOptions {
                double: true,
                ..unfiltered()
            },
        ),
        ("tangential smoothing 0.05".into(), tangential(0.05)),
        ("tangential smoothing 0.1".into(), tangential(0.1)),
        ("tangential smoothing 0.2".into(), tangential(0.2)),
        (
            "tangential smoothing 0.05, double integrals".into(),
            PmlOptions {
                double: true,
                ..tangential(0.05)
            },
        ),
        (
            "tangential smoothing 0.05, no overlap term".into(),
            PmlOptions {
                corner: false,
                ..tangential(0.05)
            },
        ),
        ("tangential smoothing 0.01".into(), tangential(0.01)),
        ("tangential smoothing 0.02".into(), tangential(0.02)),
        (
            "fourth difference 0.0125".into(),
            PmlOptions {
                hyper_tangential: 0.0125,
                ..unfiltered()
            },
        ),
        (
            "fourth difference 0.03".into(),
            PmlOptions {
                hyper_tangential: 0.03,
                ..unfiltered()
            },
        ),
        (
            "fourth difference 0.06".into(),
            PmlOptions {
                hyper_tangential: 0.06,
                ..unfiltered()
            },
        ),
    ];
    // LBM_BC_VARIANTS: indices into the list above.
    let pick: Vec<usize> = env_list("LBM_BC_VARIANTS", &[0.0, 1.0, 2.0])
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let variants: Vec<(String, PmlOptions)> = pick.iter().map(|&i| all[i].clone()).collect();
    let axes_list: Vec<usize> = env_list("LBM_BC_AXES", &[1.0, 2.0, 3.0])
        .into_iter()
        .map(|v| v as usize)
        .collect();
    println!(
        "growth rate per step of the fastest-growing Fourier mode (mx, my, mz) of a {n}^3 periodic box \
         that is a layer of constant strength sigma on 1, 2 or 3 axes, at rest, nu = {NU}, over {steps} steps;          in brackets the fastest among the modes with mz = 0 (those of two dimensions)"
    );
    for sigma in env_list("LBM_BC_SIGMA", &[0.05, 0.2]) {
        for &axes in &axes_list {
            let cells: Vec<String> = pool().install(|| {
                variants
                    .iter()
                    .map(|(name, o)| {
                        let ((r, m), (r2, m2)) = worst(sigma, axes, *o);
                        format!("{name} {r:+.5} at {m:?} ({r2:+.5} at {m2:?})")
                    })
                    .collect()
            });
            println!("  sigma {sigma:<5} axes {axes}: {}", cells.join(";  "));
        }
    }
}

/// The diagnosis of section 11.4 of the report: the frequency of a sound wave of the lattice
/// with wave vector (0, k_y, k_z) against the eigenvalue c_s sqrt(sin^2 k_y + sin^2 k_z) of the
/// central differences of the tangential terms of an x layer. It tested the guess that the
/// layer grows where the second is larger: it is smaller for every mode, so the guess was wrong.
#[test]
#[ignore = "diagnosis for docs/reports/boundary.md (seconds)"]
fn lattice_sound_against_central_differences() {
    use std::f64::consts::PI;
    let n = 12usize;
    let steps = 24usize;
    println!(
        "sound wave (0, my, mz) of a {n}^3 periodic box, nu = {NU}: frequency per step of the lattice, \
         c_s |k|, c_s sqrt(sin^2 k_y + sin^2 k_z), and the ratio of the last to the first"
    );
    for m in [
        [0, 1, 0],
        [0, 2, 0],
        [0, 3, 0],
        [0, 4, 0],
        [0, 5, 0],
        [0, 1, 1],
        [0, 2, 2],
        [0, 3, 3],
        [0, 4, 4],
        [0, 3, 2],
        [0, 4, 2],
        [0, 5, 3],
        [0, 4, 5],
        [0, 5, 5],
    ] {
        let k = [
            0.0,
            2.0 * PI * m[1] as f64 / n as f64,
            2.0 * PI * m[2] as f64 / n as f64,
        ];
        let kn = (k[1] * k[1] + k[2] * k[2]).sqrt();
        let dir = [0.0, k[1] / kn, k[2] / kn];
        let cond: [Condition; 6] = std::array::from_fn(|_| Condition::Periodic);
        let mut sim = BoxSim::new([n, n, n], cond, params(NU)).expect("box");
        sim.set_parallel(false);
        let amp = 1e-8;
        sim.set_equilibrium(|x, y, z| {
            let ph = k[1] * y as f64 + k[2] * z as f64;
            let _ = x;
            let r = amp * ph.cos();
            (1.0 + r, [0.0, CS * r * dir[1], CS * r * dir[2]])
        });
        // Complex amplitude of the forward invariant c_s rho' + u . k_hat.
        let amplitude = |sim: &BoxSim| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, mac) in sim.macroscopic().iter().enumerate() {
                let (y, z) = ((i / n) % n, i / (n * n));
                let ph = k[1] * y as f64 + k[2] * z as f64;
                let q = CS * mac[0] + mac[2] * dir[1] + mac[3] * dir[2];
                re += q * ph.cos();
                im -= q * ph.sin();
            }
            (re, im)
        };
        let a0 = amplitude(&sim);
        sim.run(steps);
        let a1 = amplitude(&sim);
        // Phase of a1 / a0, unwrapped with the expected advance c_s |k| per step.
        let ratio_re = a1.0 * a0.0 + a1.1 * a0.1;
        let ratio_im = a1.1 * a0.0 - a1.0 * a0.1;
        let mut phase = -ratio_im.atan2(ratio_re);
        let guess = CS * kn * steps as f64;
        while phase < guess - PI {
            phase += 2.0 * PI;
        }
        while phase > guess + PI {
            phase -= 2.0 * PI;
        }
        let omega = phase / steps as f64;
        let decay =
            ((ratio_re * ratio_re + ratio_im * ratio_im).sqrt() / (a0.0 * a0.0 + a0.1 * a0.1)).ln()
                / steps as f64;
        let central = CS * (k[1].sin().powi(2) + k[2].sin().powi(2)).sqrt();
        println!(
            "  {m:?}: lattice {omega:.4} (decay {decay:+.4}), c_s|k| {:.4}, central {central:.4}, central / lattice {:.3}",
            CS * kn,
            central / omega
        );
    }
}

/// The growth rate of chosen modes (0, my, mz) of a periodic box that is a layer of constant
/// strength on the x axis: modes with my = mz, whose central-difference gradient is parallel
/// to the wave vector, against modes with my != mz.
#[test]
#[ignore = "diagnosis for docs/reports/boundary.md (seconds)"]
fn growth_of_chosen_modes_of_a_face_layer() {
    let n = 12usize;
    let steps = 600usize;
    let modes = [
        [0, 1, 1],
        [0, 2, 2],
        [0, 3, 3],
        [0, 4, 4],
        [0, 5, 5],
        [0, 6, 6],
        [0, 1, 0],
        [0, 3, 0],
        [0, 6, 0],
        [0, 2, 1],
        [0, 3, 1],
        [0, 4, 2],
        [0, 5, 3],
        [0, 4, 5],
        [0, 6, 3],
        [0, 5, 1],
    ];
    println!(
        "growth rate per step of single modes, {n}^3 box that is an x layer of constant strength, nu = {NU}, {steps} steps"
    );
    for sigma in [0.05, 0.2] {
        for (name, options) in [
            ("matched", base_options()),
            (
                "smoothed 0.05",
                PmlOptions {
                    smooth_tangential: 0.05,
                    ..unfiltered()
                },
            ),
        ] {
            let rates: Vec<String> = pool().install(|| {
                use rayon::prelude::*;
                modes
                    .par_iter()
                    .map(|m| {
                        let rate = face_layer_mode_rate(n, sigma, *m, options, steps);
                        format!("{m:?} {rate:+.4}")
                    })
                    .collect()
            });
            println!("  sigma {sigma} {name}: {}", rates.join(", "));
        }
    }
}

/// Growth rate per step over `steps` steps of the Fourier mode `m` of an `n`^3 periodic box at
/// rest that is an x layer of constant strength `sigma`.
fn face_layer_mode_rate(
    n: usize,
    sigma: f64,
    m: [usize; 3],
    options: PmlOptions,
    steps: usize,
) -> f64 {
    use std::f64::consts::PI;
    let cond: [Condition; 6] = std::array::from_fn(|_| Condition::Periodic);
    let mut sim = BoxSim::new([n, n, n], cond, params(NU)).expect("box");
    sim.set_parallel(false);
    let k = m.map(|v| 2.0 * PI * v as f64 / n as f64);
    sim.set_equilibrium(|x, y, z| {
        let ph = k[0] * x as f64 + k[1] * y as f64 + k[2] * z as f64;
        (
            1.0 + 1e-8 * (ph + 0.3).cos(),
            [
                1e-8 * (ph + 1.1).cos(),
                1e-8 * (ph + 2.3).cos(),
                1e-8 * (ph + 0.7).cos(),
            ],
        )
    });
    let layer = Layer::new(Face::Xmax, 4.0 * n as f64, sigma).with_profile(Profile::Power(0.0));
    sim.set_pml(
        &[layer],
        Source::constant(Prescribed::state(0.0, [0.0; 3])),
        options,
    )
    .expect("layer");
    let size = |sim: &BoxSim| {
        sim.macroscopic()
            .iter()
            .map(|m| m[0] * m[0] / 3.0 + m[1] * m[1] + m[2] * m[2] + m[3] * m[3])
            .sum::<f64>()
            .sqrt()
    };
    let a = size(&sim);
    sim.run(steps);
    let b = size(&sim);
    growth_rate(a, b, steps)
}

/// The oblique mode (0, 6, 3) of a face layer (section 11.4 of the report) stops being finite
/// without a tangential filter; the fourth-difference filter 0.0125 (section 11.6) damps it.
#[test]
fn fourth_difference_filter_damps_an_oblique_mode_of_a_face_layer() {
    let filtered = PmlOptions {
        hyper_tangential: 0.0125,
        ..unfiltered()
    };
    assert_eq!(
        PmlOptions::default().hyper_tangential,
        0.0125,
        "the filter is on by default"
    );
    let plain = face_layer_mode_rate(12, 0.2, [0, 6, 3], unfiltered(), 600);
    let rate = face_layer_mode_rate(12, 0.2, [0, 6, 3], filtered, 600);
    assert!(
        rate < -1e-3,
        "with the filter the mode grows at {rate:+.5} per step (without: {plain:+.5})"
    );
}

/// A long run of the local operator in three dimensions: a 12^3 periodic box that is a layer
/// of constant strength on 1, 2 or 3 axes, with white noise of 1e-8 on every cell (all modes
/// at once) and a mean flow, for `LBM_BC_LONG_STEPS_3D` steps (default 20000). Prints the
/// size of the disturbance against the start, as a power of ten, every tenth of the run.
#[test]
#[ignore = "long: table of docs/reports/boundary.md (minutes)"]
fn long_run_of_layers_in_three_dimensions() {
    use rayon::prelude::*;
    let n = 12usize;
    let steps = env_list("LBM_BC_LONG_STEPS_3D", &[20_000.0])[0] as usize;
    let mut rng = Rng::new(7);
    let noise: Vec<[f64; 4]> = (0..n * n * n)
        .map(|_| std::array::from_fn(|_| 1e-8 * rng.uniform()))
        .collect();
    let variants = [
        ("matched", unfiltered()),
        (
            "fourth difference 0.0125",
            PmlOptions {
                hyper_tangential: 0.0125,
                ..unfiltered()
            },
        ),
        (
            "tangential smoothing 0.05",
            PmlOptions {
                smooth_tangential: 0.05,
                ..unfiltered()
            },
        ),
    ];
    let flows = [
        ("at rest", [0.0, 0.0, 0.0]),
        ("Mach 0.3 along x", [0.3 * CS, 0.0, 0.0]),
        ("Mach 0.3 along y", [0.0, 0.3 * CS, 0.0]),
    ];
    let mut cases = Vec::new();
    for (fi, _) in flows.iter().enumerate() {
        for sigma in [0.05, 0.2] {
            for axes in 1..=3usize {
                for (vi, _) in variants.iter().enumerate() {
                    cases.push((fi, sigma, axes, vi));
                }
            }
        }
    }
    let results: Vec<Vec<f64>> = pool().install(|| {
        cases
            .par_iter()
            .map(|&(fi, sigma, axes, vi)| {
                let u0 = flows[fi].1;
                let cond: [Condition; 6] = std::array::from_fn(|_| Condition::Periodic);
                let mut sim = BoxSim::new([n, n, n], cond, params(NU)).expect("box");
                sim.set_parallel(false);
                sim.set_equilibrium(|x, y, z| {
                    let e = noise[x + n * (y + n * z)];
                    (1.0 + e[0], [u0[0] + e[1], u0[1] + e[2], u0[2] + e[3]])
                });
                let layers: Vec<Layer> = [Face::Xmax, Face::Ymax, Face::Zmax][..axes]
                    .iter()
                    .map(|&f| {
                        Layer::new(f, 4.0 * n as f64, sigma).with_profile(Profile::Power(0.0))
                    })
                    .collect();
                let target = Source::constant(Prescribed::state(0.0, u0));
                sim.set_pml(&layers, target, variants[vi].1).expect("layer");
                let size = |sim: &BoxSim| {
                    sim.macroscopic()
                        .iter()
                        .map(|m| {
                            m[0] * m[0] / 3.0
                                + (m[1] - u0[0]).powi(2)
                                + (m[2] - u0[1]).powi(2)
                                + (m[3] - u0[2]).powi(2)
                        })
                        .sum::<f64>()
                        .sqrt()
                };
                let a = size(&sim);
                (0..10)
                    .map(|_| {
                        sim.run(steps / 10);
                        let b = size(&sim);
                        if b.is_finite() {
                            (b / a).log10()
                        } else {
                            f64::INFINITY
                        }
                    })
                    .collect()
            })
            .collect()
    });
    println!(
        "{n}^3 periodic box that is a layer of constant strength on 1, 2 or 3 axes, white noise          1e-8, nu = {NU}: log10 of the size of the disturbance against the start after each {}          steps (inf: not finite)",
        steps / 10
    );
    for (&(fi, sigma, axes, vi), r) in cases.iter().zip(&results) {
        let line: Vec<String> = r.iter().map(|v| format!("{v:+6.1}")).collect();
        println!(
            "  {:<17} sigma {sigma:<4} axes {axes}  {:<26} {}",
            flows[fi].0,
            variants[vi].0,
            line.join(" ")
        );
    }
}
