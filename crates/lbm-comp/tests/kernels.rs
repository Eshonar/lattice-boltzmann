//! The C++ kernels of the model (`lbm_kernels::comp`, spec section 13) against this crate:
//! the collision of single cells and whole periodic boxes must give the same bits, on the CPU
//! with any number of threads and on the GPU, with two F buffers and in the AA pattern. With
//! fixed-point slots the CPU and the GPU must agree bit for bit with each other. Cells of the
//! wall mask are skipped, and an empty mask changes nothing.
//!
//! `cargo test -p lbm-comp --release --test kernels -- --ignored throughput` measures the
//! speed of the kernels.

mod support;

use lbm_comp::{
    CellExtras, CompParams, CompSim, DefectScheme, EnergyScheme, EnergySource, Force, ForceStep,
    M_LEN, ViscLaw, collide_at,
};
use lbm_core::{PATCH_CELLS, Q};
use lbm_kernels::comp::{
    self, CompExtras, CompLayout, CompLevel, ENERGY_NONE, GpuCompLevel, collide_cell_at,
};
use lbm_kernels::{Storage, UniformBox};
use lbm_ref::{Gradients, Lattice, Params};
use support::{
    Rng, box_origins, force_cases, force_step, gpu_available, kernel_params, kernel_params_force,
    random_centre,
};

/// One test case: parameters, body force, gradients on or off, initial state, steps.
struct Case {
    name: &'static str,
    par: CompParams,
    force: ForceStep,
    use_grad: bool,
    /// Velocity amplitude and mean temperature of the initial state.
    speed: f64,
    theta0: f64,
    steps: usize,
}

fn cases() -> Vec<Case> {
    let air = CompParams::air(1e-3, 0.6);
    let mut out = vec![Case {
        name: "air (defaults of the proposal)",
        par: air,
        force: ForceStep::NONE,
        use_grad: true,
        speed: 0.25,
        theta0: 1.0,
        steps: 12,
    }];
    // gamma - 1 = 1/3: another rational exponent of rho_pow (gamma must stay below 5/3, where
    // the bulk factor g_b vanishes)
    let mut p = air;
    p.gamma = 4.0 / 3.0;
    p.visc = ViscLaw::Sutherland {
        theta_ref: 1.0,
        s: 0.4,
    };
    p.defect = DefectScheme::Central;
    p.cubic_fd = false;
    p.sensor.ducros = false;
    out.push(Case {
        name: "gamma 4/3, Sutherland, central defect without the cubic part, body force",
        par: p,
        force: ForceStep::uniform([2e-5, -1e-5, 5e-6], [2e-5, -1e-5, 5e-6]),
        use_grad: true,
        speed: 0.2,
        theta0: 1.0,
        steps: 12,
    });
    out.push(Case {
        name: "fast flow: upwind weight of the characteristic defect",
        par: air,
        force: ForceStep::NONE,
        use_grad: true,
        speed: 0.45,
        theta0: 0.7,
        steps: 8,
    });
    let mut p = air;
    p.energy = EnergyScheme::Entropy;
    p.defect = DefectScheme::Upwind;
    p.base.omega2 = Some(1.2);
    p.heat_sources = false;
    p.clip = false;
    p.second_order_departure = false;
    p.sigma_schedule = None;
    out.push(Case {
        name: "entropy scheme, upwind defect, omega2 given, no clip, no heat",
        par: p,
        force: ForceStep::NONE,
        use_grad: true,
        speed: 0.2,
        theta0: 1.0,
        steps: 12,
    });
    out.push(Case {
        name: "isothermal operator",
        par: CompParams::isothermal(Params::new(1e-3, 0.6)),
        force: ForceStep::uniform([1e-5, 0.0, 0.0], [1e-5, 0.0, 0.0]),
        use_grad: true,
        speed: 0.1,
        theta0: 1.0,
        steps: 12,
    });
    let mut p = air;
    p.visc = ViscLaw::Kinematic;
    out.push(Case {
        name: "air without gradients",
        par: p,
        force: ForceStep::NONE,
        use_grad: false,
        speed: 0.15,
        theta0: 1.0,
        steps: 12,
    });
    // force.md F-T2: a position field and a rotating frame whose rate changes (the box is
    // periodic, so the field jumps across the wrap: no matter for the comparison)
    for (name, k) in [("air, position field", 3), ("air, rotating frame", 4)] {
        let (_, now, prev) = force_cases()[k];
        out.push(Case {
            name,
            par: air,
            force: force_step(&now, &prev, 0),
            use_grad: true,
            speed: 0.2,
            theta0: 1.0,
            steps: 12,
        });
    }
    out
}

/// A smooth periodic state with a compression strong enough for the sensor.
fn initial_state(n: [usize; 3], speed: f64, theta0: f64) -> impl Fn(usize, usize, usize) -> (f64, [f64; 3], f64) + Sync {
    let tau = std::f64::consts::TAU;
    move |x, y, z| {
        let (sx, sy, sz) = (
            tau * x as f64 / n[0] as f64,
            tau * y as f64 / n[1] as f64,
            tau * z as f64 / n[2] as f64,
        );
        let rho = 1.0 + 0.05 * (sx + 0.3).sin() + 0.03 * sy.cos();
        let u = [
            speed * sx.sin() + 0.02 * sz.cos(),
            0.2 * speed * (sy + sx).sin(),
            0.16 * speed * (sz + sy).cos(),
        ];
        let theta = theta0 * (1.0 + 0.15 * (sx - sy).cos() + 0.05 * sz.sin());
        (rho, u, theta)
    }
}

/// Patches of the test box: 12 x 8 x 8 cells.
const NP: [usize; 3] = [3, 2, 2];

const LAYOUTS: [CompLayout; 2] = [CompLayout::TwoBuffers, CompLayout::Aa];

/// The kernel level with the populations and entropy variables of `sim`, in `storage`.
fn level_from(sim: &CompSim, storage: Storage, layout: CompLayout) -> (CompLevel, UniformBox) {
    let (mut level, ub) = CompLevel::periodic_box(NP, storage, layout, true).expect("box");
    // the patch origins the body force reads with LBM_FORCE_FIELD (force.md 2.4)
    level
        .set_origin(Some(box_origins(ub.n_patches(), |p| ub.position(p, 0))))
        .expect("origins");
    let n = sim.dims();
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let i = sim.index(x, y, z);
                let (p, c) = ub.locate([x, y, z]);
                level.set_df(p, c, &sim.populations()[i]);
                level.a_mut()[p * PATCH_CELLS + c] = sim.entropy()[i];
                level.e_mut()[p * PATCH_CELLS + c] = sim.stored_energy()[i];
            }
        }
    }
    (level, ub)
}

/// Mismatches of populations, entropy variables and energies between `sim` (after a step) and
/// a kernel level, and the first one.
fn mismatches(sim: &CompSim, level: &CompLevel, ub: &UniformBox) -> ([usize; 3], Option<String>) {
    let n = sim.dims();
    let mut count = [0usize; 3];
    let mut first = None;
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let i = sim.index(x, y, z);
                let (p, c) = ub.locate([x, y, z]);
                let kf = level.df(p, c);
                let rf = &sim.populations()[i];
                let bad_f = (0..Q).filter(|&q| kf[q].to_bits() != rf[q].to_bits()).count();
                let (ka, ra) = (level.a()[p * PATCH_CELLS + c], sim.entropy()[i]);
                let (ke, re) = (level.e()[p * PATCH_CELLS + c], sim.stored_energy()[i]);
                count[0] += bad_f;
                count[1] += usize::from(ka.to_bits() != ra.to_bits());
                count[2] += usize::from(ke != re);
                if first.is_none() && (bad_f > 0 || ka.to_bits() != ra.to_bits() || ke != re) {
                    let q = (0..Q).find(|&q| kf[q].to_bits() != rf[q].to_bits());
                    first = Some(format!(
                        "cell ({x}, {y}, {z}): f[{q:?}] kernel {:?} ref {:?}; A {ka:e} vs {ra:e}; E {ke} vs {re}",
                        q.map(|q| kf[q]),
                        q.map(|q| rf[q])
                    ));
                }
            }
        }
    }
    (count, first)
}

/// Mismatching stored values between `sim.macroscopic()` and the kernel's M.
fn macro_mismatches(sim: &CompSim, level: &CompLevel, ub: &UniformBox) -> usize {
    let mac = sim.macroscopic();
    let n = sim.dims();
    let mut bad = 0;
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let (p, c) = ub.locate([x, y, z]);
                let k = level.macro_at(p, c);
                let r = &mac[sim.index(x, y, z)];
                bad += (0..M_LEN).filter(|&j| k[j].to_bits() != r[j].to_bits()).count();
            }
        }
    }
    bad
}

#[test]
fn single_cells_are_bit_identical_to_the_reference() {
    let lat = Lattice::<f64>::new();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let forces = force_cases();
    let mut cells = 0;
    let mut differing = 0;
    for case in cases() {
        let par = case.par;
        for k in 0..400 {
            let rho = 1.0 + 0.1 * rng.next();
            let u = [0.2 * rng.next(), 0.2 * rng.next(), 0.2 * rng.next()];
            let theta = if par.gamma == 1.0 { 1.0 } else { 1.0 + 0.3 * rng.next() };
            let mut df = lbm_comp::equilibrium(&lat, rho, &u, theta);
            for v in df.iter_mut() {
                *v += 1e-3 * rng.next();
            }
            let ex = CellExtras {
                theta,
                nu: lbm_comp::kinematic_viscosity(&par, rho, theta),
                source: if k % 3 == 0 {
                    [0.0; 3]
                } else {
                    [1e-3 * rng.next(), 1e-3 * rng.next(), 1e-3 * rng.next()]
                },
                zeta_a: if k % 4 == 0 { 0.0 } else { 0.01 * (1.0 + rng.next()) },
                sigma: 0.5 + 0.5 * rng.next().abs(),
            };
            let mut g = Gradients::<f64>::zero();
            for a in 0..3 {
                for v in g.u[a].iter_mut() {
                    *v = 0.01 * rng.next();
                }
                g.rho[a] = 0.01 * rng.next();
            }
            let with_grad = k % 5 != 0;
            // every kind of force, at levels 0 to 2, at a cell centre (force.md F-T2)
            let (fname, now, prev) = &forces[k % forces.len()];
            let force = force_step(now, prev, k % 3);
            let x = random_centre(&mut rng);
            let r = collide_at(&lat, &df, &ex, with_grad.then_some(&g), &force, x, &par);
            let kp = kernel_params_force(&par, force, true, Storage::Fp64);
            let kex = CompExtras {
                theta: ex.theta,
                nu: ex.nu,
                source: ex.source,
                zeta_a: ex.zeta_a,
                sigma: ex.sigma,
            };
            let grad = with_grad.then_some((&g.u, &g.rho));
            let (kf, info) = collide_cell_at(&kp, &df, &kex, grad, &x).expect("kernel");
            let same = (0..Q).all(|q| kf[q].to_bits() == r.f[q].to_bits())
                && info.drho.to_bits() == r.drho.to_bits()
                && (0..3).all(|a| info.u[a].to_bits() == r.u[a].to_bits())
                && info.omega1.to_bits() == r.omega1.to_bits()
                && info.omega2.to_bits() == r.omega2.to_bits()
                && info.nu_t.to_bits() == r.nu_t.to_bits()
                && info.zeta.to_bits() == r.zeta.to_bits()
                && info.work.to_bits() == r.work.to_bits()
                && info.work_e == r.work_e;
            if !same && differing < 3 {
                println!("  {} ({fname}): cell {k} differs: {kf:?} vs {:?}, {info:?}", case.name, r.f);
            }
            cells += 1;
            differing += usize::from(!same);
        }
    }
    println!("single cells: {differing} of {cells} differ from lbm_comp::collide (must be 0)");
    assert_eq!(differing, 0);
}

#[test]
fn boxes_are_bit_identical_to_the_reference_on_cpu_and_gpu() {
    let gpu = gpu_available();
    for case in cases() {
        for layout in LAYOUTS {
            let n = NP.map(|p| p * 4);
            let mut sim = CompSim::new(n[0], n[1], n[2], case.par);
            sim.set_force(case.force);
            sim.set_gradient_enabled(case.use_grad);
            sim.set_state(initial_state(n, case.speed, case.theta0));
            let kp = kernel_params_force(&case.par, case.force, case.use_grad, Storage::Fp64);
            let (mut one, ub) = level_from(&sim, Storage::Fp64, layout);
            // an empty wall mask must change nothing: on the 4-thread CPU level and the GPU
            let mut four = one.clone();
            four.set_wall_mask(Some(vec![0; one.n_patches()])).expect("mask");
            let mut dev = if gpu {
                let mut d = GpuCompLevel::new(0, one.n_patches(), layout).expect("GPU level");
                d.upload_from(&four).expect("upload");
                Some((d, one.clone()))
            } else {
                None
            };
            let (mut psi_cells, mut energy_cells) = (0usize, 0usize);
            for step in 0..case.steps {
                sim.step();
                one.step(&kp, 1).expect("CPU step");
                four.step(&kp, 4).expect("CPU step, 4 threads");
                psi_cells += sim.diagnostics().iter().filter(|d| d.psi > 0.0).count();
                let (c1, first1) = mismatches(&sim, &one, &ub);
                let (c4, _) = mismatches(&sim, &four, &ub);
                let mut cg = [0usize; 3];
                if let Some((d, host)) = dev.as_mut() {
                    d.step(&kp, 1).expect("GPU step");
                    d.download_into(host).expect("download");
                    assert_eq!(host.odd(), one.odd(), "parity after the GPU step");
                    cg = mismatches(&sim, host, &ub).0;
                }
                assert!(
                    c1 == [0; 3] && c4 == [0; 3] && cg == [0; 3],
                    "{} ({layout:?}): step {step}: mismatching (f, A, E): CPU {c1:?}, CPU 4 threads {c4:?}, GPU {cg:?}; first: {}",
                    case.name,
                    first1.unwrap_or_default()
                );
                // the state between steps as the next macroscopic pass reads it
                one.macro_pass(&kp, 1, false).expect("macro");
                assert_eq!(
                    macro_mismatches(&sim, &one, &ub),
                    0,
                    "{} ({layout:?}): step {step}: M",
                    case.name
                );
                energy_cells += sim
                    .energy_sources()
                    .iter()
                    .filter(|s| **s == EnergySource::Energy)
                    .count();
            }
            let valid_e = one.e().iter().filter(|&&e| e != ENERGY_NONE).count();
            println!(
                "{} ({layout:?}): {} steps bit-identical (CPU 1 and 4 threads{}); sensor on in \
                 {psi_cells} cell-steps, theta from E in {energy_cells} cell-steps, valid E now \
                 {valid_e} of {}",
                case.name,
                case.steps,
                if gpu { ", GPU" } else { "" },
                one.e().len()
            );
        }
    }
}

#[test]
fn fixed_point_slots_agree_on_cpu_and_gpu() {
    let gpu = gpu_available();
    let storage = Storage::Fx64 { frac: 60 };
    for case in cases().into_iter().take(3) {
        let n = NP.map(|p| p * 4);
        let mut sim = CompSim::new(n[0], n[1], n[2], case.par);
        sim.set_force(case.force);
        sim.set_gradient_enabled(case.use_grad);
        sim.set_state(initial_state(n, case.speed, case.theta0));
        let kp = kernel_params_force(&case.par, case.force, case.use_grad, storage);
        let mut results = Vec::new();
        for layout in LAYOUTS {
            let (mut one, ub) = level_from(&sim, storage, layout);
            let mut four = one.clone();
            let mut host = one.clone();
            let mut dev = if gpu {
                let mut d = GpuCompLevel::new(0, one.n_patches(), layout).expect("GPU level");
                d.upload_from(&one).expect("upload");
                Some(d)
            } else {
                None
            };
            for _ in 0..case.steps {
                one.step(&kp, 1).expect("CPU step");
                four.step(&kp, 4).expect("CPU step, 4 threads");
            }
            if let Some(d) = dev.as_mut() {
                d.step(&kp, case.steps as u64).expect("GPU steps");
                d.download_into(&mut host).expect("download");
            }
            let same = |a: &CompLevel, b: &CompLevel| {
                a.odd() == b.odd()
                    && a.f_src_bits() == b.f_src_bits()
                    && a.a().iter().zip(b.a()).all(|(x, y)| x.to_bits() == y.to_bits())
                    && a.e() == b.e()
            };
            assert!(same(&one, &four), "{} ({layout:?}): CPU 1 vs 4 threads", case.name);
            if gpu {
                assert!(same(&one, &host), "{} ({layout:?}): CPU vs GPU", case.name);
            }
            results.push((one, ub));
        }
        for _ in 0..case.steps {
            sim.step();
        }
        // both layouts hold the same values; distance to the fp64 reference: slot rounding
        let (two, ub) = &results[0];
        let (aa, _) = &results[1];
        let mut worst = 0.0f64;
        let mut layout_diff = 0usize;
        for z in 0..n[2] {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    let (p, c) = ub.locate([x, y, z]);
                    let kf = two.df(p, c);
                    let af = aa.df(p, c);
                    let rf = &sim.populations()[sim.index(x, y, z)];
                    for q in 0..Q {
                        worst = worst.max((kf[q] - rf[q]).abs());
                        layout_diff += usize::from(kf[q].to_bits() != af[q].to_bits());
                    }
                }
            }
        }
        layout_diff += two.a().iter().zip(aa.a()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        layout_diff += two.e().iter().zip(aa.e()).filter(|(x, y)| x != y).count();
        println!(
            "{}: fx64 slots (60 bits), {} steps: CPU 1 = 4 threads{} in both layouts, two buffers = \
             AA ({layout_diff} differing values); max |f - f(fp64 ref)| = {worst:.2e}",
            case.name,
            case.steps,
            if gpu { " = GPU" } else { "" }
        );
        assert_eq!(layout_diff, 0, "{}: two buffers vs AA", case.name);
        assert!(worst < 1e-12, "{}: fx64 drifted from the fp64 reference", case.name);
    }
}

/// What the wall stage writes for its cells in each pass.
#[derive(Clone, Copy)]
enum Part {
    /// macroscopic pass with sync: M, A and E
    Macro,
    /// collision pass: A and the 27 post-collision values
    Collide,
    /// flux pass: the fluxes of the cell's three +axis faces
    Flux,
    /// energy pass: E
    Energy,
}

/// The cells set in a wall mask.
fn masked_cells(mask: &[u64]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (p, &m) in mask.iter().enumerate() {
        for c in 0..PATCH_CELLS {
            if (m >> c) & 1 == 1 {
                out.push((p, c));
            }
        }
    }
    out
}

/// The bits of `part` of the given cells.
fn part_bits(level: &CompLevel, cells: &[(usize, usize)], part: Part) -> Vec<u64> {
    let mut out = Vec::new();
    for &(p, c) in cells {
        let i = p * PATCH_CELLS + c;
        match part {
            Part::Macro => {
                out.extend(level.macro_at(p, c).map(f64::to_bits));
                out.push(level.a()[i].to_bits());
                out.push(level.e()[i] as u64);
            }
            Part::Collide => {
                out.push(level.a()[i].to_bits());
                out.extend((0..Q).map(|q| level.f_dst_bits()[level.post_slot(p, c, q)]));
            }
            Part::Flux => {
                out.extend((0..3).map(|axis| level.flux()[(p * 3 + axis) * PATCH_CELLS + c] as u64))
            }
            Part::Energy => out.push(level.e()[i] as u64),
        }
    }
    out
}

/// Writes `bits` (from [`part_bits`]) into the given cells, as the wall stage would.
fn set_part_bits(level: &mut CompLevel, cells: &[(usize, usize)], part: Part, bits: &[u64]) {
    let mut it = bits.iter().copied();
    for &(p, c) in cells {
        let i = p * PATCH_CELLS + c;
        match part {
            Part::Macro => {
                for k in 0..comp::COMP_M {
                    level.m_mut()[(p * comp::COMP_M + k) * PATCH_CELLS + c] =
                        f64::from_bits(it.next().unwrap());
                }
                level.a_mut()[i] = f64::from_bits(it.next().unwrap());
                level.e_mut()[i] = it.next().unwrap() as i64;
            }
            Part::Collide => {
                level.a_mut()[i] = f64::from_bits(it.next().unwrap());
                for q in 0..Q {
                    let at = level.post_slot(p, c, q);
                    level.f_dst_bits_mut()[at] = it.next().unwrap();
                }
            }
            Part::Flux => {
                for axis in 0..3 {
                    level.flux_mut()[(p * 3 + axis) * PATCH_CELLS + c] = it.next().unwrap() as i64;
                }
            }
            Part::Energy => level.e_mut()[i] = it.next().unwrap() as i64,
        }
    }
}

fn same_state(a: &CompLevel, b: &CompLevel) -> bool {
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    a.odd() == b.odd()
        && a.f_src_bits() == b.f_src_bits()
        && bits(a.a()) == bits(b.a())
        && a.e() == b.e()
        && bits(a.m()) == bits(b.m())
}

/// The passes leave the cells of the wall mask alone, and the other cells need nothing from
/// them but what the wall stage writes: with that copied in from a level without a mask, the
/// two levels stay bit-identical. On the CPU in both layouts, on the GPU in the AA pattern
/// (whose one buffer is both F_src and F_dst and so can be copied in between passes).
#[test]
fn wall_mask_cells_are_skipped() {
    let gpu = gpu_available();
    let case = &cases()[0];
    for layout in LAYOUTS {
        let n = NP.map(|p| p * 4);
        let mut sim = CompSim::new(n[0], n[1], n[2], case.par);
        sim.set_state(initial_state(n, case.speed, case.theta0));
        let kp = kernel_params_force(&case.par, case.force, case.use_grad, Storage::Fp64);
        let (mut plain, _) = level_from(&sim, Storage::Fp64, layout);
        let mut masked = plain.clone();
        let np = plain.n_patches();
        let mut mask = vec![0u64; np];
        mask[0] = (1 << 21) | (1 << 22) | (1 << 63);
        mask[np - 1] = 0xf0f0;
        mask[np / 2] = u64::MAX;
        masked.set_wall_mask(Some(mask.clone())).expect("mask");
        let cells = masked_cells(&mask);
        let mut dev = if gpu && layout == CompLayout::Aa {
            let mut d = GpuCompLevel::new(0, np, layout).expect("GPU level");
            d.upload_from(&masked).expect("upload");
            Some((d, masked.clone()))
        } else {
            None
        };
        for step in 0..6 {
            for part in [Part::Macro, Part::Collide, Part::Flux, Part::Energy] {
                let run = |level: &mut CompLevel, threads: usize| match part {
                    Part::Macro => level.macro_pass(&kp, threads, true),
                    Part::Collide => level.collide_pass(&kp, threads),
                    Part::Flux => level.flux_pass(&kp, threads),
                    Part::Energy => level.energy_pass(&kp, threads),
                };
                run(&mut plain, 1).expect("pass");
                let wall = part_bits(&plain, &cells, part);
                let before = part_bits(&masked, &cells, part);
                run(&mut masked, 3).expect("pass with the mask");
                assert!(
                    part_bits(&masked, &cells, part) == before,
                    "{layout:?}: step {step}: a pass wrote a masked cell"
                );
                set_part_bits(&mut masked, &cells, part, &wall);
                if let Some((d, host)) = dev.as_mut() {
                    match part {
                        Part::Macro => d.macro_pass(&kp, true),
                        Part::Collide => d.collide_pass(&kp),
                        Part::Flux => d.flux_pass(&kp),
                        Part::Energy => d.energy_pass(&kp),
                    }
                    .expect("GPU pass");
                    d.download_into(host).expect("download");
                    assert!(
                        part_bits(host, &cells, part) == before,
                        "{layout:?}: step {step}: a GPU pass wrote a masked cell"
                    );
                    set_part_bits(host, &cells, part, &wall);
                    d.upload_from(host).expect("upload");
                }
            }
            plain.swap();
            masked.swap();
            assert!(same_state(&plain, &masked), "{layout:?}: step {step}: masked level differs");
            if let Some((d, host)) = dev.as_mut() {
                d.swap().expect("swap");
                d.download_into(host).expect("download");
                assert!(same_state(&plain, host), "{layout:?}: step {step}: GPU level differs");
            }
        }
        println!(
            "wall mask ({layout:?}): {} masked cells skipped by every pass for 6 steps; with the \
             wall stage's values copied in, CPU (3 threads){} = level without a mask",
            cells.len(),
            if dev.is_some() { " and GPU" } else { "" }
        );
    }
}

/// Speed of the kernels on a 128^3 periodic box (`--ignored throughput`).
#[test]
#[ignore]
fn throughput() {
    let par = CompParams::air(1.255e-4, 0.6);
    let np = [32usize, 32, 32];
    let n = np.map(|p| p * 4);
    let cells = (n[0] * n[1] * n[2]) as f64;
    let lat = Lattice::<f64>::new();
    let state = initial_state(n, 0.3, 0.6);
    let threads = std::thread::available_parallelism().map_or(8, |t| t.get());
    let gpu = gpu_available();
    println!("periodic box {}x{}x{} ({cells} cells), air, nu = 1.255e-4", n[0], n[1], n[2]);
    for storage in [Storage::Fp64, Storage::Fx64 { frac: 60 }] {
        let kp = kernel_params(&par, [0.0; 3], true, storage);
        for layout in LAYOUTS {
            let (mut level, ub) = CompLevel::periodic_box(np, storage, layout, true).expect("box");
            for z in 0..n[2] {
                for y in 0..n[1] {
                    for x in 0..n[0] {
                        let (rho, u, theta) = state(x, y, z);
                        let (p, c) = ub.locate([x, y, z]);
                        level.set_df(p, c, &lbm_comp::equilibrium(&lat, rho, &u, theta));
                        level.a_mut()[p * PATCH_CELLS + c] =
                            theta / lbm_comp::thermo::rho_pow(rho, par.gamma);
                    }
                }
            }
            let label = format!("{storage:?} {layout:?}");
            if gpu {
                let mut d = GpuCompLevel::new(0, level.n_patches(), layout).expect("GPU level");
                d.upload_from(&level).expect("upload");
                d.step(&kp, 2).expect("warm-up");
                let steps = 20;
                d.timer_start().expect("timer");
                d.step(&kp, steps).expect("steps");
                let s = d.timer_stop().expect("timer");
                let reps = 10;
                let mut pass_ms = [0.0f64; 4];
                for (k, ms) in pass_ms.iter_mut().enumerate() {
                    d.timer_start().expect("timer");
                    for _ in 0..reps {
                        match k {
                            0 => d.macro_pass(&kp, true),
                            1 => d.collide_pass(&kp),
                            2 => d.flux_pass(&kp),
                            _ => d.energy_pass(&kp),
                        }
                        .expect("pass");
                    }
                    *ms = d.timer_stop().expect("timer") * 1e3 / reps as f64;
                }
                println!(
                    "GPU {label}: {:.0} MLUPS ({:.2} ms/step; macro {:.2}, collide {:.2}, flux {:.2}, energy {:.2} ms), \
                     {:.2} GiB, {:.0} B/cell",
                    cells * steps as f64 / s / 1e6,
                    s * 1e3 / steps as f64,
                    pass_ms[0],
                    pass_ms[1],
                    pass_ms[2],
                    pass_ms[3],
                    d.bytes().expect("bytes") as f64 / (1u64 << 30) as f64,
                    d.bytes().expect("bytes") as f64 / cells
                );
            }
            level.step(&kp, threads).expect("warm-up");
            let steps = 3;
            let t0 = std::time::Instant::now();
            for _ in 0..steps {
                level.step(&kp, threads).expect("step");
            }
            let s = t0.elapsed().as_secs_f64();
            println!(
                "CPU {label}, {threads} threads: {:.1} MLUPS ({:.0} ms/step)",
                cells * steps as f64 / s / 1e6,
                s * 1e3 / steps as f64
            );
        }
    }
}

/// Where the time of the GPU step goes (`docs/spec/compressible.md` 17): the collision and
/// flux passes of the 128^3 box of [`throughput`] (fp64 slots, AA) with one part of the model
/// switched off at a time. The parts are runtime flags, so every variant runs the same kernel.
#[test]
#[ignore = "speed measurement"]
fn cost_of_the_parts() {
    if !gpu_available() {
        println!("no GPU");
        return;
    }
    let base = CompParams::air(1.255e-4, 0.6);
    let np = [32usize, 32, 32];
    let n = np.map(|p| p * 4);
    let lat = Lattice::<f64>::new();
    let state = initial_state(n, 0.3, 0.6);
    let mut variants: Vec<(&str, CompParams)> = vec![("air (throughput)", base)];
    let mut push = |name: &'static str, f: &dyn Fn(&mut CompParams)| {
        let mut p = base;
        f(&mut p);
        variants.push((name, p));
    };
    push("A not advanced (entropy off)", &|p| p.entropy = false);
    push("no heat sources in the A step", &|p| p.heat_sources = false);
    push("no WALE (c_wale 0)", &|p| p.base.c_wale = 0.0);
    push("no sensor", &|p| p.sensor = lbm_comp::Sensor::OFF);
    push("no defect source", &|p| p.defect = DefectScheme::Off);
    push("central defect source", &|p| p.defect = DefectScheme::Central);
    push("no sigma schedule", &|p| p.sigma_schedule = None);
    push("Sutherland viscosity", &|p| {
        p.visc = ViscLaw::Sutherland { theta_ref: 0.6, s: 110.4 / 288.15 }
    });
    push("all of entropy, WALE, sensor, defect, schedule off", &|p| {
        p.entropy = false;
        p.base.c_wale = 0.0;
        p.sensor = lbm_comp::Sensor::OFF;
        p.defect = DefectScheme::Off;
        p.sigma_schedule = None;
    });
    println!("GPU passes of a 128^3 box, fp64 slots, AA, ms (mean of 10):");
    for (name, par) in variants {
        let kp = kernel_params(&par, [0.0; 3], true, Storage::Fp64);
        let (mut level, ub) =
            CompLevel::periodic_box(np, Storage::Fp64, CompLayout::Aa, true).expect("box");
        for z in 0..n[2] {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    let (rho, u, theta) = state(x, y, z);
                    let (p, c) = ub.locate([x, y, z]);
                    level.set_df(p, c, &lbm_comp::equilibrium(&lat, rho, &u, theta));
                    level.a_mut()[p * PATCH_CELLS + c] =
                        theta / lbm_comp::thermo::rho_pow(rho, par.gamma);
                }
            }
        }
        let mut d = GpuCompLevel::new(0, level.n_patches(), CompLayout::Aa).expect("GPU level");
        d.upload_from(&level).expect("upload");
        d.step(&kp, 2).expect("warm-up");
        let reps = 10;
        let mut ms = [0.0f64; 4];
        for (k, t) in ms.iter_mut().enumerate() {
            d.timer_start().expect("timer");
            for _ in 0..reps {
                match k {
                    0 => d.macro_pass(&kp, true),
                    1 => d.collide_pass(&kp),
                    2 => d.flux_pass(&kp),
                    _ => d.energy_pass(&kp),
                }
                .expect("pass");
            }
            *t = d.timer_stop().expect("timer") * 1e3 / reps as f64;
        }
        println!(
            "  {name:<52} macro {:6.2}  collide {:6.2}  flux {:6.2}  energy {:5.2}",
            ms[0], ms[1], ms[2], ms[3]
        );
    }
}

/// Energy of a cell in units of `2^-60` times the volume of a finest cell: `E * N + r`.
fn content(e: i64, r: u32, n: u32) -> i128 {
    i128::from(e) * i128::from(n) + i128::from(r)
}

/// A random total energy in units of `2^-60` (0.1 .. 2.1) and a remainder below `n`.
fn random_energy(rng: &mut Rng, n: u32) -> (i64, u32) {
    let e = ((1.1 + rng.next()) * (1u64 << 60) as f64) as i64;
    let r = ((rng.next() + 1.0) * 0.5 * f64::from(n)) as u32;
    (e, r.min(n - 1))
}

/// Spec 13.8: restriction, prolongation and refluxing of E keep `E * N + r` exactly, a
/// prolonged cell restricts back to itself, two levels of restriction keep the sum of the
/// finest cells, the slope is mirror-symmetric and zero at an extremum, and E_NONE spreads.
#[test]
fn energy_moves_between_levels_exactly() {
    use comp::level::*;
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let mut checks = 0usize;
    for levels_below in 0..=9u32 {
        let n_child = energy_subunits(levels_below);
        let n_parent = 8 * n_child;
        for _ in 0..2000 {
            // restriction
            let mut e = [0i64; 8];
            let mut r = [0u32; 8];
            for k in 0..8 {
                (e[k], r[k]) = random_energy(&mut rng, n_child);
            }
            let (ep, rp) = restrict_energy(&e, &r, true, n_child).expect("restrict");
            let sum: i128 = (0..8).map(|k| content(e[k], r[k], n_child)).sum();
            assert_eq!(content(ep, rp, n_parent), sum, "restriction is exact");
            assert!(rp < n_parent);
            // prolongation and back
            let (en, rn) = random_energy(&mut rng, n_parent);
            let slope: [i64; 3] = std::array::from_fn(|_| {
                let a = random_energy(&mut rng, 1).0;
                let b = random_energy(&mut rng, 1).0;
                energy_slope(a, en, b)
            });
            let (ce, cr) = prolong_energy(en, rn, &slope, n_child).expect("prolong");
            let csum: i128 = (0..8).map(|k| content(ce[k], cr[k], n_child)).sum();
            assert_eq!(csum, content(en, rn, n_parent), "prolongation is exact");
            assert!(cr.iter().all(|&x| x < n_child));
            assert_eq!(restrict_energy(&ce, &cr, true, n_child).expect("restrict"), (en, rn));
            // refluxing
            let (mut er, mut rr) = (ep, rp);
            let a_c = (rng.next() * 1e-3 * (1u64 << 60) as f64) as i64;
            let a_f = (rng.next() * 8e-3 * (1u64 << 60) as f64) as i64 + (checks as i64 % 8);
            reflux_energy(&mut er, &mut rr, a_c, a_f, n_child).expect("reflux");
            assert_eq!(
                content(er, rr, n_parent),
                content(ep, rp, n_parent) + i128::from(a_c) * i128::from(n_parent)
                    - i128::from(a_f) * i128::from(n_child),
                "refluxing is exact"
            );
            assert!(rr < n_parent);
            checks += 1;
        }
    }
    // two levels of restriction keep the sum of 64 finest cells
    for _ in 0..1000 {
        let fine: Vec<i64> = (0..64).map(|_| random_energy(&mut rng, 1).0).collect();
        let mut mid = [(0i64, 0u32); 8];
        for (m, slot) in mid.iter_mut().enumerate() {
            let e: [i64; 8] = std::array::from_fn(|k| fine[8 * m + k]);
            *slot = restrict_energy(&e, &[0; 8], true, 1).expect("restrict");
        }
        let top = restrict_energy(&mid.map(|x| x.0), &mid.map(|x| x.1), true, 8).expect("restrict");
        let total: i128 = fine.iter().map(|&e| i128::from(e)).sum();
        assert_eq!(content(top.0, top.1, 64), total, "two levels");
    }
    // the slope: mirror-symmetric, zero at an extremum and next to a cell without energy
    for _ in 0..10000 {
        let [a, b, c] = std::array::from_fn(|_| random_energy(&mut rng, 1).0);
        assert_eq!(energy_slope(a, b, c), -energy_slope(c, b, a));
        if (b >= a && b >= c) || (b <= a && b <= c) {
            assert_eq!(energy_slope(a, b, c), 0);
        }
    }
    assert_eq!(energy_slope(ENERGY_NONE, 1 << 60, 2 << 60), 0);
    // E_NONE spreads; cells that are not all fluid have none
    let mut e = [1i64 << 60; 8];
    assert_eq!(restrict_energy(&e, &[0; 8], false, 1).expect("restrict").0, ENERGY_NONE);
    e[3] = ENERGY_NONE;
    assert_eq!(restrict_energy(&e, &[0; 8], true, 1).expect("restrict").0, ENERGY_NONE);
    let (ce, _) = prolong_energy(ENERGY_NONE, 0, &[0; 3], 1).expect("prolong");
    assert!(ce.iter().all(|&x| x == ENERGY_NONE));
    let (mut en, mut rn) = (ENERGY_NONE, 0u32);
    reflux_energy(&mut en, &mut rn, 5, 7, 1).expect("reflux");
    assert_eq!(en, ENERGY_NONE);
    // A: the mass-weighted mean over the fluid children
    let drho = [0.1, -0.1, 0.0, 0.2, 0.0, 0.0, 0.0, -0.2];
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut fluid = [true; 8];
    fluid[7] = false;
    let mean = restrict_entropy(&drho, &a, &fluid).expect("entropy");
    let (m, ma) = (0..7).fold((0.0, 0.0), |(m, ma), k| (m + (1.0 + drho[k]), ma + (1.0 + drho[k]) * a[k]));
    assert_eq!(mean, ma / m);
    assert!((restrict_entropy(&drho, &[0.7; 8], &[true; 8]).expect("entropy") - 0.7).abs() < 1e-15);
    println!(
        "level transfer of E: {checks} restrictions, prolongations and flux corrections exact \
         (N = 1 .. 8^9), 1000 two-level restrictions exact"
    );
}

// ------------------------------------------------- level coupling, one cell (spec 15)

fn kernel_state(s: &lbm_comp::level::CellState) -> comp::CompCellState {
    let mut grad = [0.0; 9];
    for a in 0..3 {
        for b in 0..3 {
            grad[3 * a + b] = s.grad_u[a][b];
        }
    }
    comp::CompCellState {
        drho: s.drho,
        u: s.u,
        theta: s.theta,
        grad,
        grho: s.grad_rho,
        gtheta: s.grad_theta,
    }
}

fn random_cell(rng: &mut Rng, grad: f64) -> lbm_comp::level::CellState {
    let mut s = lbm_comp::level::CellState {
        drho: 0.1 * rng.next(),
        u: [0.3 * rng.next(), 0.3 * rng.next(), 0.3 * rng.next()],
        theta: 0.55 + 0.2 * rng.next(),
        ..Default::default()
    };
    for a in 0..3 {
        for b in 0..3 {
            s.grad_u[a][b] = grad * rng.next();
        }
        s.grad_rho[a] = grad * rng.next();
        s.grad_theta[a] = grad * rng.next();
    }
    // every third cell in a compression that the shock sensor sees
    if rng.next() < -0.33 {
        for a in 0..3 {
            s.grad_u[a][a] = -0.03 - 0.02 * rng.next().abs();
        }
    }
    s
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Parameter sets of the level-coupling comparison: (name, parameters, the level-0 forces now
/// and before, gradients).
fn level_cases() -> Vec<(String, CompParams, Force, Force, bool)> {
    let mut air = CompParams::air(2e-3, 0.6);
    air.base.c_wale = 0.325;
    let mut kinetic = air;
    kinetic.cubic_fd = false;
    kinetic.defect = DefectScheme::Central;
    kinetic.visc = ViscLaw::Sutherland {
        theta_ref: 0.55,
        s: 0.4,
    };
    kinetic.energy = EnergyScheme::Entropy;
    let mut iso = CompParams::isothermal(Params::new(2e-3, 0.6));
    iso.base.c_wale = 0.325;
    let forces = force_cases();
    let mut out: Vec<_> = forces
        .iter()
        .map(|(f, now, prev)| (format!("air, {f}"), air, *now, *prev, true))
        .collect();
    out.push(("air, no gradients".into(), air, Force::NONE, Force::NONE, false));
    let uniform = Force::uniform([2e-5, 0.0, -1e-5]);
    let name = "kinetic Galilean, Sutherland, entropy, uniform force".into();
    out.push((name, kinetic, uniform, uniform, true));
    for (f, now, prev) in [&forces[0], &forces[4]] {
        out.push((format!("kinetic Galilean, Sutherland, entropy, {f}"), kinetic, *now, *prev, true));
        out.push((format!("isothermal, {f}"), iso, *now, *prev, true));
    }
    out
}

/// A case of [`level_cases`].
type LevelCase = (String, CompParams, Force, Force, bool);

/// The cases of the level coupling with the Spalart-Allmaras model
/// (`docs/spec/turbulence.md` 9.5): a case of [`level_cases`] and `sa_scale` of its coarse
/// level (1 at level 0, 4 at level 2). Air with every kind of body force, and Sutherland's
/// viscosity (the molecular viscosity of the eddy viscosity depends on the temperature).
fn sa_level_cases() -> Vec<(LevelCase, Option<f64>)> {
    let base = level_cases();
    let mut out = Vec::new();
    for (i, case) in base.iter().enumerate() {
        let scale = if case.0.starts_with("air, ") && case.4 {
            1.0
        } else if case.0.starts_with("kinetic Galilean, Sutherland, entropy, uniform") {
            4.0
        } else {
            continue;
        };
        let mut c = base[i].clone();
        c.0 = format!("{}, Spalart-Allmaras (sa_scale {scale})", c.0);
        out.push((c, Some(scale)));
    }
    assert!(out.len() >= 3, "cases with the model: {}", out.len());
    out
}

/// The same cases with the k-omega SST model (`docs/spec/turbulence.md` 14.8): the factor is
/// that of its stored rates.
fn sst_level_cases() -> Vec<(LevelCase, Option<f64>)> {
    sa_level_cases()
        .into_iter()
        .map(|(mut c, scale)| {
            c.0 = c.0.replace("Spalart-Allmaras (sa_scale", "k-omega SST (sa_scale");
            (c, scale)
        })
        .collect()
}

/// A `nu~` of some 0.01 to 100 times `nu`.
fn some_nt(rng: &mut Rng, nu: f64) -> f64 {
    nu * 10f64.powf(2.0 * rng.next())
}

/// The kernel parameters `kp` with a turbulence model at `sa_scale`, if any: the
/// Spalart-Allmaras model, or the k-omega SST model (`sst`).
fn with_model(mut kp: comp::CompParams, sa: Option<f64>, sst: bool) -> comp::CompParams {
    if let Some(scale) = sa {
        kp.sa = if sst { comp::SA_SST } else { comp::SA_RANS };
        kp.sa_scale = scale;
        kp.sa_far = 3.0 * kp.nu / scale;
        if sst {
            // the stream's values in the units of the level: the kernels refuse the model
            // without them (the element functions of the levels do not read them)
            kp.sst_k = 1.0e-9;
            kp.sst_omega = 1.0e-5 / scale;
            kp.sst_cd = 1.0e-20 / (scale * scale);
        }
    }
    kp
}

/// Spec 15.6 and 15.7, force.md F-T2, turbulence.md 9.5 and 14.8: the element functions of
/// `lbm/comp_level.h` on the CPU and on the GPU give the bits of `lbm_comp::level`, with every
/// kind of body force, without a turbulence model, with the Spalart-Allmaras model and with
/// the k-omega SST model.
#[test]
fn level_coupling_is_bit_identical_to_the_reference() {
    use lbm_comp::force::stored_velocity;
    use lbm_comp::level::{
        self as lv, Children, LevelParams, OCTANTS, PROLONG_QUANTITIES, ProlongInput, STENCIL,
    };
    let lat = Lattice::<f64>::new();
    let gpu = gpu_available();
    let mut rng = Rng(0x7a3d_1c55_e0f2_9b41);
    // the numbers of the model's inputs come from their own generator: the cases without the
    // model keep the inputs they had before the model
    let mut rng_sa = Rng(0x3c6e_f372_fe94_f82b);
    let mut counts = [0usize; 4];
    let (mut sa_cases, mut floored, mut eddy) = (0usize, 0usize, 0usize);
    // and those of the k-omega SST model from a third
    let mut rng_sst = Rng(0x1f83_d9ab_fb41_bd6b);
    let (mut sst_cases, mut bounded, mut capped) = (0usize, 0usize, 0usize);
    let mut cases: Vec<(LevelCase, Option<f64>, bool)> =
        level_cases().into_iter().map(|c| (c, None, false)).collect();
    cases.extend(sa_level_cases().into_iter().map(|(c, sa)| (c, sa, false)));
    cases.extend(sst_level_cases().into_iter().map(|(c, sa)| (c, sa, true)));
    for ((name, par, now, prev, use_grad), sa, sst) in cases {
        sa_cases += usize::from(sa.is_some() && !sst);
        sst_cases += usize::from(sst);
        // the coarse level at level 0; the fine level of the pair at level 1: half the cell,
        // twice the lattice viscosity, half the force (force.md 5.2), twice sa_scale
        let cforce = force_step(&now, &prev, 0);
        let fforce = force_step(&now, &prev, 1);
        let lp = LevelParams {
            par,
            force: cforce,
            use_grad,
            sa,
            sst,
        };
        let kp = with_model(kernel_params_force(&par, cforce, use_grad, Storage::Fp64), sa, sst);
        let mut fine_par = par;
        fine_par.base.nu = par.base.nu * 2.0;
        let fsa = sa.map(|scale| 2.0 * scale);
        let fp = LevelParams {
            par: fine_par,
            force: fforce,
            use_grad,
            sa: fsa,
            sst,
        };
        let fkp = with_model(kernel_params_force(&fine_par, fforce, use_grad, Storage::Fp64), fsa, sst);
        // the viscosity of the coarse level in the lattice units of level 0, as nu~ is stored
        let nu0 = par.base.nu / sa.unwrap_or(1.0);

        // rebuild (with the defect source) at a cell centre, theta, the level debt h
        let mut states: Vec<_> = (0..1500).map(|_| random_cell(&mut rng, 0.02)).collect();
        for (i, s) in states.iter_mut().enumerate() {
            // in the lattice units of the level (the eddy viscosity itself with the k-omega SST
            // model); every ninth cell has none
            s.nt = if i % 9 == 0 { 0.0 } else { some_nt(&mut rng_sa, par.base.nu) };
        }
        let xs: Vec<[f64; 3]> = states.iter().map(|_| random_centre(&mut rng)).collect();
        let kstates: Vec<_> = states.iter().map(kernel_state).collect();
        let nts: Vec<f64> = states.iter().map(|s| s.nt).collect();
        let gpu_out = gpu.then(|| {
            comp::level::gpu::rebuild_cells_sa(0, &kp, &kstates, &xs, &nts).expect("gpu rebuild")
        });
        for (i, s) in states.iter().enumerate() {
            let x = xs[i];
            let src = lv::defect_source(&lp, s);
            let f = lv::rebuild_cell_at(&lat, &lp, s, x, &src);
            let ksrc = comp::level::defect_source(&kp, &kstates[i]).expect("cpu source");
            let kf = comp::level::rebuild_cell_sa(&kp, &kstates[i], &x, s.nt, &ksrc)
                .expect("cpu rebuild");
            if sa.is_some() && s.nt > 0.0 {
                // the model's eddy viscosity is in the rates: the distribution differs from
                // that of the same cell without nu~
                let plain = comp::level::rebuild_cell_sa(&kp, &kstates[i], &x, 0.0, &ksrc)
                    .expect("cpu rebuild");
                eddy += usize::from(bits(&plain) != bits(&kf));
            }
            assert_eq!(bits(&src), bits(&ksrc), "{name}: source of cell {i}");
            assert_eq!(bits(&f), bits(&kf), "{name}: rebuild of cell {i}");
            if let Some(g) = &gpu_out {
                assert_eq!(bits(&g[i].1), bits(&src), "{name}: GPU source of cell {i}");
                assert_eq!(bits(&g[i].0), bits(&f), "{name}: GPU rebuild of cell {i}");
            }
            // the macroscopic pass's theta, with and without a total energy, about the stored
            // velocity w the distribution carries (E pairs with w, force.md 2.3)
            let rho = 1.0 + s.drho;
            let w = stored_velocity(&cforce, x, s.u);
            let a = lbm_comp::entropy_of(rho, s.theta, par.gamma);
            let e = if par.gamma != 1.0 && rng.next() > 0.0 {
                lbm_comp::energy_to_fix(
                    lbm_comp::internal_energy(rho, s.theta * (1.0 + 0.01 * rng.next()), par.gamma)
                        + lbm_comp::kinetic_energy(rho, &w),
                )
            } else {
                ENERGY_NONE
            };
            let t = lv::theta_of(&par, rho, &w, e, a);
            let kt = comp::level::theta_of(&kp, rho, &w, e, a).expect("cpu theta");
            assert_eq!(t.to_bits(), kt.to_bits(), "{name}: theta of cell {i}");
            // the kinetic energy the distribution still owes: E + h moves between levels
            let h = lv::level_debt_of(&lp, &f, x).unwrap_or(ENERGY_NONE);
            let kh = comp::level::level_debt(&kp, &kf, &x).expect("cpu debt");
            assert_eq!(h, kh, "{name}: h of cell {i}");
            counts[0] += 1;
        }

        // coarse to fine
        let mut inputs = Vec::new();
        for i in 0..400 {
            let base = [0.05 * rng.next(), 0.2 * rng.next(), 0.2 * rng.next(), 0.2 * rng.next(), 0.6];
            let mut st = [[0.0; STENCIL]; PROLONG_QUANTITIES];
            for (k, q) in st.iter_mut().enumerate() {
                for v in q.iter_mut() {
                    *v = base[k] + 0.02 * rng.next();
                }
            }
            if i % 37 == 0 {
                st[4] = [-0.1; STENCIL]; // interpolated A negative: the holder cell
            }
            let holder = base.map(|b| b + 0.01 * rng.next());
            let high = [rng.next() > 0.0, rng.next() > 0.0, rng.next() > 0.0];
            let full = i % 11 != 0;
            // the stored nu~ of the stencil about a mean; every fifth stencil jumps between
            // zero and a value, so that its interpolant can fall below zero (the floor)
            let mean = some_nt(&mut rng_sa, nu0);
            let nt: [f64; STENCIL] = std::array::from_fn(|_| {
                let r = rng_sa.next();
                if i % 5 == 0 { if r > 0.0 { mean } else { 0.0 } } else { mean * (1.0 + 0.3 * r) }
            });
            let nt_holder = if i % 7 == 0 { -mean } else { mean * (1.0 + 0.3 * rng_sa.next()) };
            // with the k-omega SST model these are the values of k (a holder not below zero),
            // and omega and the eddy viscosity have their stencils: every fifth one of omega
            // jumps by a factor of 100, so that its interpolant alone could fall below zero,
            // every third one of the eddy viscosity between zero and a value, and every fourth
            // holder has no eddy viscosity
            let nt_holder = if sst { nt_holder.abs() } else { nt_holder };
            let (two, two_holder) = if sst {
                let (wm, nm) = (some_nt(&mut rng_sst, 1e-3), some_nt(&mut rng_sst, nu0));
                let omega: [f64; STENCIL] = std::array::from_fn(|_| {
                    let r = rng_sst.next();
                    if i % 5 == 0 { if r > 0.0 { 100.0 * wm } else { wm } } else { wm * (1.0 + 0.3 * r) }
                });
                let nut: [f64; STENCIL] = std::array::from_fn(|_| {
                    let r = rng_sst.next();
                    if i % 3 == 0 { if r > 0.0 { nm } else { 0.0 } } else { nm * (1.0 + 0.3 * r) }
                });
                let nut_holder = if i % 4 == 0 { 0.0 } else { nm * (1.0 + 0.3 * rng_sst.next()) };
                ([omega, nut], [wm * (1.0 + 0.3 * rng_sst.next()), nut_holder])
            } else {
                ([[0.0; STENCIL]; 2], [0.0; 2])
            };
            inputs.push(ProlongInput {
                stencil: full.then_some(st),
                high,
                holder,
                x: random_centre(&mut rng),
                nt,
                nt_holder,
                sst: two,
                sst_holder: two_holder,
            });
        }
        let kin: Vec<comp::CompProlongIn> = inputs
            .iter()
            .map(|p| {
                // the kernels' stencil has the stored values of the model after the five: nu~
                // (k), then omega and the eddy viscosity of the k-omega SST model
                let five = p.stencil.unwrap_or([[0.0; STENCIL]; PROLONG_QUANTITIES]);
                comp::CompProlongIn {
                    stencil: std::array::from_fn(|k| match k {
                        5 => p.nt,
                        6 | 7 => p.sst[k - 6],
                        _ => five[k],
                    }),
                    holder: std::array::from_fn(|k| match k {
                        5 => p.nt_holder,
                        6 | 7 => p.sst_holder[k - 6],
                        _ => p.holder[k],
                    }),
                    high: p.high.map(i32::from),
                    full: i32::from(p.stencil.is_some()),
                    x: p.x,
                }
            })
            .collect();
        let gpu_out =
            gpu.then(|| comp::level::gpu::prolong_cells(0, &fkp, &kp, &kin).expect("gpu prolong"));
        for (i, p) in inputs.iter().enumerate() {
            let r = lv::prolong_cell(&lat, &fp, &lp, p);
            let k = comp::level::prolong_cell(&fkp, &kp, &kin[i]).expect("cpu prolong");
            assert_eq!(bits(&r.f), bits(&k.f), "{name}: ghost {i}");
            assert_eq!(r.a.to_bits(), k.a.to_bits(), "{name}: ghost {i} A");
            assert_eq!(i32::from(r.from_stencil), k.from_stencil, "{name}: ghost {i} source");
            assert_eq!(r.nt.to_bits(), k.nt.to_bits(), "{name}: ghost {i} nu~");
            assert_eq!(bits(&r.sst), bits(&k.sst), "{name}: ghost {i} omega and S F2");
            if sst {
                // k and omega of a whole stencil lie between the values of the eight coarse
                // cells about the fine centre, else they are the holder's; omega is above zero,
                // and the eddy viscosity of the three is not above k / omega
                let [k_g, w_g, sf_g] = [r.nt, r.sst[0], r.sst[1]];
                assert!(k_g >= 0.0 && w_g > 0.0 && sf_g >= 0.0, "{name}: ghost {i} k {k_g}, omega {w_g}, S F2 {sf_g}");
                if r.from_stencil {
                    for (what, value, st) in [("k", k_g, &p.nt), ("omega", w_g, &p.sst[0])] {
                        let inner = [21, 22, 25, 26, 37, 38, 41, 42].map(|c| st[c]);
                        let lo = inner.iter().copied().fold(f64::INFINITY, f64::min);
                        let hi = inner.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        assert!(lo <= value && value <= hi, "{name}: ghost {i} {what} {value} outside {lo} .. {hi}");
                        bounded += usize::from(value == lo || value == hi);
                    }
                } else {
                    assert_eq!([k_g, w_g], [p.nt_holder, p.sst_holder[0]], "{name}: ghost {i} of the holder");
                }
                let nu_t = lbm_comp::sst::eddy_viscosity(k_g, w_g, sf_g);
                assert!(nu_t <= k_g / w_g * (1.0 + 1e-15), "{name}: ghost {i} eddy viscosity {nu_t}");
                capped += usize::from(sf_g <= lbm_comp::sst::A1 * w_g);
            } else if sa.is_some() {
                assert_eq!(bits(&r.sst), [0u64; 2], "{name}: ghost {i} has omega without the SST model");
                assert!(r.nt >= 0.0, "{name}: ghost {i} nu~ {}", r.nt);
                floored += usize::from(r.nt == 0.0);
            } else {
                assert_eq!(bits(&r.sst), [0u64; 2], "{name}: ghost {i} has omega without the SST model");
                assert_eq!(r.nt.to_bits(), 0, "{name}: ghost {i} has nu~ without the model");
            }
            if let Some(g) = &gpu_out {
                assert_eq!(g[i], k, "{name}: GPU ghost {i}");
            }
            counts[1] += 1;
        }

        // fine to coarse: children rebuilt at their centres, a quarter of a coarse cell off
        // the coarse centre
        let mut inputs = Vec::new();
        for i in 0..400 {
            let levels_below = (i % 4) as u32;
            let n_child = 8u32.pow(levels_below);
            let mut ch = Children {
                f: [[0.0; Q]; OCTANTS],
                e: [ENERGY_NONE; OCTANTS],
                r: [0; OCTANTS],
                a: [0.0; OCTANTS],
                fluid: [true; OCTANTS],
                x: random_centre(&mut rng),
                nt: std::array::from_fn(|_| some_nt(&mut rng_sa, nu0)),
                sst: if sst {
                    [1e-3, 1e-2].map(|unit| std::array::from_fn(|_| some_nt(&mut rng_sst, unit)))
                } else {
                    [[0.0; OCTANTS]; 2]
                },
            };
            for k in 0..OCTANTS {
                let s = random_cell(&mut rng, 0.01);
                let xk = [0, 1, 2].map(|a| {
                    ch.x[a] + if (k >> a) & 1 == 1 { 0.25 } else { -0.25 }
                });
                let src = lv::defect_source(&fp, &s);
                ch.f[k] = lv::rebuild_cell_at(&lat, &fp, &s, xk, &src);
                let rho = 1.0 + s.drho;
                ch.a[k] = lbm_comp::entropy_of(rho, s.theta, par.gamma);
                if par.gamma != 1.0 && i % 13 != 0 {
                    let w = stored_velocity(&fforce, xk, s.u);
                    ch.e[k] = lbm_comp::energy_to_fix(
                        lbm_comp::internal_energy(rho, s.theta, par.gamma)
                            + lbm_comp::kinetic_energy(rho, &w),
                    );
                    ch.r[k] = ((rng.next() + 1.0) * 0.5 * f64::from(n_child)) as u32 % n_child;
                }
                ch.fluid[k] = i % 7 != 0 || k % 3 != 0;
            }
            if i % 50 == 0 {
                ch.fluid = [false; OCTANTS];
            }
            inputs.push((ch, n_child));
        }
        let kin: Vec<comp::CompRestrictIn> = inputs
            .iter()
            .map(|(ch, n_child)| comp::CompRestrictIn {
                f: ch.f,
                e: ch.e,
                a: ch.a,
                r: ch.r,
                fluid: ch.fluid.map(u8::from),
                n_child: *n_child,
                reserved: 0,
                x: ch.x,
                nt: ch.nt,
                sst: ch.sst,
            })
            .collect();
        let gpu_out = gpu
            .then(|| comp::level::gpu::restrict_cells(0, &fkp, &kp, &kin).expect("gpu restrict"));
        for (i, (ch, n_child)) in inputs.iter().enumerate() {
            let r = lv::restrict_cell(&lat, &fp, &lp, ch, *n_child);
            let k = comp::level::restrict_cell(&fkp, &kp, &kin[i]).expect("cpu restrict");
            match r {
                None => assert_eq!(k.ok, 0, "{name}: covered cell {i} without fluid children"),
                Some(r) => {
                    assert_eq!(k.ok, 1, "{name}: covered cell {i}");
                    assert_eq!(bits(&r.f), bits(&k.f), "{name}: covered cell {i}");
                    assert_eq!((r.e, r.r), (k.e, k.r), "{name}: covered cell {i} E");
                    assert_eq!(r.a.to_bits(), k.a.to_bits(), "{name}: covered cell {i} A");
                    assert_eq!(r.theta.to_bits(), k.theta.to_bits(), "{name}: covered {i} theta");
                    assert_eq!(r.nt.to_bits(), k.nt.to_bits(), "{name}: covered {i} nu~");
                    assert_eq!(bits(&r.sst), bits(&k.sst), "{name}: covered {i} omega and S F2");
                    assert_eq!(r.sst[0] > 0.0, sst, "{name}: covered {i} omega {}", r.sst[0]);
                    assert_eq!(r.nt > 0.0, sa.is_some(), "{name}: covered {i} nu~ {}", r.nt);
                }
            }
            if let Some(g) = &gpu_out {
                if k.ok == 1 {
                    assert_eq!(g[i], k, "{name}: GPU covered cell {i}");
                } else {
                    assert_eq!(g[i].ok, 0, "{name}: GPU covered cell {i}");
                }
            }
            counts[2] += 1;
        }

        // flux correction
        let inputs: Vec<comp::CompRefluxIn> = (0..1000)
            .map(|_| {
                let s = random_cell(&mut rng, 0.02);
                let src = lv::defect_source(&lp, &s);
                comp::CompRefluxIn {
                    f: lv::rebuild_cell_at(&lat, &lp, &s, [0.0; 3], &src),
                    theta: s.theta,
                    dm: 2e-3 * rng.next(),
                    dj: [2e-3 * rng.next(), 2e-3 * rng.next(), 2e-3 * rng.next()],
                }
            })
            .collect();
        let gpu_out = if gpu {
            Some(comp::level::gpu::reflux_cells(0, &inputs).expect("gpu reflux"))
        } else {
            None
        };
        for (i, inp) in inputs.iter().enumerate() {
            let mut f = inp.f;
            lv::reflux_cell(inp.theta, inp.dm, &inp.dj, &mut f);
            let k = comp::level::reflux_cell(inp).expect("cpu reflux");
            assert_eq!(bits(&f), bits(&k), "{name}: flux correction {i}");
            if let Some(g) = &gpu_out {
                assert_eq!(bits(&g[i]), bits(&k), "{name}: GPU flux correction {i}");
            }
            counts[3] += 1;
        }
    }
    println!(
        "level coupling, Rust = CPU{}: {} rebuilds and theta selections, {} ghosts, {} covered \
         cells, {} flux corrections, bit for bit; {sa_cases} of the cases with the \
         Spalart-Allmaras model or the k-omega SST model ({eddy} rebuilds changed by the eddy \
         viscosity, {floored} ghosts with nu~ at the floor); {sst_cases} with the k-omega SST \
         model ({bounded} values of k and omega of ghosts at the bound of the eight coarse cells, \
         {capped} ghosts whose eddy viscosity is k / omega)",
        if gpu { " = GPU" } else { "" },
        counts[0],
        counts[1],
        counts[2],
        counts[3]
    );
    assert!(sa_cases >= 3 && eddy > 1000 && floored > 10, "the model's cases did not act");
    assert!(sst_cases >= 3 && bounded > 10 && capped > 0, "the cases of the k-omega SST model did not act");
}
