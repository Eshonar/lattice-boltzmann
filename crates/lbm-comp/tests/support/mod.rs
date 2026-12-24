//! Helpers shared by the kernel tests: the kernel parameters of a reference parameter set,
//! deterministic numbers, the GPU check.
#![allow(dead_code)]

use lbm_comp::{CompParams, DefectScheme, EnergyScheme, Force, ForceStep, ViscLaw};
use lbm_kernels::comp::{self, flag};
use lbm_kernels::{Storage, gpu_count};

/// The kernel parameters of `par`, with the constant body force `accel` (the force step
/// `uniform(accel, accel)`) and gradients on or off.
pub fn kernel_params(
    par: &CompParams,
    accel: [f64; 3],
    use_grad: bool,
    storage: Storage,
) -> comp::CompParams {
    kernel_params_force(par, ForceStep::uniform(accel, accel), use_grad, storage)
}

/// The kernel parameters of `par`, with the body force step `force` (`docs/spec/force.md`
/// 2.4) and gradients on or off. `accel` carries `force.now.a0` while the field stays (7).
pub fn kernel_params_force(
    par: &CompParams,
    force: ForceStep,
    use_grad: bool,
    storage: Storage,
) -> comp::CompParams {
    let b = &par.base;
    assert!(
        !b.momentum_closure && !b.rest_from_sum,
        "experiments the kernels do not carry"
    );
    assert_eq!(par.zone_halo, 0, "experiment the kernels do not carry");
    let (pow_p, pow_q) = if par.gamma == 1.0 {
        (0, 0)
    } else {
        let (p, q) = lbm_comp::thermo::rational_exponent(par.gamma)
            .expect("the kernels take gamma - 1 = p / q only");
        (p as i32, q as i32)
    };
    let (visc, theta_ref, suth_s) = match par.visc {
        ViscLaw::Kinematic => (comp::VISC_KINEMATIC, 0.0, 0.0),
        ViscLaw::Dynamic => (comp::VISC_DYNAMIC, 0.0, 0.0),
        ViscLaw::Sutherland { theta_ref, s } => (comp::VISC_SUTHERLAND, theta_ref, s),
    };
    let defect = match par.defect {
        DefectScheme::Off => comp::DEFECT_OFF,
        DefectScheme::Central => comp::DEFECT_CENTRAL,
        DefectScheme::Upwind => comp::DEFECT_UPWIND,
        DefectScheme::Characteristic => comp::DEFECT_CHARACTERISTIC,
    };
    let energy = match par.energy {
        EnergyScheme::Entropy => comp::ENERGY_ENTROPY,
        EnergyScheme::Total => comp::ENERGY_TOTAL,
        EnergyScheme::Dual => panic!("the Dual experiment is not in the kernels"),
    };
    let mut flags = 0;
    let mut set = |on: bool, bit: i32| {
        if on {
            flags |= bit;
        }
    };
    set(use_grad, flag::USE_GRAD);
    set(b.galilean_correction, flag::GALILEAN);
    set(b.fd_defect, flag::FD_DEFECT);
    set(b.post_correction, flag::POST_CORRECTION);
    set(par.cubic_fd, flag::CUBIC_FD);
    set(par.sensor.on, flag::SENSOR);
    set(par.sensor.ducros, flag::DUCROS);
    set(par.sigma_schedule.is_some(), flag::SCHEDULE);
    set(par.entropy, flag::ENTROPY);
    set(par.second_order_departure, flag::SECOND_ORDER);
    set(par.clip, flag::CLIP);
    set(par.heat_sources, flag::HEAT);
    let sch = par.sigma_schedule.unwrap_or(lbm_comp::SigmaSchedule {
        s0: 0.0,
        m1: 0.0,
        s1: 0.0,
        m2: 0.0,
        m3: 0.0,
    });
    comp::CompParams {
        nu: b.nu,
        r_zeta: b.bulk_ratio,
        omega2: b.omega2.unwrap_or(0.0),
        sigma: b.sigma,
        c_wale: b.c_wale,
        force,
        gamma: par.gamma,
        prandtl: par.prandtl,
        prandtl_t: par.prandtl_t,
        theta_ref,
        suth_s,
        upwind_lo: par.upwind_mach[0],
        upwind_hi: par.upwind_mach[1],
        sensor_s0: par.sensor.s0,
        sensor_s1: par.sensor.s1,
        c_beta: par.sensor.c_beta,
        sigma_shock: par.sensor.sigma_shock,
        sched_s0: sch.s0,
        sched_m1: sch.m1,
        sched_s1: sch.s1,
        sched_m2: sch.m2,
        sched_m3: sch.m3,
        visc,
        defect,
        energy,
        pow_p,
        pow_q,
        flags,
        storage: 0,
        frac: 0,
        sa_scale: 1.0,
        sa_far: 0.0,
        sigma_dist: 0.0,
        sst_k: 0.0,
        sst_omega: 0.0,
        sst_cd: 0.0,
        sa: 0,
        reserved: 0,
    }
    .with_storage(storage)
}

/// Named level-0 body forces `(now, prev)` of the force comparisons (`docs/spec/force.md` 6,
/// F-T2): none, a constant and a changing uniform force, a position field, and a rotating frame
/// whose rate changes (`LBM_FORCE_FIELD`, `LBM_FORCE_SPIN` and `LBM_FORCE_SPIN_PREV`). The
/// axis and field points lie near the middle of a box of about 12 x 8 x 8 level-0 cells.
pub fn force_cases() -> Vec<(&'static str, Force, Force)> {
    let a = [1e-5, -2e-5, 3e-6];
    let field = Force {
        a0: [1e-5, -4e-6, 2e-6],
        g: [[2e-7, 5e-8, 0.0], [-3e-8, -1e-7, 4e-8], [1e-8, 0.0, 6e-8]],
        x0: [6.0, 4.5, 3.0],
        m: [[0.0; 3]; 3],
    };
    let field_prev = Force {
        a0: [9e-6, -4e-6, 2.5e-6],
        ..field
    };
    let frame = |omega_z: f64| {
        Force::frame([0.0, -3e-6, 1e-6], [1e-4, -5e-5, omega_z], [2e-7, 0.0, 1e-6], [6.0, 4.0, 4.0])
    };
    vec![
        ("no force", Force::NONE, Force::NONE),
        ("constant uniform force", Force::uniform(a), Force::uniform(a)),
        ("changing uniform force", Force::uniform(a), Force::uniform([8e-6, -2.2e-5, 0.0])),
        ("position field", field, field_prev),
        ("rotating frame", frame(2.0e-4), frame(1.99e-4)),
    ]
}

/// The step of level `level` of the level-0 forces `now` after `prev` (`force.md` 5.2).
pub fn force_step(now: &Force, prev: &Force, level: usize) -> ForceStep {
    ForceStep::new(&now.at_level(level), &prev.at_level(level), level).expect("force step")
}

/// The patch origins `[P][3]` of a box (`lbm_comp_view::origin`, force.md 2.4): patch `p`
/// starts at cell `position(p, 0)` of the box, so its origin is that over 4.
pub fn box_origins(n_patches: usize, position: impl Fn(usize) -> [usize; 3]) -> Vec<i32> {
    (0..n_patches)
        .flat_map(|p| position(p).map(|v| (v / lbm_core::PATCH_N) as i32))
        .collect()
}

/// A cell centre in level-0 cells near the points of [`force_cases`].
pub fn random_centre(rng: &mut Rng) -> [f64; 3] {
    [6.0 + 6.0 * rng.next(), 4.0 + 4.0 * rng.next(), 4.0 + 4.0 * rng.next()]
}

/// xorshift64*: deterministic numbers in [-1, 1).
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (v >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

pub fn gpu_available() -> bool {
    match gpu_count() {
        Ok(n) if n > 0 => true,
        _ => {
            println!("  (no GPU: the GPU comparison is skipped)");
            false
        }
    }
}
