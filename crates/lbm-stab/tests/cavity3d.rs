//! Cubic lid-driven cavity, Re = 1000 on 64^3 cells (`cases/cavity3d.toml` without the
//! ramp: the lid starts at full speed), the spec against the blend lowered in the cells that
//! touch a wall. One convective time is 3.4e8 cell updates, about 45 s on 16 threads of a
//! shared machine.
//!
//! `LBM_STAB_CAVITY3D_TC` sets the largest number of convective times. The short default (3)
//! covers the burst at the downstream lid corner that follows the start; the spec with the
//! ramp of the case file leaves its quiet phase only at about 42 T_c
//! (`docs/reports/cavity.md` section 2.5), and deciding that phase needs 60 to 100 T_c.
mod common;

use lbm_stab::Col;
use lbm_stab::cavity::{Centrelines, Reference, cavity, run};

/// Runs the cavity one convective time at a time and prints every sample. Returns
/// `max |u| / U` at the first convective time, the largest after it, and whether the values
/// stayed finite.
fn cubic(name: &str, wall_sigma: Option<f64>, default_tc: usize) -> (f64, f64, bool) {
    let (n, u, re) = (64usize, 0.05, 1000.0);
    let tolerance = 1e-6;
    let max_tc = std::env::var("LBM_STAB_CAVITY3D_TC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default_tc);
    let nu = u * n as f64 / re;
    let base = Col::spec(nu);
    let mut sim = cavity(n, true, u, base);
    if let Some(sigma) = wall_sigma {
        sim.set_col_where(|_, d| if d == 0 { base.with_sigma(sigma) } else { base });
    }
    println!(
        "64^3, Re 1000, lid speed 0.05 from the start, {name}; steady when the largest change \
         over one T_c stays below {tolerance:e} U twice in a row:"
    );
    let t0 = std::time::Instant::now();
    let (mut calm, mut steady_at, mut worst, mut finite) = (0, None, 0.0f64, true);
    let (mut first, mut done) = (f64::NAN, 0usize);
    for t in 1..=max_tc {
        // One convective time per call; the change is measured against the state at the call.
        let out = common::pool().install(|| run(&mut sim, u, 1, tolerance));
        let s = out.samples[0];
        done = t;
        println!(
            "  t = {t:>3} T_c: max |u| / U {:.4}, change {:.3e}, mass {:+.2e}  [{:.0} s]",
            s.max_speed,
            s.change,
            s.mass,
            t0.elapsed().as_secs_f64()
        );
        if t == 1 {
            first = s.max_speed;
        } else {
            worst = worst.max(s.max_speed);
        }
        if out.diverged {
            finite = false;
            break;
        }
        calm = if s.change < tolerance { calm + 1 } else { 0 };
        if calm >= 2 {
            steady_at = Some(t);
            break;
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    println!(
        "  steady at {steady_at:?} T_c, largest max |u| / U after the first T_c {worst:.4}; \
         {done} T_c in {secs:.0} s ({:.1} M cell updates/s, machine shared)",
        done as f64 * (n as f64 / u) * (n * n * n) as f64 / secs / 1e6
    );
    if steady_at.is_some() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../cases/reference/albensoeder_kuhlmann2005_reprint.dat");
        let reference = Reference::load(&path, re).expect("reference table");
        let (eu, ev) = Centrelines::extract(&sim, u).errors(&reference);
        println!(
            "  against the reprint of Albensoeder and Kuhlmann (not cross-checked): u max/rms \
             {:.4}/{:.4}, v max/rms {:.4}/{:.4}",
            eu.max, eu.rms, ev.max, ev.rms
        );
    }
    (first, worst, finite)
}

#[test]
#[ignore = "long: 64^3 cells, 3 convective times (about 1.5 to 2.5 min on 16 threads)"]
fn cubic_cavity_of_the_spec() {
    let (first, _, _) = cubic("sigma 0.98 everywhere (spec)", None, 3);
    println!(
        "  limit: the burst the cure must remove, max |u| / U above 1.2 at 1 T_c (quasi-2-D: \
         1.645)"
    );
    assert!(first > 1.2);
}

#[test]
#[ignore = "long: 64^3 cells, 3 convective times by default (about 2.5 min on 16 threads); \
            LBM_STAB_CAVITY3D_TC=100 for the steady state (about 75 min)"]
fn cubic_cavity_with_the_blend_lowered_in_the_wall_cells() {
    let (first, worst, finite) = cubic(
        "sigma 0.98, 0.8 in the cells that touch a wall",
        Some(0.8),
        3,
    );
    println!("  limit: no speed above the lid speed, values finite");
    assert!(finite && first < 1.0 && worst < 1.0);
}
