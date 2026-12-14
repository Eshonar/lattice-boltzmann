//! Largest stable blend factor of the linearised step at the viscosity of a turbulent
//! boundary layer (`docs/spec/turbulence.md` 8.3): the schedule of `compressible.md` 5.2
//! comes from the stability map at the molecular viscosity; with an eddy viscosity of a
//! hundred times that the uniform state is damped more strongly, and the question is how
//! much of the finite-difference stress the collision still needs.

use std::io::Write;

use lbm_comp::{CompParams, linear::linearise};

fn sound(theta: f64) -> f64 {
    (1.4 * theta / 3.0f64).sqrt()
}

/// Largest `|lambda| - 1` over the flow directions 0, 22.5 and 45 degrees.
fn growth(par: &CompParams, theta: f64, mach: f64) -> f64 {
    let u = mach * sound(theta);
    [0.0f64, 22.5, 45.0]
        .iter()
        .map(|a| {
            let a = a.to_radians();
            linearise(par, [5, 5, 1], 1.0, [u * a.cos(), u * a.sin(), 0.0], theta)
                .scan(16)
                .max_abs
                - 1.0
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

#[test]
#[ignore = "a few minutes; writes runs/comp/stability_eddy.txt"]
fn largest_stable_blend_factor_with_an_eddy_viscosity() {
    std::fs::create_dir_all("../../runs/comp").expect("runs/comp");
    let mut out = std::fs::File::create("../../runs/comp/stability_eddy.txt").expect("output");
    let mut say = |line: String| {
        println!("{line}");
        writeln!(out, "{line}").expect("write");
    };
    say("Largest stable fixed sigma of the linearised step (2D, 5x5 cells, 16x16 wavenumbers, flow at 0, 22.5, 45 deg)".into());
    say("for the viscosity nu of the cell (molecular + eddy), all else as CompParams::air; '-' none of 0.98 .. 0 is stable".into());
    let sigmas = [0.98, 0.95, 0.9, 0.8, 0.7, 0.5, 0.3, 0.0];
    let machs = [0.0, 0.3, 0.5, 0.75, 0.9, 1.0, 1.1, 1.2, 1.35];
    for nu in [1.5e-4, 1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2] {
        let mut head = format!("nu {nu:.1e}\n{:>6}", "theta");
        for m in machs {
            head.push_str(&format!(" {:>6}", format!("M{m}")));
        }
        say(head);
        for theta in [0.4, 0.5, 0.55, 0.6, 0.7] {
            let mut line = format!("{theta:>6}");
            for mach in machs {
                let best = sigmas.iter().copied().find(|&s| {
                    let mut par = CompParams::air(nu, 0.6);
                    par.base.c_wale = 0.0;
                    par.sigma_schedule = None;
                    par.base.sigma = s;
                    growth(&par, theta, mach) < 1e-8
                });
                match best {
                    Some(s) => line.push_str(&format!(" {s:>6}")),
                    None => line.push_str(&format!(" {:>6}", "-")),
                }
            }
            say(line);
        }
    }
}
