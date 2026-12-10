//! The open duct (velocity inlet, pressure outlet, no walls) taken apart: the measurements
//! behind `docs/reports/stability.md` section 7.
mod common;

use common::duct;

use lbm_bc::BoxSim;
use lbm_stab::{C64, cell_moments, linearise};
use std::f64::consts::PI;

/// Leading amplification factor over transverse wavelengths: (rate, wavelength, lambda).
fn scan(sim: &mut BoxSim, wavelengths: &[f64], print: bool) -> (f64, f64, C64) {
    let lin = linearise(sim, &[1], 1e-6);
    if print {
        println!(
            "  residual {:.1e}, leak {:.1e}, order {}",
            lin.residual, lin.leak, lin.order
        );
    }
    let mut best = (f64::NEG_INFINITY, 0.0, C64::ZERO);
    for &wl in wavelengths {
        let k = if wl.is_infinite() { 0.0 } else { 2.0 * PI / wl };
        let spec = lin.spectrum(&[k]);
        let l = spec[0];
        if print {
            println!(
                "  transverse wavelength {wl:>5}: rate {:+.3e}, lambda {:+.6}{:+.6}i (period {:.1} steps); next rates {:+.2e} {:+.2e}",
                l.abs().ln(),
                l.re,
                l.im,
                if l.arg().abs() > 1e-9 {
                    2.0 * PI / l.arg().abs()
                } else {
                    f64::INFINITY
                },
                spec[1].abs().ln(),
                spec[2].abs().ln()
            );
        }
        if l.abs().ln() > best.0 {
            best = (l.abs().ln(), wl, l);
        }
    }
    best
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn duct_modes() {
    let wls = [
        f64::INFINITY,
        96.0,
        48.0,
        32.0,
        24.0,
        16.0,
        12.0,
        8.0,
        4.0,
        2.0,
    ];
    println!("duct 16 cells long, U 0.04, nu 1e-3, sigma 0.98:");
    let mut s = duct(16, 0.04, 1e-3, 0.98, 0.6);
    let (rate, wl, lam) = scan(&mut s, &wls, true);
    println!("  largest: rate {rate:+.3e} at transverse wavelength {wl}");
    let lin = linearise(&mut s, &[1], 1e-6);
    let mode = lin.mode(&[2.0 * PI / wl], lam);
    println!("  shape along the duct (|drho|, |jx|, |jy|, phase of drho):");
    for x in 0..16 {
        let (rho, j, _) = cell_moments(&mode.shape, x);
        println!(
            "    x {x:>2}: {:.3} {:.3} {:.3} {:+.2}",
            rho.abs(),
            j[0].abs(),
            j[1].abs(),
            rho.arg()
        );
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn duct_dependence() {
    let wls = [f64::INFINITY, 96.0, 64.0, 48.0, 32.0, 24.0, 16.0, 12.0, 8.0];
    let base = (16usize, 0.04, 1e-3, 0.98, 0.6);
    let mut cases = vec![("base", base)];
    for sigma in [1.0, 0.9, 0.5] {
        cases.push(("sigma", (base.0, base.1, base.2, sigma, base.4)));
    }
    for nu in [1e-2, 1e-4] {
        cases.push(("nu", (base.0, base.1, nu, base.3, base.4)));
    }
    for u in [0.0, 0.01, 0.02, 0.08] {
        cases.push(("U", (base.0, u, base.2, base.3, base.4)));
    }
    for rz in [2.0, 10.0] {
        cases.push(("r_zeta", (base.0, base.1, base.2, base.3, rz)));
    }
    for l in [8usize, 32] {
        cases.push(("length", (l, base.1, base.2, base.3, base.4)));
    }
    for (what, (l, u, nu, sigma, rz)) in cases {
        let mut s = duct(l, u, nu, sigma, rz);
        let (rate, wl, lam) = scan(&mut s, &wls, false);
        println!(
            "{what:<7} length {l:>2} U {u:<5} nu {nu:<6} sigma {sigma:<4} r_zeta {rz:<4}: largest rate {rate:+.3e} at transverse wavelength {wl:>5}, lambda {:+.5}{:+.5}i, period {:.1} steps, rate x length {:+.4e}",
            lam.re,
            lam.im,
            if lam.arg().abs() > 1e-9 {
                2.0 * PI / lam.arg().abs()
            } else {
                f64::INFINITY
            },
            rate * l as f64
        );
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn duct_against_resolution() {
    for nu_l in [0.0, 0.016] {
        for (l, wl) in [(8usize, 16.0), (16, 32.0), (32, 64.0), (48, 96.0)] {
            // The same viscous damping per acoustic round trip on every grid.
            let nu = if nu_l == 0.0 {
                1e-6
            } else {
                nu_l * l as f64 / 16.0
            };
            let mut s = duct(l, 0.04, nu, 0.98, 0.6);
            let lin = linearise(&mut s, &[1], 1e-6);
            let lam = lin.leading(&[2.0 * PI / wl]);
            println!(
                "length {l:>2}, transverse wavelength {wl:>3}, nu {nu:.1e}: rate {:+.4e} per step, rate x length {:+.5e}, period / length {:.4}",
                lam.abs().ln(),
                lam.abs().ln() * l as f64,
                2.0 * PI / lam.arg().abs() / l as f64
            );
        }
    }
}
