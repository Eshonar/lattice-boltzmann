//! Writes a straight wing of constant airfoil section as a closed binary STL file.
//!
//! ```text
//! cargo run -p lbm-geom --release --example airfoil_stl -- <section> <out.stl>
//!     [--chord 1.0] [--z0 -0.5] [--z1 0.5] [--tol 1e-6] [--stations 64]
//!     [--te-thickness T]
//! ```
//!
//! `<section>` is `naca:XXXX` (NACA 4-digit, sharp trailing edge), `table:<file>` (three
//! columns `x y_upper y_lower` in chord units, see `lbm_geom::airfoil::Ordinates`) or `circle`
//! (a circular cylinder whose diameter is the chord, centre at `x = chord / 2`). The
//! leading edge is at the origin, the chord along +x, the thickness along +y and the span
//! from `z0` to `z1` (metres). `--tol` is the largest distance, in chord units, of the
//! facets from the smooth section. `--te-thickness` cuts the trailing edge off perpendicular
//! to the chord where the section is `T` thick (chord units), leaving a flat base, as
//! wind-tunnel models are made; the chord coordinates are not rescaled. The file is read back and checked before the program
//! reports success.

use lbm_geom::airfoil::{Ordinates, cut_trailing_edge, extrude, naca4_section, signed_area};
use lbm_geom::io::stl::write_stl_binary;
use lbm_geom::shapes::Naca4;
use lbm_geom::{LoadOptions, load_mesh};
use std::error::Error;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: airfoil_stl <naca:XXXX|table:FILE|circle> <out.stl> [--chord C] [--z0 Z] \
                 [--z1 Z] [--tol T] [--stations N] [--te-thickness T]";
    let source = args.next().ok_or(usage)?;
    let out = PathBuf::from(args.next().ok_or(usage)?);
    let (mut chord, mut z0, mut z1, mut tol, mut stations) = (1.0, -0.5, 0.5, 1e-6, 64usize);
    let mut te_thickness: Option<f64> = None;
    while let Some(key) = args.next() {
        let value = args.next().ok_or(usage)?;
        match key.as_str() {
            "--chord" => chord = value.parse()?,
            "--z0" => z0 = value.parse()?,
            "--z1" => z1 = value.parse()?,
            "--tol" => tol = value.parse()?,
            "--stations" => stations = value.parse()?,
            "--te-thickness" => te_thickness = Some(value.parse()?),
            _ => return Err(format!("unknown option {key}\n{usage}").into()),
        }
    }

    let (section, what) = if let Some(code) = source.strip_prefix("naca:") {
        let naca = Naca4::parse(code).ok_or("NACA designation must have 4 digits")?;
        (
            naca4_section(naca, stations, tol),
            format!("NACA {code}, sharp trailing edge"),
        )
    } else if let Some(path) = source.strip_prefix("table:") {
        let o = Ordinates::parse_columns(&std::fs::read_to_string(path)?)?;
        let te = if o.sharp_trailing_edge() {
            "sharp"
        } else {
            "blunt"
        };
        let n = (o.upper.len(), o.lower.len());
        (
            o.section(tol),
            format!("table {path}: {} + {} points, {te} trailing edge", n.0, n.1),
        )
    } else if source == "circle" {
        // corners on the circle, so many that the chords stay within `tol` of it: a sagitta
        // r (1 - cos(pi / n)) <= tol, n a multiple of 8 (the section is symmetric about both
        // axes and the diagonals), counter-clockwise from the rear point
        let r = 0.5;
        let n = (std::f64::consts::PI / (1.0 - tol / r).acos() / 8.0).ceil() as usize * 8;
        let section = (0..n)
            .map(|k| {
                let phi = std::f64::consts::TAU * k as f64 / n as f64;
                (r + r * phi.cos(), r * phi.sin())
            })
            .collect();
        (section, format!("circle of diameter 1 chord, {n} corners"))
    } else {
        return Err(usage.into());
    };

    let (section, what) = match te_thickness {
        None => (section, what),
        Some(t) => {
            let (cut, x_cut) = cut_trailing_edge(&section, t)?;
            let what = format!(
                "{what}; trailing edge cut at x = {x_cut:.6} chord to a base {t} chord high"
            );
            (cut, what)
        }
    };
    let mesh = extrude(&section, chord, z0, z1)?;
    write_stl_binary(&out, &mesh)?;

    // read back what was written (coordinates are now f32) and check it
    let loaded = load_mesh(&out, &LoadOptions::default())?;
    let d = loaded.mesh.diagnostics();
    let xs = section.iter().map(|p| p.0);
    let ys = section.iter().map(|p| p.1);
    let shortest = (0..section.len())
        .map(|i| {
            let (a, b) = (section[i], section[(i + 1) % section.len()]);
            (a.0 - b.0).hypot(a.1 - b.1)
        })
        .fold(f64::INFINITY, f64::min);
    let area = signed_area(&section);
    println!("{what}");
    println!(
        "section: {} points, area {:.6e} chord^2, x {:.6} .. {:.6}, y {:.6} .. {:.6}, \
         shortest edge {:.2e} chord, tolerance {:.1e} chord",
        section.len(),
        area,
        xs.clone().fold(f64::INFINITY, f64::min),
        xs.fold(f64::NEG_INFINITY, f64::max),
        ys.clone().fold(f64::INFINITY, f64::min),
        ys.fold(f64::NEG_INFINITY, f64::max),
        shortest,
        tol
    );
    println!(
        "wing: chord {chord} m, span z {z0} .. {z1} m, {} triangles; file {} ({} bytes)",
        mesh.triangles.len(),
        out.display(),
        std::fs::metadata(&out)?.len()
    );
    println!(
        "read back: closed and oriented {}, volume {:.6e} m^3 (section area x chord^2 x span \
         = {:.6e})",
        d.is_closed_oriented(),
        d.signed_volume,
        area * chord * chord * (z1 - z0)
    );
    if !d.is_closed_oriented() || d.signed_volume <= 0.0 {
        return Err(format!("the written mesh is not closed and outward: {d}").into());
    }
    Ok(())
}
