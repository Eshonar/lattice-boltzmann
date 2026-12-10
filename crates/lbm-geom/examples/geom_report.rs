//! Prints timings of the geometry pipeline, or inspects a mesh file.
//!
//!   cargo run -p lbm-geom --release --example geom_report            timings on spheres
//!   cargo run -p lbm-geom --release --example geom_report -- FILE DX  inspect FILE on a grid of spacing DX (metres)
//!   ... -- FILE DX OUT.stl [S]   also write the wall as the grid reconstructs it (the surface
//!                                the solver computes with) to OUT.stl; S > 1 uses the curved
//!                                model with S sub-cells per direction

use std::path::Path;
use std::time::Instant;

use lbm_geom::{
    CutModel, GridFrame, LoadOptions, SignMethod, Surface, SurfaceOptions, Vec3, load_mesh, shapes,
    vec3,
};

fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / (1u64 << 53) as f64
    }
}

fn region_around(surf: &Surface, dx: f64) -> (GridFrame, [i64; 3]) {
    let b = surf.bounds().expanded(6.0 * dx);
    let ext = b.extent();
    let np = [
        (ext.x / (4.0 * dx)).ceil() as i64,
        (ext.y / (4.0 * dx)).ceil() as i64,
        (ext.z / (4.0 * dx)).ceil() as i64,
    ];
    (GridFrame::new(b.min, dx), np)
}

fn inspect(path: &str, dx: f64, wall_out: Option<(&str, u32)>) {
    let t = Instant::now();
    let loaded = match load_mesh(path, &LoadOptions::default()) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("cannot load {path}: {e}");
            std::process::exit(1);
        }
    };
    println!(
        "loaded {path} ({:?}) in {:.2} s",
        loaded.format,
        t.elapsed().as_secs_f64()
    );
    println!(
        "  triangles in file {}, after cleaning {}",
        loaded.raw_triangles,
        loaded.mesh.triangles.len()
    );
    println!("  {}", loaded.diagnostics);
    println!(
        "  volume {:.6e} m^3, area {:.6e} m^2",
        loaded.mesh.signed_volume(),
        loaded.mesh.area()
    );
    let t = Instant::now();
    let surf = Surface::new(&loaded.mesh, SurfaceOptions::default());
    println!(
        "  surface built in {:.2} s, sign method {:?}",
        t.elapsed().as_secs_f64(),
        surf.sign_method()
    );
    let (frame, np) = region_around(&surf, dx);
    for model in [CutModel::Plane, CutModel::Curved { subdivisions: 2 }] {
        let t = Instant::now();
        let s = surf.summarize_region(&frame, [0; 3], np, model);
        println!(
            "  {model:?}: {} patches in {:.2} s: {} fluid, {} solid, {} mixed; {} cut cells; wall area {:.6e} m^2",
            np[0] * np[1] * np[2],
            t.elapsed().as_secs_f64(),
            s.fluid_patches,
            s.solid_patches,
            s.mixed_patches,
            s.cut_cells,
            s.wall_area
        );
    }
    if let Some((out, sub)) = wall_out {
        let model = if sub > 1 {
            CutModel::Curved { subdivisions: sub }
        } else {
            CutModel::Plane
        };
        let t = Instant::now();
        let wall = surf.wall_mesh(&frame, [0; 3], np, model);
        println!(
            "  reconstructed wall ({model:?}): {} cells with wall, {} triangles, area {:.6e} m^2, in {:.2} s",
            wall.elements.len(),
            wall.triangles.len(),
            wall.area(),
            t.elapsed().as_secs_f64()
        );
        match lbm_geom::io::stl::write_stl_binary(Path::new(out), &wall.to_tri_mesh()) {
            Ok(()) => println!("  wrote {out}"),
            Err(e) => {
                eprintln!("cannot write {out}: {e}");
                std::process::exit(1);
            }
        }
    }
}

fn timings() {
    println!("threads: {}", rayon::current_num_threads());
    println!("triangles   build (s)   queries/s near wall (1 thread)   pseudo-normal   winding");
    for sub in [5u32, 6, 7] {
        let mesh = shapes::icosphere(Vec3::ZERO, 1.0, sub);
        let t = Instant::now();
        let pn = Surface::new(
            &mesh,
            SurfaceOptions {
                sign: Some(SignMethod::PseudoNormal),
                ..Default::default()
            },
        );
        let build = t.elapsed().as_secs_f64();
        let wn = Surface::new(
            &mesh,
            SurfaceOptions {
                sign: Some(SignMethod::Winding),
                ..Default::default()
            },
        );
        let mut next = lcg(1);
        let pts: Vec<Vec3> = (0..200_000)
            .map(|_| {
                let d = vec3(next() - 0.5, next() - 0.5, next() - 0.5).normalized();
                d * (0.95 + 0.1 * next())
            })
            .collect();
        let mut rates = [0.0; 2];
        for (k, surf) in [&pn, &wn].into_iter().enumerate() {
            let t = Instant::now();
            let mut acc = 0.0;
            for p in &pts {
                acc += surf.distance(*p);
            }
            std::hint::black_box(acc);
            rates[k] = pts.len() as f64 / t.elapsed().as_secs_f64();
        }
        println!(
            "{:9}   {build:8.3}   {:44.0}   {:.0}",
            mesh.triangles.len(),
            rates[0],
            rates[1]
        );
    }

    println!();
    println!("sphere, 327680 triangles, patches of the box around it (all threads):");
    println!("  R/dx   model      patches   mixed   cut cells   time (s)   mixed patches/s");
    let mesh = shapes::icosphere(Vec3::ZERO, 1.0, 7);
    let surf = Surface::new(&mesh, SurfaceOptions::default());
    for res in [16usize, 32, 64] {
        let dx = 1.0 / res as f64;
        let (frame, np) = region_around(&surf, dx);
        for (name, model) in [
            ("plane   ", CutModel::Plane),
            ("curved 2", CutModel::Curved { subdivisions: 2 }),
            ("curved 4", CutModel::Curved { subdivisions: 4 }),
        ] {
            let t = Instant::now();
            let s = surf.summarize_region(&frame, [0; 3], np, model);
            let dt = t.elapsed().as_secs_f64();
            println!(
                "  {res:4}   {name}   {:7}   {:5}   {:9}   {dt:8.3}   {:.0}",
                np[0] * np[1] * np[2],
                s.mixed_patches,
                s.cut_cells,
                s.mixed_patches as f64 / dt
            );
        }
    }

    println!();
    println!("the same sphere, reconstructed wall as triangles (all threads):");
    println!("  R/dx   model      cells with wall   triangles   time (s)");
    for res in [16usize, 64] {
        let dx = 1.0 / res as f64;
        let (frame, np) = region_around(&surf, dx);
        for (name, model) in [
            ("plane   ", CutModel::Plane),
            ("curved 2", CutModel::Curved { subdivisions: 2 }),
        ] {
            let t = Instant::now();
            let wall = surf.wall_mesh(&frame, [0; 3], np, model);
            println!(
                "  {res:4}   {name}   {:15}   {:9}   {:8.3}",
                wall.elements.len(),
                wall.triangles.len(),
                t.elapsed().as_secs_f64()
            );
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return timings();
    }
    let usage = || -> ! {
        eprintln!("usage: geom_report [FILE DX [OUT.stl [SUBDIVISIONS]]]");
        std::process::exit(2);
    };
    if args.len() < 2 || args.len() > 4 {
        usage();
    }
    let dx = match args[1].parse::<f64>() {
        Ok(dx) if dx > 0.0 => dx,
        _ => {
            eprintln!("DX must be a positive number, got '{}'", args[1]);
            std::process::exit(2);
        }
    };
    let sub = match args.get(3).map(|s| s.parse::<u32>()) {
        None => 1,
        Some(Ok(n)) if (1..=8).contains(&n) => n,
        Some(_) => usage(),
    };
    inspect(&args[0], dx, args.get(2).map(|out| (out.as_str(), sub)));
}
