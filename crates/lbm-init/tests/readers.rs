//! The file readers: every encoding a `.vtu` can have, legacy `.vtk`, tables, and the
//! files the solver writes with `lbm-io`.

mod common;

use common::files::{self, Encoding, Grid, VtuStyle};
use common::{Rng, scratch};
use lbm_core::PATCH_CELLS;
use lbm_init::{
    CELL_VOLUME, Column, Conditions, CsvOptions, FieldMap, InitError, InitOptions, InterpOptions,
    Model, PointCloud, Target, initialize, parse_csv, parse_vtk, read_csv, read_vtk,
};
use lbm_io::vtk::PointPrecision;
use lbm_io::{CellArray, FieldView, PatchGeom, PatchSet, VtuOptions, write_vtu};

/// A hexahedron, a tetrahedron, a wedge and a pyramid with data on points and cells.
fn mixed_grid(rng: &mut Rng) -> Grid {
    let mut points = Vec::new();
    for k in 0..2 {
        for j in 0..2 {
            for i in 0..3 {
                points.push([
                    f64::from(i) + 0.1 * rng.uniform(),
                    f64::from(j) + 0.1 * rng.uniform(),
                    f64::from(k) + 0.1 * rng.uniform(),
                ]);
            }
        }
    }
    points.push([0.5, 0.5, 2.0]);
    let cells = vec![
        (files::VTK_HEXAHEDRON, vec![0, 1, 4, 3, 6, 7, 10, 9]),
        (files::VTK_TETRA, vec![1, 2, 4, 7]),
        (files::VTK_WEDGE, vec![2, 5, 4, 8, 11, 10]),
        (files::VTK_PYRAMID, vec![6, 7, 10, 9, 12]),
    ];
    let n = points.len();
    let mut column = |name: &str, components: usize, tuples: usize| Column {
        name: name.to_string(),
        components,
        data: (0..tuples * components)
            .map(|_| 300.0 * rng.uniform())
            .collect(),
    };
    let mut point_data = vec![
        column("p", 1, n),
        column("U", 3, n),
        column("mean velocity", 6, n),
    ];
    point_data[0].data[3] = f64::NAN;
    let cell_data = vec![
        column("rho", 1, 4),
        column("U", 3, 4),
        column("a<b&c", 2, 4),
    ];
    Grid {
        points,
        cells,
        point_data,
        cell_data,
    }
}

fn round(v: f64, single: bool) -> f64 {
    if single { f64::from(v as f32) } else { v }
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Checks what the reader returns against the grid that was written, value by value.
fn check(data: &lbm_init::VtkData, grids: &[&Grid], single: bool, what: &str) {
    let points: Vec<[f64; 3]> = grids.iter().flat_map(|g| g.points.clone()).collect();
    assert_eq!(data.points.points.len(), points.len(), "{what}: points");
    for (a, b) in data.points.points.iter().zip(&points) {
        for k in 0..3 {
            assert!(
                same(a[k], round(b[k], single)),
                "{what}: point {a:?} vs {b:?}"
            );
        }
    }
    let compare = |got: &PointCloud, pick: &dyn Fn(&Grid) -> &Vec<Column>, kind: &str| {
        for (c, first) in pick(grids[0]).iter().enumerate() {
            let column = got
                .column(&first.name)
                .unwrap_or_else(|| panic!("{what}: no {kind} `{}`", first.name));
            assert_eq!(
                column.components, first.components,
                "{what}: {kind} `{}`",
                first.name
            );
            let want: Vec<f64> = grids.iter().flat_map(|g| pick(g)[c].data.clone()).collect();
            assert_eq!(
                column.data.len(),
                want.len(),
                "{what}: {kind} `{}`",
                first.name
            );
            for (a, b) in column.data.iter().zip(&want) {
                assert!(
                    same(*a, round(*b, single)),
                    "{what}: {kind} `{}`: {a} vs {b}",
                    first.name
                );
            }
        }
    };
    compare(&data.points, &|g| &g.point_data, "point array");
    compare(&data.cells, &|g| &g.cell_data, "cell array");
    // Cell centres: the mean of the cell's points as read.
    let mut cell = 0;
    for g in grids {
        for (_, ids) in &g.cells {
            let mut c = [0.0; 3];
            for &i in ids {
                for k in 0..3 {
                    c[k] += round(g.points[i][k], single);
                }
            }
            for k in 0..3 {
                let want = c[k] * (1.0 / ids.len() as f64);
                assert!(
                    same(data.cells.points[cell][k], want),
                    "{what}: centre of cell {cell}"
                );
            }
            cell += 1;
        }
    }
    assert_eq!(data.cells.points.len(), cell, "{what}: cells");
}

#[test]
fn vtu_in_every_encoding() {
    let mut rng = Rng(11);
    let grid = mixed_grid(&mut rng);
    let second = mixed_grid(&mut rng);
    let mut variants = 0;
    for encoding in [
        Encoding::Ascii,
        Encoding::Inline,
        Encoding::AppendedRaw,
        Encoding::AppendedBase64,
    ] {
        for wide_header in [false, true] {
            for compress in [None, Some(64), Some(32768)] {
                for big_endian in [false, true] {
                    for single in [false, true] {
                        let style = VtuStyle {
                            encoding,
                            wide_header,
                            compress,
                            big_endian,
                            single,
                        };
                        let what = format!("{style:?}");
                        let one = files::vtu(&[&grid], style);
                        check(
                            &parse_vtk(&one, "one.vtu").unwrap(),
                            &[&grid],
                            single,
                            &what,
                        );
                        let two = files::vtu(&[&grid, &second], style);
                        check(
                            &parse_vtk(&two, "two.vtu").unwrap(),
                            &[&grid, &second],
                            single,
                            &what,
                        );
                        variants += 1;
                    }
                }
            }
        }
    }
    println!(
        "{variants} variants of a .vtu file (ASCII, inline base64, appended raw, appended base64; \
         header UInt32 / UInt64; uncompressed, zlib in 64-byte blocks, zlib in one block; little / \
         big endian; Float64 / Float32), each with one and with two pieces: all values, cell \
         centres and array shapes identical bit for bit"
    );
    // Volumes of the cells of the unperturbed grid.
    let mut plain = mixed_grid(&mut Rng(0));
    for (i, p) in plain.points.iter_mut().enumerate().take(12) {
        *p = [(i % 3) as f64, ((i / 3) % 2) as f64, (i / 6) as f64];
    }
    let data = parse_vtk(
        &files::vtu(&[&plain], VtuStyle::appended_raw()),
        "plain.vtu",
    )
    .unwrap();
    let volumes = &data.cells.column(CELL_VOLUME).unwrap().data;
    let expected = [1.0, 1.0 / 6.0, 0.5, 1.0 / 3.0];
    println!(
        "    cell volumes of hexahedron, tetrahedron, wedge, pyramid: {volumes:?} (expected {expected:?}, tolerance 1e-14)"
    );
    for (v, e) in volumes.iter().zip(expected) {
        assert!((v - e).abs() < 1e-14);
    }
}

#[test]
fn legacy_vtk_ascii_and_binary() {
    let grid = mixed_grid(&mut Rng(12));
    for binary in [false, true] {
        for version5 in [false, true] {
            let bytes = files::legacy(&grid, binary, version5);
            let what = format!(
                "legacy {} version {}",
                if binary { "BINARY" } else { "ASCII" },
                if version5 { "5.1" } else { "3.0" }
            );
            let data = parse_vtk(&bytes, "grid.vtk").unwrap();
            check(&data, &[&grid], false, &what);
            assert!(data.cells.column(CELL_VOLUME).is_some());
            println!(
                "{what}: {} bytes, all values identical bit for bit",
                bytes.len()
            );
        }
    }
}

#[test]
fn damaged_files_give_errors() {
    let grid = mixed_grid(&mut Rng(13));
    let raw = files::vtu(&[&grid], VtuStyle::appended_raw());
    let zipped = files::vtu(
        &[&grid],
        VtuStyle {
            compress: Some(64),
            ..VtuStyle::appended_raw()
        },
    );
    let inline = files::vtu(
        &[&grid],
        VtuStyle {
            encoding: Encoding::Inline,
            ..VtuStyle::appended_raw()
        },
    );
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let mut cases: Vec<(&str, Vec<u8>)> = vec![
        ("cut in the appended data", raw[..raw.len() - 300].to_vec()),
        (
            "cut in the compressed data",
            zipped[..zipped.len() * 2 / 3].to_vec(),
        ),
        ("cut in the header", raw[..200].to_vec()),
        (
            "header_type removed",
            text(&raw)
                .replace(" header_type=\"UInt64\"", "")
                .into_bytes(),
        ),
        (
            "other compressor",
            text(&zipped)
                .replace("vtkZLibDataCompressor", "vtkLZ4DataCompressor")
                .into_bytes(),
        ),
        (
            "poly data",
            text(&raw)
                .replace("type=\"UnstructuredGrid\"", "type=\"PolyData\"")
                .into_bytes(),
        ),
        (
            "not base64",
            text(&inline)
                .replacen(
                    "format=\"binary\">\n          ",
                    "format=\"binary\">\n          !!",
                    1,
                )
                .into_bytes(),
        ),
        ("not a VTK file", b"hello".to_vec()),
        ("empty", Vec::new()),
    ];
    let legacy = files::legacy(&grid, true, false);
    cases.push(("legacy cut", legacy[..legacy.len() / 2].to_vec()));
    cases.push((
        "legacy structured points",
        text(&files::legacy(&grid, false, false))
            .replace("UNSTRUCTURED_GRID", "STRUCTURED_POINTS")
            .into_bytes(),
    ));
    for (what, bytes) in cases {
        match parse_vtk(&bytes, "bad") {
            Err(e) => println!("{what}: {e}"),
            Ok(_) => panic!("{what}: read without an error"),
        }
    }
    assert!(matches!(
        read_vtk(&scratch("missing").join("nothing.vtu")),
        Err(InitError::Io { .. })
    ));
}

/// A damaged byte at every second position and a cut at every second length of small
/// files of each kind: the reader returns a result or an error and never panics or asks
/// for memory the file cannot fill.
#[test]
fn readers_survive_any_damaged_byte() {
    let grid = mixed_grid(&mut Rng(17));
    let style = |encoding, compress| VtuStyle {
        encoding,
        compress,
        ..VtuStyle::appended_raw()
    };
    let files: Vec<(&str, Vec<u8>)> = vec![
        (
            "vtu appended raw",
            files::vtu(&[&grid], style(Encoding::AppendedRaw, None)),
        ),
        (
            "vtu appended raw + zlib",
            files::vtu(&[&grid], style(Encoding::AppendedRaw, Some(64))),
        ),
        (
            "vtu inline base64 + zlib",
            files::vtu(&[&grid], style(Encoding::Inline, Some(64))),
        ),
        (
            "vtu appended base64",
            files::vtu(&[&grid], style(Encoding::AppendedBase64, None)),
        ),
        (
            "vtu ASCII",
            files::vtu(&[&grid], style(Encoding::Ascii, None)),
        ),
        ("legacy BINARY 5.1", files::legacy(&grid, true, true)),
        ("legacy ASCII 3.0", files::legacy(&grid, false, false)),
    ];
    println!("    file                        bytes   damaged copies   read   refused");
    for (what, bytes) in files {
        let (mut read, mut refused) = (0, 0);
        let mut attempt = |copy: &[u8]| match parse_vtk(copy, "damaged") {
            Ok(_) => read += 1,
            Err(_) => refused += 1,
        };
        for at in (0..bytes.len()).step_by(2) {
            for mask in [0x01u8, 0xff] {
                let mut copy = bytes.clone();
                copy[at] ^= mask;
                attempt(&copy);
            }
            attempt(&bytes[..at]);
        }
        let copies = 3 * bytes.len().div_ceil(2);
        println!(
            "    {what:<26} {:>6}   {copies:>14}   {read:>4}   {refused:>7}",
            bytes.len()
        );
        assert_eq!(read + refused, copies);
    }
}

#[test]
fn csv_round_trip() {
    let mut rng = Rng(14);
    let n = 2000;
    let cloud = PointCloud {
        points: (0..n)
            .map(|_| [rng.uniform(), 3.0 * rng.uniform(), 1e-3 * rng.uniform()])
            .collect(),
        columns: vec![
            Column {
                name: "p".to_string(),
                components: 1,
                data: (0..n).map(|_| 101325.0 + 50.0 * rng.uniform()).collect(),
            },
            Column {
                name: "U".to_string(),
                components: 3,
                data: (0..3 * n).map(|_| 30.0 * rng.uniform()).collect(),
            },
        ],
    };
    let dir = scratch("csv");
    for delimiter in [',', ';', '\t', ' '] {
        let path = dir.join("cloud.csv");
        std::fs::write(&path, files::csv(&cloud, delimiter)).unwrap();
        let read = read_csv(&path, &CsvOptions::default()).unwrap();
        assert_eq!(read.points, cloud.points);
        assert_eq!(read.column("p").unwrap().data, cloud.columns[0].data);
        for k in 0..3 {
            let name = format!("U:{k}");
            let want: Vec<f64> = cloud.columns[1]
                .data
                .iter()
                .skip(k)
                .step_by(3)
                .copied()
                .collect();
            assert_eq!(read.column(&name).unwrap().data, want);
        }
    }
    println!(
        "table of {n} points with a scalar and a vector, separated by comma, semicolon, tab and blank: read back bit for bit"
    );
    assert!(
        parse_csv("x,y,z\n", "empty.csv", &CsvOptions::default())
            .unwrap()
            .is_empty()
    );
}

/// A two-level patch set as the solver writes it: 2 x 2 x 1 coarse patches of cell size
/// 0.25 m, the first refined into eight patches of cell size 0.125 m and hidden.
fn two_levels() -> (Vec<PatchGeom>, Vec<bool>) {
    let mut patches = Vec::new();
    for j in 0..2 {
        for i in 0..2 {
            patches.push(PatchGeom {
                origin: [f64::from(i), f64::from(j), 0.0],
                dx: 0.25,
                level: 0,
            });
        }
    }
    for k in 0..2 {
        for j in 0..2 {
            for i in 0..2 {
                patches.push(PatchGeom {
                    origin: [0.5 * f64::from(i), 0.5 * f64::from(j), 0.5 * f64::from(k)],
                    dx: 0.125,
                    level: 1,
                });
            }
        }
    }
    let mut hidden = vec![false; patches.len()];
    hidden[0] = true;
    (patches, hidden)
}

#[test]
fn files_of_the_solver_are_read_back() {
    let dir = scratch("solver-vtu");
    let (patches, hidden) = two_levels();
    let n = patches.len();
    let mut rng = Rng(15);
    // The macroscopic buffer M of the solver: M[(p * 4 + k) * 64 + c].
    let macros: Vec<f64> = (0..n * 4 * PATCH_CELLS)
        .map(|_| 0.01 * rng.uniform())
        .collect();
    let (rho0, speed) = (1.2, 340.0);
    let set = PatchSet::new(&patches).with_hidden(&hidden);
    for (compression, precision) in [
        (Some(1), PointPrecision::Auto),
        (None, PointPrecision::F64),
        (Some(6), PointPrecision::F32),
    ] {
        let arrays = [
            CellArray::new(
                "density",
                FieldView::blocks(&macros[..], 4, 0, 1).scaled(rho0, rho0),
            ),
            CellArray::new(
                "velocity",
                FieldView::blocks(&macros[..], 4, 1, 3).scaled(speed, 0.0),
            )
            .as_f32(),
        ];
        let options = VtuOptions {
            compression,
            // Small blocks, so every array spans several of them.
            block_size: 1024,
            point_precision: precision,
            level_array: true,
            ..VtuOptions::default()
        };
        let path = dir.join("fields.vtu");
        let summary = write_vtu(&path, &set, &arrays, &options).unwrap();
        let data = read_vtk(&path).unwrap();
        assert_eq!(data.cells.len() as u64, summary.cells);
        assert_eq!(data.points.len() as u64, summary.points);
        let density = &data.cells.column("density").unwrap().data;
        let velocity = &data.cells.column("velocity").unwrap().data;
        let level = &data.cells.column("level").unwrap().data;
        let volume = &data.cells.column(CELL_VOLUME).unwrap().data;
        let (mut worst_center, mut worst_volume, mut i) = (0.0f64, 0.0f64, 0);
        for (p, geom) in patches.iter().enumerate() {
            if hidden[p] {
                continue;
            }
            for c in 0..PATCH_CELLS {
                let center = geom.cell_center(c);
                for k in 0..3 {
                    worst_center = worst_center.max((data.cells.points[i][k] - center[k]).abs());
                }
                worst_volume = worst_volume.max((volume[i] / geom.dx.powi(3) - 1.0).abs());
                let m = |k: usize| macros[(p * 4 + k) * PATCH_CELLS + c];
                assert_eq!(density[i], m(0) * rho0 + rho0);
                for k in 0..3 {
                    assert_eq!(velocity[3 * i + k], f64::from((m(1 + k) * speed) as f32));
                }
                assert_eq!(level[i], f64::from(geom.level));
                i += 1;
            }
        }
        assert_eq!(i, data.cells.len());
        println!(
            "lbm-io .vtu, compression {compression:?}, points {precision:?}: {} cells of two levels read \
             back; density (Float64) and velocity (Float32) identical; cell centres off by at most \
             {worst_center:.1e} m, cell volumes by {worst_volume:.1e} relative (tolerances 1e-7 m, 1e-6)",
            data.cells.len()
        );
        assert!(worst_center < 1e-7 && worst_volume < 1e-6);
    }
}

/// The path of a restart from an output file: the solver's fields in physical units go
/// into a `.vtu`, come back through the reader and the conditions, and land on the same
/// cells.
#[test]
fn output_file_of_the_solver_restarts_the_same_cells() {
    let dir = scratch("solver-restart");
    // 4 x 4 x 2 patches of cell size 2 mm; lattice speed 1000 m/s, density 1.2 kg/m^3.
    let (dx, speed, rho0) = (0.002, 1000.0, 1.2);
    let mut origins = Vec::new();
    let mut patches = Vec::new();
    for k in 0..2 {
        for j in 0..4 {
            for i in 0..4 {
                origins.push([4 * i, 4 * j, 4 * k]);
                patches.push(PatchGeom {
                    origin: [
                        4.0 * dx * f64::from(i),
                        4.0 * dx * f64::from(j),
                        4.0 * dx * f64::from(k),
                    ],
                    dx,
                    level: 0,
                });
            }
        }
    }
    let target = Target::from_patches(&origins, [0.0; 3], dx);
    let mut rng = Rng(16);
    let n = patches.len();
    let mut macros = vec![0.0f64; n * 4 * PATCH_CELLS];
    for (i, m) in macros.iter_mut().enumerate() {
        let k = (i / PATCH_CELLS) % 4;
        *m = if k == 0 {
            1e-3 * rng.uniform()
        } else {
            0.05 * rng.uniform()
        };
    }
    let set = PatchSet::new(&patches);
    let pressure_scale = rho0 * speed * speed / 3.0;
    println!(
        "restart from an output file on the same {} cells (dx = 2 mm, dx/dt = 1000 m/s, rho0 = 1.2 kg/m^3)",
        target.len()
    );
    println!(
        "    file holds                               largest error of drho   of u (lattice units)"
    );
    for (name, single, use_pressure) in [
        ("density Float64, velocity Float64", false, false),
        ("density Float32, velocity Float32", true, false),
        ("pressure Float32, velocity Float32", true, true),
    ] {
        fn precision(a: CellArray<'_>, single: bool) -> CellArray<'_> {
            if single { a.as_f32() } else { a }
        }
        let convert = |a| precision(a, single);
        let arrays = [
            convert(CellArray::new(
                "density",
                FieldView::blocks(&macros[..], 4, 0, 1).scaled(rho0, rho0),
            )),
            convert(CellArray::new(
                "pressure",
                FieldView::blocks(&macros[..], 4, 0, 1).scaled(pressure_scale, 0.0),
            )),
            convert(CellArray::new(
                "velocity",
                FieldView::blocks(&macros[..], 4, 1, 3).scaled(speed, 0.0),
            )),
        ];
        let path = dir.join("restart.vtu");
        write_vtu(
            &path,
            &set,
            &arrays,
            &VtuOptions {
                point_precision: PointPrecision::F64,
                ..VtuOptions::default()
            },
        )
        .unwrap();
        let map = if use_pressure {
            FieldMap::solver_output()
        } else {
            FieldMap {
                density: Some("density".to_string()),
                velocity: vec!["velocity".to_string()],
                volume: Some(CELL_VOLUME.to_string()),
                ..FieldMap::default()
            }
        };
        let cloud = read_vtk(&path).unwrap().pick(&map).unwrap();
        let conditions = Conditions {
            source_density: rho0,
            lattice_speed: speed,
            ..Conditions::default()
        };
        let source = conditions.apply(&cloud, &map).unwrap();
        let options = InitOptions {
            interp: InterpOptions::default(),
            model: Model::new(1e-3, 0.6),
            equilibrium_only: false,
        };
        let state = initialize(&source, &target, &options).unwrap();
        assert_eq!(
            state.summary.counts.copied,
            target.len(),
            "{:?}",
            state.summary.counts
        );
        let (_, m) = state.to_patch_major().unwrap();
        let (mut e_rho, mut e_u) = (0.0f64, 0.0f64);
        for (i, (a, b)) in m.iter().zip(&macros).enumerate() {
            if (i / PATCH_CELLS).is_multiple_of(4) {
                e_rho = e_rho.max((a - b).abs());
            } else {
                e_u = e_u.max((a - b).abs());
            }
        }
        println!("    {name:<40} {e_rho:>21.2e}   {e_u:.2e}");
        let (tol_rho, tol_u) = match (single, use_pressure) {
            (false, _) => (1e-15, 1e-16),
            (true, false) => (1.5e-7, 5e-9),
            (true, true) => (1e-10, 5e-9),
        };
        assert!(e_rho < tol_rho && e_u < tol_u, "{e_rho} {e_u}");
        let d = state.summary.relative_differences().unwrap();
        assert!(
            d[0].abs() < 1e-6 && d[1] < 1e-4 && d[2].abs() < 1e-4,
            "{d:?}"
        );
    }
    println!(
        "    tolerances: 1e-15 / 1e-16 in double precision; 1.5e-7 / 5e-9 with a Float32 density; 1e-10 / 5e-9 with a Float32 pressure"
    );
}
