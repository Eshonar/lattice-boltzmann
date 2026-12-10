//! `.vtu` and `.pvd` files: written here, read back by `check_vtu.py`, which parses the
//! file the way a VTK reader does and shares no code with the writer.

mod common;

use std::ffi::OsStr;
use std::time::Instant;

use common::{EMPTY_PATCH, Scene, run_script, scratch, two_level_scene};
use lbm_core::PATCH_CELLS;
use lbm_io::vtk::{PointPrecision, VtkError};
use lbm_io::{
    CellArray, CellMask, FieldError, FieldView, PatchGeom, PatchSet, PvdIndex, VtuOptions,
    write_vtu,
};

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

/// Extra per-cell buffers besides the macroscopic block of the scene.
struct Extra {
    temperature: Vec<f32>,
    wind: Vec<f32>,
    cell_id: Vec<i32>,
    owner: Vec<i32>,
}

fn extra(scene: &Scene) -> Extra {
    let n = scene.patches.len();
    Extra {
        temperature: (0..n * PATCH_CELLS)
            .map(|i| 250.0 + 0.125 * i as f32)
            .collect(),
        wind: (0..n * 3 * PATCH_CELLS).map(|i| (i as f32).sin()).collect(),
        cell_id: (0..n * PATCH_CELLS).map(|i| i as i32 - 100).collect(),
        owner: (0..n).map(|p| (p % 3) as i32 - 1).collect(),
    }
}

/// Writes the scene with every kind of array, then has the Python reader compare the
/// file with values computed here cell by cell.
fn write_and_check(name: &str, options: &VtuOptions, point_type: &str, index_type: &str) {
    let dir = scratch(name);
    let mut scene = two_level_scene();
    // Values a bit-exact copy must preserve.
    let special = 2 * 4 * PATCH_CELLS;
    scene.macros[special + 5] = f64::from_bits(0x7ff8_0000_0000_1234);
    scene.macros[special + 6] = -0.0;
    scene.macros[special + 7] = f64::MIN_POSITIVE / 2.0;
    scene.macros[special + 8] = f64::NEG_INFINITY;
    let extra = extra(&scene);

    let set = PatchSet::new(&scene.patches)
        .with_hidden(&scene.hidden)
        .with_mask(CellMask::skip_inactive(&scene.flags));
    let arrays = [
        CellArray::new("delta_rho", FieldView::blocks(&scene.macros[..], 4, 0, 1)),
        CellArray::new(
            "density",
            FieldView::blocks(&scene.macros[..], 4, 0, 1).scaled(1.2, 1.2),
        ),
        CellArray::new(
            "velocity",
            FieldView::blocks(&scene.macros[..], 4, 1, 3).scaled(20.0, 0.0),
        )
        .as_f32(),
        CellArray::new("flags", FieldView::scalar(&scene.flags[..])),
        CellArray::new("cell_id", FieldView::scalar(&extra.cell_id[..])),
        CellArray::new("owner", FieldView::per_patch(&extra.owner[..])),
        CellArray::new(
            "temperature",
            FieldView::scalar(&extra.temperature[..]).scaled(1.0, -273.15),
        ),
        CellArray::new("wind", FieldView::vector(&extra.wind[..])),
    ];
    let path = dir.join("scene.vtu");
    let summary = write_vtu(&path, &set, &arrays, options).unwrap();

    // What the file must contain, computed without the writer.
    let cells = scene.visible_cells();
    let m = |p: usize, k: usize, c: usize| scene.macros[(p * 4 + k) * PATCH_CELLS + c];
    let mut delta_rho = Vec::new();
    let mut density = Vec::new();
    let mut velocity = Vec::new();
    let mut flags = Vec::new();
    let mut cell_id = Vec::new();
    let mut owner = Vec::new();
    let mut temperature = Vec::new();
    let mut wind = Vec::new();
    let mut level = Vec::new();
    let mut centers = Vec::new();
    let mut sizes = Vec::new();
    for &(p, c) in &cells {
        delta_rho.extend(m(p, 0, c).to_le_bytes());
        density.extend((m(p, 0, c) * 1.2 + 1.2).to_le_bytes());
        for k in 0..3 {
            velocity.extend(((m(p, 1 + k, c) * 20.0 + 0.0) as f32).to_le_bytes());
            wind.extend(extra.wind[(p * 3 + k) * PATCH_CELLS + c].to_le_bytes());
        }
        flags.push(scene.flags[p * PATCH_CELLS + c]);
        cell_id.extend(extra.cell_id[p * PATCH_CELLS + c].to_le_bytes());
        owner.extend(extra.owner[p].to_le_bytes());
        let t = f64::from(extra.temperature[p * PATCH_CELLS + c]) - 273.15;
        temperature.extend((t as f32).to_le_bytes());
        level.push(scene.patches[p].level);
        centers.push(scene.patches[p].cell_center(c).to_vec());
        sizes.push(scene.patches[p].dx);
    }
    let patches_written = scene.patches.len() - 2;
    let array = |name: &str, kind: &str, components: usize, bytes: &[u8]| serde_json::json!({ "name": name, "type": kind, "components": components, "hex": hex(bytes) });
    let mut expected_arrays = vec![
        array("delta_rho", "Float64", 1, &delta_rho),
        array("density", "Float64", 1, &density),
        array("velocity", "Float32", 3, &velocity),
        array("flags", "UInt8", 1, &flags),
        array("cell_id", "Int32", 1, &cell_id),
        array("owner", "Int32", 1, &owner),
        array("temperature", "Float32", 1, &temperature),
        array("wind", "Float32", 3, &wind),
    ];
    if options.level_array {
        expected_arrays.push(array("level", "UInt8", 1, &level));
    }
    let expect = serde_json::json!({
        "points": patches_written * 125,
        "cells": cells.len(),
        "compressed": options.compression.is_some(),
        "point_type": point_type,
        "index_type": index_type,
        "time": options.time,
        "step": options.step,
        "arrays": expected_arrays,
        "centers": centers,
        "sizes": sizes,
    });
    let expect_path = dir.join("expect.json");
    std::fs::write(&expect_path, serde_json::to_vec(&expect).unwrap()).unwrap();

    assert_eq!(summary.cells, cells.len() as u64);
    assert_eq!(summary.patches, patches_written as u64);
    assert_eq!(summary.points, patches_written as u64 * 125);
    assert_eq!(summary.bytes, std::fs::metadata(&path).unwrap().len());
    assert!(
        !dir.join("scene.vtu.tmp").exists(),
        "the temporary file was left behind"
    );

    let report = run_script(
        "check_vtu.py",
        &[OsStr::new("vtu"), path.as_os_str(), expect_path.as_os_str()],
    );
    let report: serde_json::Value = serde_json::from_str(report.trim()).unwrap();
    println!("{name}: {report}");
    assert_eq!(report["ok"], true);
    assert_eq!(report["cells"], cells.len());
    assert_eq!(
        report["points_used"],
        patches_written * 125 - unused_points(&scene)
    );
    assert_eq!(report["file_bytes"], summary.bytes);
}

/// Points of written patches that no written cell touches, because the cells around
/// them are inactive.
fn unused_points(scene: &Scene) -> usize {
    let mut unused = 0;
    for p in 0..scene.patches.len() {
        if scene.hidden[p] || p == EMPTY_PATCH {
            continue;
        }
        for point in 0..125 {
            let (i, j, k) = (point % 5, point / 5 % 5, point / 25);
            let mut touched = false;
            for c in 0..PATCH_CELLS {
                let (x, y, z) = (c % 4, c / 4 % 4, c / 16);
                let near =
                    (x == i || x + 1 == i) && (y == j || y + 1 == j) && (z == k || z + 1 == k);
                if near && scene.flags[p * PATCH_CELLS + c] != lbm_core::FLAG_INACTIVE {
                    touched = true;
                }
            }
            if !touched {
                unused += 1;
            }
        }
    }
    unused
}

#[test]
fn raw_file_is_read_back_by_the_python_reader() {
    let options = VtuOptions {
        compression: None,
        level_array: true,
        time: Some(0.125),
        step: Some(42),
        ..VtuOptions::default()
    };
    write_and_check("vtu_raw", &options, "Float32", "Int32");
}

#[test]
fn compressed_file_is_read_back_by_the_python_reader() {
    // Blocks of 1 KiB: every array but the smallest spans several blocks and ends with
    // a partial one.
    let options = VtuOptions {
        compression: Some(6),
        block_size: 1024,
        level_array: true,
        time: Some(3.5e-4),
        step: Some(7),
        ..VtuOptions::default()
    };
    write_and_check("vtu_zlib", &options, "Float32", "Int32");
}

#[test]
fn wide_indices_and_double_points_are_read_back() {
    let options = VtuOptions {
        compression: Some(1),
        block_size: 4096,
        point_precision: PointPrecision::F64,
        wide_indices: true,
        ..VtuOptions::default()
    };
    write_and_check("vtu_wide", &options, "Float64", "Int64");
    let options = VtuOptions {
        compression: None,
        point_precision: PointPrecision::F64,
        wide_indices: true,
        ..VtuOptions::default()
    };
    write_and_check("vtu_wide_raw", &options, "Float64", "Int64");
}

#[test]
fn points_switch_to_double_precision_far_from_the_origin() {
    // A cell of 1e-4 at x = 1000: single precision resolves 6e-5 there.
    let dir = scratch("vtu_far");
    let patches = [PatchGeom {
        origin: [1000.0, 0.0, 0.0],
        dx: 1.0e-4,
        level: 5,
    }];
    let values: Vec<f64> = (0..PATCH_CELLS).map(|c| c as f64).collect();
    let set = PatchSet::new(&patches);
    let arrays = [CellArray::new("value", FieldView::scalar(&values[..]))];
    let options = VtuOptions {
        compression: None,
        ..VtuOptions::default()
    };
    let path = dir.join("far.vtu");
    write_vtu(&path, &set, &arrays, &options).unwrap();
    let mut bytes = Vec::new();
    for v in &values {
        bytes.extend(v.to_le_bytes());
    }
    let centers: Vec<Vec<f64>> = (0..PATCH_CELLS)
        .map(|c| patches[0].cell_center(c).to_vec())
        .collect();
    let expect = serde_json::json!({
        "points": 125, "cells": 64, "compressed": false,
        "point_type": "Float64", "index_type": "Int32", "time": null, "step": null,
        "arrays": [{ "name": "value", "type": "Float64", "components": 1, "hex": hex(&bytes) }],
        "centers": centers, "sizes": vec![1.0e-4; PATCH_CELLS],
    });
    let expect_path = dir.join("expect.json");
    std::fs::write(&expect_path, serde_json::to_vec(&expect).unwrap()).unwrap();
    run_script(
        "check_vtu.py",
        &[OsStr::new("vtu"), path.as_os_str(), expect_path.as_os_str()],
    );
}

#[test]
fn wrong_input_is_refused_and_leaves_no_file() {
    let dir = scratch("vtu_bad");
    let scene = two_level_scene();
    let set = PatchSet::new(&scene.patches);
    let path = dir.join("bad.vtu");
    let options = VtuOptions::default();

    // A buffer that is one patch short.
    let short = vec![0.0f64; (scene.patches.len() - 1) * PATCH_CELLS];
    let arrays = [CellArray::new("short", FieldView::scalar(&short[..]))];
    let error = write_vtu(&path, &set, &arrays, &options).unwrap_err();
    println!("short buffer   -> {error}");
    assert!(matches!(
        error,
        VtkError::Field(FieldError::Length {
            expected: 768,
            got: 704,
            ..
        })
    ));

    // Two arrays with one name, and the reserved name.
    let ok = vec![0.0f64; scene.patches.len() * PATCH_CELLS];
    let twice = [
        CellArray::new("a", FieldView::scalar(&ok[..])),
        CellArray::new("a", FieldView::scalar(&ok[..])),
    ];
    assert!(matches!(
        write_vtu(&path, &set, &twice, &options),
        Err(VtkError::BadName(_))
    ));
    let reserved = [CellArray::new("level", FieldView::scalar(&ok[..]))];
    let with_level = VtuOptions {
        level_array: true,
        ..VtuOptions::default()
    };
    assert!(matches!(
        write_vtu(&path, &set, &reserved, &with_level),
        Err(VtkError::BadName(_))
    ));

    // A flag buffer of the wrong length.
    let flags = vec![0u8; 5];
    let masked = PatchSet::new(&scene.patches).with_mask(CellMask::skip_inactive(&flags));
    let error = write_vtu(&path, &masked, &[], &options).unwrap_err();
    println!("short flags    -> {error}");
    assert!(matches!(error, VtkError::Field(FieldError::Length { .. })));

    // Options out of range.
    for bad in [
        VtuOptions {
            block_size: 1001,
            ..VtuOptions::default()
        },
        VtuOptions {
            compression: Some(12),
            ..VtuOptions::default()
        },
    ] {
        assert!(matches!(
            write_vtu(&path, &set, &[], &bad),
            Err(VtkError::BadOption(_))
        ));
    }

    let left: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert!(left.is_empty(), "files left after refused writes: {left:?}");
}

/// A grid of 2.1 million cells: the size of the raw file follows from the cell count
/// alone, and the writer's working memory does not depend on it.
#[test]
fn two_million_cells_are_streamed() {
    let dir = scratch("vtu_large");
    let side = 32usize;
    let mut patches = Vec::with_capacity(side * side * side);
    for k in 0..side {
        for j in 0..side {
            for i in 0..side {
                patches.push(PatchGeom {
                    origin: [i as f64 * 0.04, j as f64 * 0.04, k as f64 * 0.04],
                    dx: 0.01,
                    level: 0,
                });
            }
        }
    }
    let n = patches.len();
    let macros: Vec<f64> = (0..n * 4 * PATCH_CELLS)
        .map(|i| ((i % 9973) as f64 * 1.0e-4).sin() * 0.05)
        .collect();
    let set = PatchSet::new(&patches);
    let arrays = [
        CellArray::new(
            "density",
            FieldView::blocks(&macros[..], 4, 0, 1).scaled(1.0, 1.0),
        )
        .as_f32(),
        CellArray::new("velocity", FieldView::blocks(&macros[..], 4, 1, 3)).as_f32(),
    ];
    let cells = (n * PATCH_CELLS) as u64;
    let points = n as u64 * 125;
    // Uncompressed bytes of all arrays: 4 + 12 per cell of data, 12 per point,
    // 8 * 4 + 4 + 1 per cell of topology.
    let payload = cells * 16 + points * 12 + cells * 37;

    let raw = VtuOptions {
        compression: None,
        ..VtuOptions::default()
    };
    let path = dir.join("large_raw.vtu");
    let start = Instant::now();
    let summary = write_vtu(&path, &set, &arrays, &raw).unwrap();
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "raw : {} cells, {:.1} MiB in {:.3} s = {:.1} million cells/s, {:.0} MiB/s",
        summary.cells,
        summary.bytes as f64 / 1048576.0,
        seconds,
        summary.cells as f64 / seconds / 1.0e6,
        summary.bytes as f64 / 1048576.0 / seconds
    );
    assert_eq!(summary.cells, cells);
    assert_eq!(summary.points, points);
    // Six arrays, each with an 8-byte length; the rest is the XML text.
    let text = summary.bytes - payload - 6 * 8;
    assert!(text > 600 && text < 2000, "XML text is {text} bytes");

    for level in [1, 4] {
        let zlib = VtuOptions {
            compression: Some(level),
            ..VtuOptions::default()
        };
        let path = dir.join(format!("large_zlib{level}.vtu"));
        let start = Instant::now();
        let packed = write_vtu(&path, &set, &arrays, &zlib).unwrap();
        let seconds = start.elapsed().as_secs_f64();
        println!(
            "zlib level {level}: {} cells, {:.1} MiB ({:.1} % of raw) in {:.3} s = {:.1} million cells/s",
            packed.cells,
            packed.bytes as f64 / 1048576.0,
            100.0 * packed.bytes as f64 / summary.bytes as f64,
            seconds,
            packed.cells as f64 / seconds / 1.0e6
        );
        assert_eq!(packed.cells, cells);
        assert!(packed.bytes < summary.bytes / 2);
    }
}

#[test]
fn pvd_index_is_rewritten_safely() {
    let dir = scratch("pvd");
    let path = dir.join("case.pvd");
    std::fs::create_dir_all(dir.join("vtk")).unwrap();
    let touch = |name: &str| std::fs::write(dir.join("vtk").join(name), b"x").unwrap();

    let mut index = PvdIndex::create(&path);
    assert!(!path.exists(), "nothing is written before the first step");
    for step in 0..4u32 {
        let name = format!("case_{:08}.vtu", step * 100);
        touch(&name);
        let file = index.relative(&dir.join("vtk").join(&name));
        index.add(f64::from(step) * 0.25, &file).unwrap();
        // After every addition the file on disk is complete and parses.
        let report = run_script("check_vtu.py", &[OsStr::new("pvd"), path.as_os_str()]);
        let report: serde_json::Value = serde_json::from_str(report.trim()).unwrap();
        assert_eq!(
            report["entries"].as_array().unwrap().len(),
            step as usize + 1
        );
        assert!(
            report["entries"]
                .as_array()
                .unwrap()
                .iter()
                .all(|e| e["exists"] == true)
        );
        assert!(!dir.join("case.pvd.tmp").exists());
    }

    // A run continued from the checkpoint at t = 0.25 drops the later steps and goes on.
    let mut resumed = PvdIndex::open(&path).unwrap();
    assert_eq!(resumed.entries(), index.entries());
    resumed.truncate_after(0.25);
    assert_eq!(resumed.entries().len(), 2);
    resumed.add(0.5, "vtk/case_00000200.vtu").unwrap();
    // Writing a step again replaces its entry.
    resumed.add(0.5, "vtk/case_00000200.vtu").unwrap();
    let times: Vec<f64> = resumed.entries().iter().map(|e| e.time).collect();
    assert_eq!(times, [0.0, 0.25, 0.5]);
    let on_disk = PvdIndex::open(&path).unwrap();
    assert_eq!(on_disk.entries(), resumed.entries());
    assert_eq!(on_disk.entries()[2].file, "vtk/case_00000200.vtu");

    // A missing file is an empty series, not an error.
    assert!(
        PvdIndex::open(dir.join("none.pvd"))
            .unwrap()
            .entries()
            .is_empty()
    );
}
