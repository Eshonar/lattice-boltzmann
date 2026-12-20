//! The configuration schema: example cases, defaults, round trip, error messages and
//! the runtime diff.

use std::path::{Path, PathBuf};

use lbm_io::config::{
    BoundaryCondition, COMMANDED_KEYS, Config, ConfigError, Face, Field, FloatPrecision,
    FrameConfig, IgnoreReason, InitialSource, InterpolationConfig, LayerConfig, LayerKind,
    RUNTIME_KEYS, ScheduleValue, SetError, SourceData, StorageFormat, is_commanded_key,
    is_runtime_key, json_to_toml,
};
use lbm_io::{Axis, ColorRange, Colormap, FieldView, PatchGeom, PatchSet, VtuOptions, write_vtu};

/// The smallest configuration that is accepted: only the keys without a default.
const MINIMAL: &str = r#"
[case]
name = "mini"

[reference]
length = 1.0
velocity = 1.0
lattice_velocity = 0.05

[fluid]
viscosity = 1.0e-3

[domain]
min = [0.0, 0.0, 0.0]
max = [1.0, 1.0, 1.0]
dx0 = 0.0625
"#;

fn cases_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cases")
}

fn minimal() -> Config {
    Config::from_toml_str(MINIMAL).expect("the minimal configuration is valid")
}

/// `MINIMAL` with extra text appended.
fn minimal_plus(extra: &str) -> Result<Config, ConfigError> {
    Config::from_toml_str(&format!("{MINIMAL}\n{extra}"))
}

/// The single key an error is about, and the reason.
fn key_and_reason(error: &ConfigError) -> (String, String) {
    let issues = error.issues();
    assert_eq!(issues.len(), 1, "expected one issue, got: {error}");
    (issues[0].key.clone(), issues[0].reason.clone())
}

#[test]
fn example_cases_load_and_round_trip() {
    for name in ["cavity3d.toml", "flatplate.toml"] {
        let path = cases_dir().join(name);
        let config = Config::load(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let units = config.units();
        println!(
            "{name}: cells {:?}, max level {}, dt0 {:.4e} s, Re {:.4e}, lattice nu0 {:.4e}, Mach {:.3}, lints {:?}",
            config.level0_cells(),
            config.max_level(),
            units.dt0,
            units.reynolds,
            units.lattice_viscosity0,
            units.mach,
            config.lints()
        );
        // Writing the configuration out and reading it back changes nothing.
        let text = config.to_toml_string().unwrap();
        let again =
            Config::from_toml_str(&text).unwrap_or_else(|e| panic!("{name} rewritten: {e}"));
        assert_eq!(config, again, "{name} does not survive a round trip");
        // The text is stable from the first rewrite on.
        assert_eq!(text, again.to_toml_string().unwrap());
    }
}

#[test]
fn cavity_case_has_the_documented_values() {
    let config = Config::load(&cases_dir().join("cavity3d.toml")).unwrap();
    assert_eq!(config.case.name, "cavity3d");
    assert_eq!(config.level0_cells(), [64, 64, 64]);
    assert_eq!(
        config.face(Face::Zmax),
        BoundaryCondition::Wall {
            velocity: [1.0, 0.0, 0.0]
        }
    );
    assert_eq!(
        config.face(Face::Xmin),
        BoundaryCondition::Wall { velocity: [0.0; 3] }
    );
    let units = config.units();
    // dt0 = 0.05 * (1/64) / 1 and nu_lattice = nu * dt0 / dx0^2.
    assert_eq!(units.dt0, 0.05 / 64.0);
    assert!((units.reynolds - 1000.0).abs() < 1e-9);
    assert!((units.lattice_viscosity0 - 1.0e-3 * (0.05 / 64.0) * 4096.0).abs() < 1e-15);
    assert_eq!(config.fluid.bulk_viscosity_ratio, 0.6);
    assert_eq!(config.collision.wale_constant, 0.0);
    assert_eq!(config.output.slice.len(), 2);
    assert_eq!(config.output.slice[1].colormap, Colormap::Diverging);
    assert_eq!(
        config.output.slice[1].range,
        ColorRange::Fixed {
            min: -1.0,
            max: 1.0
        }
    );
    assert_eq!(config.devices.gpus, vec![0]);
    assert!(config.devices.balance.enabled);
    assert_eq!(config.devices.balance.gpu_memory_gb, Some(20.0));
    assert!(config.lints().is_empty(), "lints: {:?}", config.lints());
}

#[test]
fn flat_plate_case_has_the_documented_values() {
    let config = Config::load(&cases_dir().join("flatplate.toml")).unwrap();
    assert_eq!(config.level0_cells(), [128, 8, 32]);
    assert_eq!(config.max_level(), 3);
    assert_eq!(config.face(Face::Ymin), BoundaryCondition::Periodic {});
    assert_eq!(config.face(Face::Ymax), BoundaryCondition::Periodic {});
    // An external flow: the free stream is the motion of the frame, and the open faces
    // hold the undisturbed air of the inertial frame.
    assert_eq!(config.frame.free_stream, [10.0, 0.0, 0.0]);
    assert_eq!(config.frame.origin_velocity(), [-10.0, 0.0, 0.0]);
    assert_eq!(config.frame.angular_velocity(), [0.0; 3]);
    assert_eq!(
        config.face(Face::Xmin),
        BoundaryCondition::FarField {
            velocity: [0.0; 3],
            pressure: 0.0,
            layer: None
        }
    );
    let sponge = |thickness: f64| LayerConfig {
        kind: LayerKind::Sponge,
        thickness,
        attenuation: 1.25,
        viscosity_thickness: None,
        viscosity_added: None,
    };
    assert_eq!(
        config.face(Face::Xmax),
        BoundaryCondition::Outflow {
            pressure_gradient: 0.0,
            velocity_gradient: [0.0; 3],
            layer: Some(sponge(0.16))
        }
    );
    assert_eq!(
        config.face(Face::Zmax),
        BoundaryCondition::FarField {
            velocity: [0.0; 3],
            pressure: 0.0,
            layer: Some(sponge(0.08))
        }
    );
    assert_eq!(config.face(Face::Zmax).layer(), Some(&sponge(0.08)));
    assert_eq!(config.face(Face::Zmin).layer(), None);
    assert!(config.face(Face::Xmax).is_open() && !config.face(Face::Zmin).is_open());
    // The largest damping rate per step: attenuation * dx / thickness.
    let rate = sponge(0.16).sigma_max(config.domain.dx0);
    println!("largest damping rate of the outlet layer on level 0: {rate} per step");
    assert!((rate - 1.25 / 16.0).abs() < 1e-15);
    // One planned change: the free stream drops to 8 m/s over 0.2 s.
    assert_eq!(config.schedule.len(), 1);
    let planned = config.schedule_of("frame.free_stream");
    assert_eq!(planned.len(), 1);
    assert_eq!(planned[0].start, 1.5);
    assert_eq!(planned[0].value, ScheduleValue::Vector([8.0, 0.0, 0.0]));
    assert_eq!(config.transition_time(planned[0]), 0.2);
    assert_eq!(
        config.commanded_value("frame.free_stream"),
        Ok(ScheduleValue::Vector([10.0, 0.0, 0.0]))
    );
    assert_eq!(config.initial, None);
    assert_eq!(config.run.steady_tolerance, None);
    assert_eq!(config.output.vtk.precision, FloatPrecision::Float32);
    assert!(config.lints().is_empty(), "lints: {:?}", config.lints());
    assert_eq!(config.regrid_interval(0), 64);
    assert_eq!(config.regrid_interval(7), 64);
    assert_eq!(config.amr.sensors.wall_distance, 2.0);
    assert_eq!(config.devices.cpu_threads, 32);
    assert_eq!(config.devices.resolved_cpu_threads(), 32);
    assert_eq!(config.output.slice[1].window, Some([0.0, 0.64, 0.0, 0.08]));
    assert_eq!(config.output.slice[2].field, Field::Level);
    let units = config.units();
    assert!((units.dt0 - 1.0e-4).abs() < 1e-18);
    assert!((units.mach - 0.1 * 3f64.sqrt()).abs() < 1e-12);
}

#[test]
fn defaults_fill_everything_that_is_not_given() {
    let config = minimal();
    assert_eq!(config.case.output_dir.as_deref(), Some("runs/mini"));
    assert_eq!(config.output_dir(), Path::new("runs/mini"));
    assert_eq!(config.fluid.density, 1.0);
    assert_eq!(config.fluid.bulk_viscosity_ratio, 0.6);
    assert_eq!(config.domain.periodic, [false; 3]);
    for face in Face::ALL {
        assert_eq!(
            config.face(face),
            BoundaryCondition::Wall { velocity: [0.0; 3] }
        );
    }
    assert!(config.geometry.is_empty());
    assert_eq!(config.max_level(), 0);
    assert_eq!(config.amr.max_cells, None);
    assert_eq!(config.amr.buffer_width, 1);
    assert_eq!(config.regrid_interval(3), 0);
    assert_eq!(config.collision.sigma, 0.98);
    assert_eq!(config.collision.wale_constant, 0.325);
    assert_eq!(config.storage.format, StorageFormat::Fp64);
    assert!(config.rotating.is_empty());
    assert_eq!(config.output.vtk.interval, 0);
    assert_eq!(
        config.output.vtk.fields,
        vec![Field::Density, Field::Velocity]
    );
    assert!(config.output.vtk.compress);
    assert!(config.output.slice.is_empty());
    assert_eq!(config.checkpoint.interval, 0);
    assert_eq!(config.checkpoint.keep, 2);
    assert!(config.control.tcp);
    assert_eq!(config.control.port, 47800);
    assert!(config.control.poll_file);
    assert_eq!(config.run.max_steps, None);
    assert!(!config.run.stop);
    assert_eq!(config.devices.cpu_threads, 0);
    assert!(config.devices.resolved_cpu_threads() >= 1);
    assert!(config.devices.cpu_nodes.is_empty());
    assert_eq!(config.devices.gpus, vec![0]);
    assert!(config.devices.benchmark.enabled);
    assert!(config.devices.benchmark.speeds.is_empty());
    let balance = &config.devices.balance;
    assert!(balance.enabled);
    assert_eq!(balance.window, 20);
    assert_eq!(balance.tolerance, 0.1);
    assert_eq!(balance.max_patches, 4096);
    assert_eq!(balance.gpu_memory_gb, None);

    // The written form lists every default and reads back to the same configuration.
    let text = config.to_toml_string().unwrap();
    for needle in [
        "bulk_viscosity_ratio = 0.6",
        "sigma = 0.98",
        "[devices.balance]",
        "[boundary.xmin]",
    ] {
        assert!(text.contains(needle), "`{needle}` is missing from:\n{text}");
    }
    assert_eq!(Config::from_toml_str(&text).unwrap(), config);
}

#[test]
fn a_slice_and_a_periodic_axis_are_understood() {
    let config = Config::from_toml_str(&MINIMAL.replace(
        "dx0 = 0.0625",
        "dx0 = 0.0625\nperiodic = [true, false, false]",
    ))
    .unwrap();
    assert_eq!(config.face(Face::Xmin), BoundaryCondition::Periodic {});
    assert_eq!(config.face(Face::Xmax), BoundaryCondition::Periodic {});

    let config = minimal_plus(
        "[[output.slice]]\nname = \"mid\"\nplane = \"z\"\nposition = 0.5\nfield = \"pressure\"\nrange = [-2, 2]\n",
    )
    .unwrap();
    let slice = &config.output.slice[0];
    assert_eq!(slice.plane, Axis::Z);
    assert_eq!(
        slice.range,
        ColorRange::Fixed {
            min: -2.0,
            max: 2.0
        }
    );
    assert_eq!(slice.colormap, Colormap::Viridis);
    assert_eq!(slice.interval, 0);
}

#[test]
fn bad_keys_are_named_with_a_reason() {
    // An unknown key: the message names it and lists what is allowed.
    let error = minimal_plus("[collision]\nsigmma = 0.9\n").unwrap_err();
    let (key, reason) = key_and_reason(&error);
    println!("unknown key      -> {error}");
    assert_eq!(key, "collision.sigmma");
    assert!(reason.contains("unknown key"), "{reason}");
    assert!(reason.contains("sigma"), "{reason}");
    assert!(
        matches!(error, ConfigError::Key { line: Some(19), .. }),
        "{error:?}"
    );

    // A value of the wrong type.
    let error = minimal_plus("[checkpoint]\nkeep = \"two\"\n").unwrap_err();
    let (key, reason) = key_and_reason(&error);
    println!("wrong type       -> {error}");
    assert_eq!(key, "checkpoint.keep");
    assert!(reason.contains("string"), "{reason}");

    // A required key that is missing.
    let error = Config::from_toml_str(&MINIMAL.replace("viscosity = 1.0e-3", "")).unwrap_err();
    let (key, reason) = key_and_reason(&error);
    println!("missing key      -> {error}");
    assert_eq!(key, "fluid.viscosity");
    assert!(reason.contains("missing"), "{reason}");

    // A whole table that is missing.
    let error = Config::from_toml_str("[case]\nname = \"x\"\n").unwrap_err();
    let (key, reason) = key_and_reason(&error);
    println!("missing table    -> {error}");
    assert_eq!(key, "reference");
    assert!(reason.contains("missing"), "{reason}");

    // An unknown boundary type.
    let error = minimal_plus("[boundary.xmin]\ntype = \"slippery\"\n").unwrap_err();
    let (key, reason) = key_and_reason(&error);
    println!("unknown variant  -> {error}");
    assert_eq!(key, "boundary.xmin.type");
    assert!(
        reason.contains("slippery") && reason.contains("velocity_inlet"),
        "{reason}"
    );

    // A key that does not belong to the chosen boundary type.
    let error =
        minimal_plus("[boundary.xmin]\ntype = \"symmetry\"\nvelocity = [1, 0, 0]\n").unwrap_err();
    println!("misplaced key    -> {error}");
    let (key, _) = key_and_reason(&error);
    assert!(key.starts_with("boundary.xmin"), "{key}");

    // An unknown field inside the list of slices carries the index.
    let error = minimal_plus(
        "[[output.slice]]\nname = \"a\"\nplane = \"z\"\nposition = 0.5\nfield = \"density\"\n\
         [[output.slice]]\nname = \"b\"\nplane = \"w\"\nposition = 0.5\nfield = \"density\"\n",
    )
    .unwrap_err();
    let (key, reason) = key_and_reason(&error);
    println!("list entry       -> {error}");
    assert_eq!(key, "output.slice[1].plane");
    assert!(reason.contains('w'), "{reason}");

    // A slice range that is neither "auto" nor two numbers.
    let error = minimal_plus(
        "[[output.slice]]\nname = \"a\"\nplane = \"z\"\nposition = 0.5\nfield = \"density\"\nrange = \"wide\"\n",
    )
    .unwrap_err();
    let (key, reason) = key_and_reason(&error);
    println!("slice range      -> {error}");
    assert_eq!(key, "output.slice[0].range");
    assert!(reason.contains("auto"), "{reason}");

    // Text that is not TOML at all: line and column, no key.
    let error = Config::from_toml_str("[case]\nname = \n").unwrap_err();
    println!("syntax           -> {error}");
    assert!(
        matches!(error, ConfigError::Syntax { line: 2, .. }),
        "{error:?}"
    );
    assert!(error.issues().is_empty());
}

#[test]
fn every_invalid_value_is_reported_at_once() {
    let text = MINIMAL
        .replace(
            "viscosity = 1.0e-3",
            "viscosity = -1.0\nbulk_viscosity_ratio = 0.0",
        )
        .replace("dx0 = 0.0625", "dx0 = 0.3")
        + "[collision]\nsigma = 1.5\n\
           [storage]\nformat = \"fx64\"\n\
           [checkpoint]\nkeep = 0\n\
           [devices]\ngpus = []\n\
           [devices.benchmark]\nenabled = false\nto_buffer = 0.0\nfrom_buffer_one_step = -1.0\n\
           [devices.balance]\nwindow = 0\ntolerance = -0.1\n\
           [[output.slice]]\nname = \"bad name\"\nplane = \"z\"\nposition = 7.0\nfield = \"velocity\"\n";
    let error = Config::from_toml_str(&text).unwrap_err();
    let issues = error.issues();
    for issue in &issues {
        println!("invalid          -> {issue}");
    }
    let keys: Vec<&str> = issues.iter().map(|i| i.key.as_str()).collect();
    for expected in [
        "fluid.viscosity",
        "fluid.bulk_viscosity_ratio",
        "domain.dx0",
        "collision.sigma",
        "storage.frac_bits",
        "checkpoint.keep",
        "devices.gpus",
        "devices.benchmark.speeds",
        "devices.benchmark.to_buffer",
        "devices.benchmark.from_buffer_one_step",
        "devices.balance.window",
        "devices.balance.tolerance",
        "output.slice[0].name",
        "output.slice[0].field",
    ] {
        assert!(
            keys.contains(&expected),
            "`{expected}` is not reported in {keys:?}"
        );
    }
    assert!(matches!(error, ConfigError::Invalid(_)));
    let reason = &issues
        .iter()
        .find(|i| i.key == "devices.gpus")
        .unwrap()
        .reason;
    assert!(
        reason.contains("always uses the CPU threads and a GPU together"),
        "{reason}"
    );

    // Giving both ways of fixing the time step, or neither, is an error.
    let both = MINIMAL.replace(
        "lattice_velocity = 0.05",
        "lattice_velocity = 0.05\nsound_speed = 340.0",
    );
    let error = Config::from_toml_str(&both).unwrap_err();
    println!("two time steps   -> {error}");
    assert!(
        error
            .issues()
            .iter()
            .any(|i| i.key.starts_with("reference."))
    );
    let neither = MINIMAL.replace("lattice_velocity = 0.05", "");
    let error = Config::from_toml_str(&neither).unwrap_err();
    println!("no time step     -> {error}");
    assert!(
        error
            .issues()
            .iter()
            .any(|i| i.key.starts_with("reference."))
    );
}

/// Two versions of a file: runtime keys and fixed keys are edited together.
#[test]
fn an_edited_file_splits_into_applied_and_ignored_changes() {
    let base = minimal_plus(
        "[boundary.zmax]\ntype = \"wall\"\nvelocity = [1.0, 0.0, 0.0]\n\
         [boundary.xmin]\ntype = \"wall\"\n\
         [output.vtk]\ninterval = 100\n\
         [[output.slice]]\nname = \"a\"\nplane = \"z\"\nposition = 0.5\nfield = \"density\"\n",
    )
    .unwrap();
    let edited = Config::from_toml_str(
        &(MINIMAL
            .replace("viscosity = 1.0e-3", "viscosity = 2.0e-3")
            .replace("dx0 = 0.0625", "dx0 = 0.125")
            + "[boundary.zmax]\ntype = \"wall\"\nvelocity = [2.0, 0.0, 0.0]\n\
               [boundary.xmin]\ntype = \"velocity_inlet\"\nvelocity = [3.0, 0.0, 0.0]\n\
               [output.vtk]\ninterval = 50\n\
               [collision]\nsigma = 0.9\n\
               [storage]\nformat = \"fx64\"\nfrac_bits = 56\n\
               [run]\nstop = true\nmax_steps = 5000\n\
               [devices]\ncpu_threads = 8\n\
               [devices.balance]\ntolerance = 0.25\nenabled = false\n\
               [[output.slice]]\nname = \"a\"\nplane = \"z\"\nposition = 0.25\nfield = \"density\"\n\
               [[output.slice]]\nname = \"b\"\nplane = \"x\"\nposition = 0.5\nfield = \"pressure\"\n"),
    )
    .unwrap();

    let (effective, diff) = base.apply_runtime_changes(&edited).unwrap();
    for line in diff.log_lines() {
        println!("{line}");
    }
    let applied: Vec<&str> = diff.applied.iter().map(|c| c.key.as_str()).collect();
    let ignored: Vec<&str> = diff.ignored.iter().map(|i| i.change.key.as_str()).collect();

    for key in [
        "fluid.viscosity",
        "boundary.zmax.velocity",
        "output.vtk.interval",
        "collision.sigma",
        "run.stop",
        "run.max_steps",
        "devices.balance.tolerance",
        "devices.balance.enabled",
    ] {
        assert!(
            applied.contains(&key),
            "`{key}` was not applied: {applied:?}"
        );
    }
    for key in [
        "domain.dx0",
        "storage.format",
        "storage.frac_bits",
        "devices.cpu_threads",
        "boundary.xmin.type",
        "boundary.xmin.velocity",
    ] {
        assert!(
            ignored.contains(&key),
            "`{key}` was not ignored: {ignored:?}"
        );
    }
    assert!(applied.iter().all(|k| is_runtime_key(k)));
    // No key is in both lists.
    assert!(applied.iter().all(|k| !ignored.contains(k)));

    // The inlet velocity is a runtime key, but the face changed its type with it.
    let locked = diff
        .ignored
        .iter()
        .find(|i| i.change.key == "boundary.xmin.velocity")
        .unwrap();
    assert_eq!(
        locked.reason,
        IgnoreReason::Locked {
            by: "boundary.xmin.type".to_string()
        }
    );
    let fixed = diff
        .ignored
        .iter()
        .find(|i| i.change.key == "domain.dx0")
        .unwrap();
    assert_eq!(fixed.reason, IgnoreReason::Fixed);

    // The configuration in effect has the runtime values of the edit and the fixed
    // values of the run.
    assert_eq!(effective.fluid.viscosity, 2.0e-3);
    assert_eq!(effective.collision.sigma, 0.9);
    assert_eq!(effective.output.vtk.interval, 50);
    assert!(effective.run.stop);
    assert_eq!(effective.run.max_steps, Some(5000));
    assert_eq!(effective.devices.balance.tolerance, 0.25);
    assert!(!effective.devices.balance.enabled);
    assert_eq!(
        effective.face(Face::Zmax),
        BoundaryCondition::Wall {
            velocity: [2.0, 0.0, 0.0]
        }
    );
    assert_eq!(effective.domain.dx0, 0.0625);
    assert_eq!(effective.storage.format, StorageFormat::Fp64);
    assert_eq!(effective.devices.cpu_threads, 0);
    assert_eq!(
        effective.face(Face::Xmin),
        BoundaryCondition::Wall { velocity: [0.0; 3] }
    );
    // The list of slices is taken over as a whole.
    assert_eq!(effective.output.slice, edited.output.slice);

    // Applying the same file again changes nothing more, and the fixed differences are
    // still reported so they are not forgotten.
    let (again, diff2) = effective.apply_runtime_changes(&edited).unwrap();
    assert_eq!(again, effective);
    assert!(diff2.applied.is_empty(), "{:?}", diff2.applied);
    assert_eq!(diff2.ignored.len(), diff.ignored.len());

    // Identical files: nothing to report.
    let (same, none) = base.apply_runtime_changes(&base).unwrap();
    assert_eq!(same, base);
    assert!(none.is_empty());

    // The JSON form carries the same lists.
    let json = diff.to_json();
    assert_eq!(
        json["applied"].as_array().unwrap().len(),
        diff.applied.len()
    );
    assert_eq!(
        json["ignored"].as_array().unwrap().len(),
        diff.ignored.len()
    );
}

/// A value set over the control connection survives an edit of the file that does not
/// touch the same key.
#[test]
fn file_edits_do_not_undo_values_set_over_the_control_connection() {
    let file_v1 = minimal();
    let (effective, diff) = file_v1
        .set("collision.sigma", Some(toml::Value::Float(0.9)))
        .unwrap();
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(diff.applied[0].to_string(), "collision.sigma: 0.98 -> 0.9");

    let file_v2 = minimal_plus("[output.vtk]\ninterval = 10\n").unwrap();
    let (effective, diff) = effective.apply_file_changes(&file_v1, &file_v2).unwrap();
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(diff.applied[0].key, "output.vtk.interval");
    assert_eq!(effective.output.vtk.interval, 10);
    assert_eq!(
        effective.collision.sigma, 0.9,
        "the value set over TCP was lost"
    );

    // When the file does change the key, the file wins.
    let file_v3 = minimal_plus("[output.vtk]\ninterval = 10\n[collision]\nsigma = 0.95\n").unwrap();
    let (effective, _) = effective.apply_file_changes(&file_v2, &file_v3).unwrap();
    assert_eq!(effective.collision.sigma, 0.95);
}

#[test]
fn single_keys_are_read_and_set_by_path() {
    let config = minimal_plus(
        "[[output.slice]]\nname = \"a\"\nplane = \"z\"\nposition = 0.5\nfield = \"density\"\n",
    )
    .unwrap();
    assert_eq!(
        config.get("collision.sigma"),
        Some(toml::Value::Float(0.98))
    );
    assert_eq!(
        config.get("output.slice[0].name"),
        Some(toml::Value::String("a".into()))
    );
    assert_eq!(config.get("run.max_steps"), None);
    assert_eq!(config.get("no.such.key"), None);
    assert!(config.get("devices.balance").unwrap().is_table());

    // An integer is accepted where a number is expected.
    let (next, diff) = config
        .set("fluid.viscosity", Some(toml::Value::Integer(2)))
        .unwrap();
    assert_eq!(next.fluid.viscosity, 2.0);
    assert_eq!(diff.applied.len(), 1);

    // Optional keys are set and removed again.
    let (next, _) = config
        .set("run.max_steps", Some(toml::Value::Integer(100)))
        .unwrap();
    assert_eq!(next.run.max_steps, Some(100));
    let (next, diff) = next.set("run.max_steps", None).unwrap();
    assert_eq!(next.run.max_steps, None);
    assert_eq!(
        diff.applied[0].to_string(),
        "run.max_steps: 100 -> (not set)"
    );

    // One key of one slice.
    let (next, _) = config
        .set("output.slice[0].position", Some(toml::Value::Float(0.75)))
        .unwrap();
    assert_eq!(next.output.slice[0].position, 0.75);

    // The balance block.
    let (next, _) = config
        .set(
            "devices.balance.max_patches",
            Some(toml::Value::Integer(64)),
        )
        .unwrap();
    assert_eq!(next.devices.balance.max_patches, 64);

    // A fixed key is refused and named.
    let error = config
        .set("domain.dx0", Some(toml::Value::Float(0.5)))
        .unwrap_err();
    println!("fixed key        -> {error}");
    assert!(matches!(error, SetError::NotRuntime { .. }));
    assert!(error.to_string().contains("domain.dx0"));

    // A value that fails validation is refused with the key and the reason.
    let error = config
        .set("collision.sigma", Some(toml::Value::Float(1.5)))
        .unwrap_err();
    println!("invalid value    -> {error}");
    assert!(error.to_string().contains("collision.sigma"));

    // A value of the wrong type.
    let error = config
        .set("checkpoint.keep", Some(toml::Value::String("many".into())))
        .unwrap_err();
    println!("wrong type       -> {error}");
    assert!(error.to_string().contains("checkpoint.keep"));

    // A malformed key.
    let error = config
        .set("output.slice[x].name", Some(toml::Value::Integer(1)))
        .unwrap_err();
    println!("malformed key    -> {error}");
    assert!(matches!(error, SetError::BadKey(_)));

    // An index past the end of the list.
    let error = config
        .set("output.slice[5].position", Some(toml::Value::Float(0.1)))
        .unwrap_err();
    println!("index out of range -> {error}");

    // The original is untouched by all of the above.
    assert_eq!(config.collision.sigma, 0.98);
}

#[test]
fn runtime_key_table_matches_the_schema() {
    let config = Config::load(&cases_dir().join("flatplate.toml")).unwrap();
    let entries = config.entries();
    let runtime: Vec<&str> = entries
        .iter()
        .filter(|e| e.runtime)
        .map(|e| e.key.as_str())
        .collect();
    println!(
        "{} of {} keys of flatplate.toml are runtime keys",
        runtime.len(),
        entries.len()
    );
    for key in [
        "fluid.viscosity",
        "fluid.bulk_viscosity_ratio",
        "collision.sigma",
        "collision.wale_constant",
        "devices.balance.enabled",
        "devices.balance.window",
        "devices.balance.tolerance",
        "devices.balance.max_patches",
        "devices.balance.gpu_memory_gb",
        "boundary.xmin.velocity",
        "boundary.xmin.pressure",
        "boundary.xmax.pressure_gradient",
        "boundary.xmax.velocity_gradient",
        "frame.free_stream",
        "frame.omega",
        "output.vtk.precision",
        "amr.sensors.vorticity",
        "amr.regrid_interval",
        "output.slice[0].position",
        "run.stop",
        "checkpoint.interval",
    ] {
        assert!(runtime.contains(&key), "`{key}` should be a runtime key");
    }
    for key in [
        "case.name",
        "domain.dx0",
        "reference.velocity",
        "fluid.density",
        "storage.format",
        "amr.max_level",
        "devices.cpu_threads",
        "devices.gpus",
        "boundary.xmin.type",
        "boundary.xmax.layer.kind",
        "boundary.xmax.layer.thickness",
        "boundary.xmax.layer.attenuation",
        "frame.origin",
        "schedule[0].key",
        "schedule[0].start",
        "schedule[0].value",
        "schedule[0].duration",
        "control.port",
    ] {
        assert!(!is_runtime_key(key), "`{key}` should be fixed");
        assert!(
            entries.iter().any(|e| e.key == key && !e.runtime),
            "`{key}` is not listed as fixed"
        );
    }
    // Every pattern of the table matches at least one key of this configuration,
    // except for sections the case does not use.
    for pattern in RUNTIME_KEYS {
        let used = entries.iter().any(|e| {
            e.runtime
                && (e.key == pattern.pattern
                    || is_runtime_key(&e.key) && pattern_prefix(pattern.pattern, &e.key))
        });
        let unused_section = pattern.pattern.starts_with("rotating")
            || pattern.pattern.starts_with("compressible.")
            || matches!(
                pattern.pattern,
                "output.slice"
                    | "output.slice[]"
                    | "output.slice_data"
                    | "output.slice_data[]"
                    | "output.slice_data[].*"
                    | "run.max_steps"
                    | "run.steady_tolerance"
                    | "output.forces.reference_area"
            );
        assert!(
            used || unused_section,
            "pattern `{}` matches no key",
            pattern.pattern
        );
    }
}

/// True when `key` could be matched by `pattern`, comparing segment by segment.
fn pattern_prefix(pattern: &str, key: &str) -> bool {
    let p: Vec<&str> = pattern.split('.').collect();
    let k: Vec<&str> = key.split('.').collect();
    p.len() == k.len()
        && p.iter().zip(&k).all(|(p, k)| {
            *p == "*" || p == k || (p.ends_with("[]") && k.starts_with(&p[..p.len() - 2]))
        })
}

#[test]
fn json_values_become_toml_values() {
    assert_eq!(json_to_toml(&serde_json::json!(null)), Ok(None));
    assert_eq!(
        json_to_toml(&serde_json::json!(3)),
        Ok(Some(toml::Value::Integer(3)))
    );
    assert_eq!(
        json_to_toml(&serde_json::json!(0.5)),
        Ok(Some(toml::Value::Float(0.5)))
    );
    assert_eq!(
        json_to_toml(&serde_json::json!([1.0, 0.0, 0.0])),
        Ok(Some(toml::Value::Array(vec![
            toml::Value::Float(1.0),
            toml::Value::Float(0.0),
            toml::Value::Float(0.0)
        ])))
    );
    assert!(json_to_toml(&serde_json::json!([1, null])).is_err());
}

#[test]
fn the_surface_output_has_its_own_interval_and_fields() {
    use lbm_io::config::SurfaceField;

    // Defaults: no surface files; pressure and wall shear stress when switched on.
    let config = minimal();
    assert_eq!(config.output.surface.interval, 0);
    assert_eq!(
        config.output.surface.fields,
        vec![SurfaceField::Pressure, SurfaceField::WallShearStress]
    );
    assert!(config.output.surface.compress);

    // Every field by the name it has in the files.
    let names: Vec<String> = SurfaceField::ALL
        .iter()
        .map(|f| format!("\"{}\"", f.name()))
        .collect();
    println!("surface fields: {}", names.join(", "));
    let text = format!(
        r#"
[output.vtk]
interval = 400

[output.surface]
interval = 100
fields = [{}]
compress = false
"#,
        names.join(", ")
    );
    let config = minimal_plus(&text).unwrap();
    assert_eq!(config.output.surface.interval, 100);
    assert_eq!(config.output.surface.fields, SurfaceField::ALL);
    assert!(!config.output.surface.compress);
    assert_eq!(
        config.output.vtk.interval, 400,
        "the two outputs have their own intervals"
    );
    let vectors: Vec<&str> = SurfaceField::ALL
        .iter()
        .filter(|f| f.is_vector())
        .map(|f| f.name())
        .collect();
    assert_eq!(vectors, ["wall_shear_stress", "area_vector"]);
    // The quantities that exist in the volume files too have the same names there.
    for shared in [
        SurfaceField::Pressure,
        SurfaceField::Temperature,
        SurfaceField::Level,
    ] {
        assert!(Field::ALL.iter().any(|f| f.name() == shared.name()));
    }
    let again = Config::from_toml_str(&config.to_toml_string().unwrap()).unwrap();
    assert_eq!(again, config);

    // Mistakes are named.
    let error = minimal_plus(
        r#"
[output.surface]
fields = ["pressure", "shear"]
"#,
    )
    .unwrap_err();
    let (key, reason) = key_and_reason(&error);
    println!("{key}: {reason}");
    assert!(key.starts_with("output.surface.fields"), "{key}");
    assert!(
        reason.contains("unknown value `shear`") && reason.contains("wall_shear_stress"),
        "{reason}"
    );
    let error = minimal_plus(
        r#"
[output.surface]
fields = ["y_plus", "pressure", "y_plus"]
"#,
    )
    .unwrap_err();
    assert_eq!(
        key_and_reason(&error),
        (
            "output.surface.fields".to_string(),
            "`y_plus` is listed more than once".to_string()
        )
    );
    let error = minimal_plus(
        r#"
[output.surface]
every = 10
"#,
    )
    .unwrap_err();
    assert_eq!(key_and_reason(&error).0, "output.surface.every");

    // All three keys can change while a run is in progress.
    for key in [
        "output.surface.interval",
        "output.surface.fields",
        "output.surface.compress",
    ] {
        assert!(is_runtime_key(key), "{key}");
    }
    let (changed, diff) = minimal()
        .set_json(
            "output.surface.fields",
            &serde_json::json!(["pressure_coefficient", "y_plus"]),
        )
        .unwrap();
    assert_eq!(
        changed.output.surface.fields,
        vec![SurfaceField::PressureCoefficient, SurfaceField::YPlus]
    );
    assert_eq!(diff.applied.len(), 1);

    // The flat plate case asks for skin friction and y+ on the wall.
    let plate = Config::load(&cases_dir().join("flatplate.toml")).unwrap();
    assert_eq!(plate.output.surface.interval, 5000);
    assert_eq!(
        plate.output.surface.fields,
        vec![
            SurfaceField::PressureCoefficient,
            SurfaceField::WallShearStress,
            SurfaceField::YPlus,
            SurfaceField::Level
        ]
    );
}

#[test]
fn volume_files_hold_fluid_cells_unless_solid_cells_are_asked_for() {
    // Flags of one patch: fluid, two solids, one inactive cell, fluid for the rest.
    let mut flags = vec![0u8; 64];
    flags[1] = 1;
    flags[2] = 200;
    flags[3] = 255;

    let config = minimal();
    assert!(!config.output.vtk.solid_cells);
    let fluid = config.output.vtk.mask(&flags);
    assert_eq!(fluid.kept(0), !0b1110u64, "fluid cells only");

    let config = minimal_plus(
        r#"
[output.vtk]
solid_cells = true
fields = ["density", "fluid_fraction", "flags"]
"#,
    )
    .unwrap();
    let with_solid = config.output.vtk.mask(&flags);
    assert_eq!(
        with_solid.kept(0),
        !0b1000u64,
        "everything but the inactive cell"
    );
    assert_eq!(config.output.vtk.fields[1], Field::FluidFraction);
    assert_eq!(Field::FluidFraction.name(), "fluid_fraction");
    // the numerical schlieren field, by its name in a slice and in the list of all fields
    let config = minimal_plus(
        r#"
[[output.slice]]
name = "shock"
plane = "z"
position = 0.0
field = "schlieren"
colormap = "grey"
"#,
    )
    .unwrap();
    assert_eq!(config.output.slice[0].field, Field::Schlieren);
    assert_eq!(Field::Schlieren.name(), "schlieren");
    assert!(Field::ALL.contains(&Field::Schlieren) && !Field::Schlieren.is_vector());
    assert!(is_runtime_key("output.vtk.solid_cells"));
}

#[test]
fn the_start_ramp_defaults_to_five_convective_times() {
    use lbm_io::config::StartupConfig;

    // Absent: five times reference.length / reference.velocity.
    let config = minimal();
    assert_eq!(config.startup, StartupConfig { ramp_time: None });
    assert_eq!(StartupConfig::DEFAULT_RAMP_CONVECTIVE_TIMES, 5.0);
    assert_eq!(config.ramp_time(), 5.0);
    assert_eq!(config.get("startup.ramp_time"), None);
    let scaled = Config::from_toml_str(
        &MINIMAL
            .replace("length = 1.0", "length = 0.3")
            .replace("velocity = 1.0", "velocity = 12.0"),
    )
    .unwrap();
    assert_eq!(scaled.startup.ramp_time, None);
    assert_eq!(scaled.ramp_time(), 5.0 * 0.3 / 12.0);
    println!(
        "no startup.ramp_time: {} s with L = 1 m, U = 1 m/s; {} s with L = 0.3 m, U = 12 m/s",
        config.ramp_time(),
        scaled.ramp_time()
    );

    // Given: used as it is, whatever the reference values. An integer is a number.
    let given = minimal_plus("[startup]\nramp_time = 2.5\n").unwrap();
    assert_eq!(given.startup.ramp_time, Some(2.5));
    assert_eq!(given.ramp_time(), 2.5);
    let whole = minimal_plus("[startup]\nramp_time = 3\n").unwrap();
    assert_eq!(whole.ramp_time(), 3.0);
    // Zero is a value of its own: no ramp. It is not replaced by the default.
    let none = minimal_plus("[startup]\nramp_time = 0.0\n").unwrap();
    assert_eq!(none.startup.ramp_time, Some(0.0));
    assert_eq!(none.ramp_time(), 0.0);
    // An empty table is the same as no table.
    let empty = minimal_plus("[startup]\n").unwrap();
    assert_eq!(empty, config);

    // The value survives the round trip through text, and an absent one stays absent.
    for original in [&config, &given, &none] {
        let text = original.to_toml_string().unwrap();
        assert_eq!(&Config::from_toml_str(&text).unwrap(), original);
        assert_eq!(
            text.contains("ramp_time"),
            original.startup.ramp_time.is_some(),
            "{text}"
        );
    }

    // Negative and non-finite values are refused, with the key named.
    for bad in ["-1.0", "-0.001", "nan", "inf", "-inf"] {
        let error = minimal_plus(&format!("[startup]\nramp_time = {bad}\n")).unwrap_err();
        let (key, reason) = key_and_reason(&error);
        println!("startup.ramp_time = {bad:6} -> `{key}`: {reason}");
        assert_eq!(key, "startup.ramp_time");
        assert!(reason.contains("zero or a positive number"), "{reason}");
    }
    // Other mistakes in the section are named too.
    let error = minimal_plus("[startup]\nramp_time = \"slow\"\n").unwrap_err();
    let (key, reason) = key_and_reason(&error);
    println!("a string                   -> `{key}`: {reason}");
    assert_eq!(key, "startup.ramp_time");
    let error = minimal_plus("[startup]\nramp = 1.0\n").unwrap_err();
    let (key, reason) = key_and_reason(&error);
    println!("a misspelt key             -> `{key}`: {reason}");
    assert_eq!(key, "startup.ramp");
    assert!(reason.contains("ramp_time"), "{reason}");

    // The two example cases give it, with the value of their default.
    for (case, expect) in [("cavity3d.toml", 5.0), ("flatplate.toml", 0.5)] {
        let config = Config::load(&cases_dir().join(case)).unwrap();
        assert_eq!(config.startup.ramp_time, Some(expect), "{case}");
        assert_eq!(config.ramp_time(), expect, "{case}");
        let default = 5.0 * config.reference.length / config.reference.velocity;
        assert_eq!(
            default, expect,
            "{case}: the comment in the file names the default"
        );
    }
}

#[test]
fn the_start_ramp_can_be_changed_while_the_run_is_in_progress() {
    assert!(is_runtime_key("startup.ramp_time"));
    assert!(
        RUNTIME_KEYS
            .iter()
            .any(|key| key.pattern == "startup.ramp_time")
    );
    let config = minimal();

    // Set, by a command.
    let (set, diff) = config
        .set("startup.ramp_time", Some(toml::Value::Float(2.0)))
        .unwrap();
    assert_eq!(set.ramp_time(), 2.0);
    assert_eq!(diff.applied.len(), 1);
    assert!(diff.ignored.is_empty());
    println!("{}", diff.applied[0]);
    assert_eq!(
        diff.applied[0].to_string(),
        "startup.ramp_time: (not set) -> 2.0"
    );
    // Through JSON, as the control connection does it; an integer is accepted.
    let (from_json, _) = config
        .set_json("startup.ramp_time", &serde_json::json!(4))
        .unwrap();
    assert_eq!(from_json.startup.ramp_time, Some(4.0));
    assert_eq!(
        from_json.get_json("startup.ramp_time"),
        Some(serde_json::json!(4.0))
    );
    // Removed again: back to the default.
    let (unset, diff) = set.set("startup.ramp_time", None).unwrap();
    assert_eq!(unset.startup.ramp_time, None);
    assert_eq!(unset.ramp_time(), 5.0);
    assert_eq!(
        diff.applied[0].to_string(),
        "startup.ramp_time: 2.0 -> (not set)"
    );
    // A value that fails validation is refused and changes nothing.
    let error = config
        .set("startup.ramp_time", Some(toml::Value::Float(-2.0)))
        .unwrap_err();
    println!("set startup.ramp_time -2.0 -> {error}");
    assert!(matches!(error, SetError::Invalid(_)), "{error:?}");
    assert!(error.to_string().contains("startup.ramp_time"));

    // An edit of the file is applied, and a value set by a command survives an edit of
    // another key.
    let old_file = minimal();
    let new_file = minimal_plus("[startup]\nramp_time = 1.5\n").unwrap();
    let (effective, diff) = old_file.apply_file_changes(&old_file, &new_file).unwrap();
    assert_eq!(effective.ramp_time(), 1.5);
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(diff.applied[0].key, "startup.ramp_time");
    assert!(diff.ignored.is_empty());
    let other_edit = minimal_plus("[collision]\nsigma = 0.9\n").unwrap();
    let (effective, _) = set.apply_file_changes(&old_file, &other_edit).unwrap();
    assert_eq!(
        effective.ramp_time(),
        2.0,
        "the value set by a command was undone"
    );
    assert_eq!(effective.collision.sigma, 0.9);

    // It is listed with the runtime keys of a case that gives it.
    let flatplate = Config::load(&cases_dir().join("flatplate.toml")).unwrap();
    let entry = flatplate
        .entries()
        .into_iter()
        .find(|entry| entry.key == "startup.ramp_time")
        .expect("the key is listed");
    assert!(entry.runtime);
    assert_eq!(entry.value, toml::Value::Float(0.5));
}

/// The messages of an error, one per line, for the log.
fn show(what: &str, error: &ConfigError) {
    for issue in error.issues() {
        println!("{what:<28} -> {issue}");
    }
}

/// The one issue of `extra` appended to the minimal configuration.
fn issue_of(extra: &str) -> (String, String) {
    let error = minimal_plus(extra).expect_err(extra);
    show(extra.lines().last().unwrap_or(""), &error);
    key_and_reason(&error)
}

/// A file written before `[frame]`, the layers, the gradients, `[[schedule]]`,
/// `[initial]`, `run.steady_tolerance` and `output.vtk.precision` existed loads as
/// before, and every new key has the value that changes nothing.
#[test]
fn a_file_from_before_the_new_keys_loads_unchanged() {
    let old = r#"
[case]
name = "old"
[reference]
length = 1.0
velocity = 10.0
lattice_velocity = 0.1
[fluid]
viscosity = 1.5e-5
[domain]
min = [0.0, 0.0, 0.0]
max = [1.28, 0.08, 0.32]
dx0 = 0.01
periodic = [false, true, false]
[boundary.xmin]
type = "velocity_inlet"
velocity = [10.0, 0.0, 0.0]
[boundary.xmax]
type = "pressure_outlet"
pressure = 0.0
[boundary.zmin]
type = "wall"
[boundary.zmax]
type = "far_field"
velocity = [10.0, 0.0, 0.0]
pressure = 0.0
[[rotating]]
name = "rotor"
axis = [0.0, 0.0, 1.0]
origin = [0.5, 0.04, 0.16]
omega = 314.16
shape = { type = "sphere", radius = 0.05 }
[output.vtk]
interval = 100
[run]
max_time = 2.0
"#;
    let config = Config::from_toml_str(old).unwrap();
    assert_eq!(
        config.face(Face::Xmin),
        BoundaryCondition::VelocityInlet {
            velocity: [10.0, 0.0, 0.0],
            pressure_gradient: 0.0,
            layer: None
        }
    );
    assert_eq!(
        config.face(Face::Xmax),
        BoundaryCondition::PressureOutlet {
            pressure: 0.0,
            velocity_gradient: [0.0; 3],
            layer: None
        }
    );
    assert_eq!(
        config.face(Face::Zmax),
        BoundaryCondition::FarField {
            velocity: [10.0, 0.0, 0.0],
            pressure: 0.0,
            layer: None
        }
    );
    assert_eq!(
        config.face(Face::Zmin),
        BoundaryCondition::Wall { velocity: [0.0; 3] }
    );
    assert_eq!(config.frame, FrameConfig::default());
    assert!(config.frame.is_at_rest());
    assert!(config.rotating_wall.is_empty() && config.schedule.is_empty());
    assert_eq!(config.initial, None);
    assert_eq!(config.run.steady_tolerance, None);
    assert_eq!(config.output.vtk.precision, FloatPrecision::Float32);
    assert!(config.lints().is_empty(), "lints: {:?}", config.lints());
    // What the configuration writes out reads back as the same configuration.
    let text = config.to_toml_string().unwrap();
    assert_eq!(Config::from_toml_str(&text).unwrap(), config);
}

#[test]
fn open_faces_take_values_gradients_and_layers() {
    let config = minimal_plus(
        r#"
[boundary.xmin]
type = "velocity_inlet"
velocity = [2.0, 0.0, 0.0]
pressure_gradient = -3.5
[boundary.xmax]
type = "pressure_outlet"
pressure = 12.0
velocity_gradient = [0.5, 0, 0]
[boundary.xmax.layer]
kind = "sponge"
thickness = 0.25
attenuation = 1.0
viscosity_thickness = 0.5
viscosity_added = 0.1
[boundary.ymin]
type = "outflow"
[boundary.ymax]
type = "far_field"
[boundary.ymax.layer]
kind = "sponge"
thickness = 0.125
"#,
    )
    .unwrap();
    assert_eq!(
        config.face(Face::Xmin),
        BoundaryCondition::VelocityInlet {
            velocity: [2.0, 0.0, 0.0],
            pressure_gradient: -3.5,
            layer: None
        }
    );
    let layer = LayerConfig {
        kind: LayerKind::Sponge,
        thickness: 0.25,
        attenuation: 1.0,
        viscosity_thickness: Some(0.5),
        viscosity_added: Some(0.1),
    };
    assert_eq!(
        config.face(Face::Xmax),
        BoundaryCondition::PressureOutlet {
            pressure: 12.0,
            velocity_gradient: [0.5, 0.0, 0.0],
            layer: Some(layer)
        }
    );
    assert_eq!(
        config.face(Face::Ymin),
        BoundaryCondition::Outflow {
            pressure_gradient: 0.0,
            velocity_gradient: [0.0; 3],
            layer: None
        }
    );
    assert_eq!(config.face(Face::Ymin).type_name(), "outflow");
    let far = config.face(Face::Ymax);
    assert_eq!(
        far.layer().map(|l| (l.thickness, l.attenuation)),
        Some((0.125, LayerConfig::DEFAULT_ATTENUATION))
    );
    // The file form: the layer is a table below its face, and it comes back.
    let text = config.to_toml_string().unwrap();
    assert!(text.contains("[boundary.xmax.layer]"), "{text}");
    assert_eq!(Config::from_toml_str(&text).unwrap(), config);
    // Gradients are runtime keys; the layer is fixed.
    let (changed, diff) = config
        .set(
            "boundary.xmin.pressure_gradient",
            Some(toml::Value::Float(1.5)),
        )
        .unwrap();
    assert_eq!(diff.applied.len(), 1);
    assert!(matches!(
        changed.face(Face::Xmin),
        BoundaryCondition::VelocityInlet { pressure_gradient, .. } if pressure_gradient == 1.5
    ));
    assert!(is_runtime_key("boundary.ymin.velocity_gradient"));
    let refused = config
        .set(
            "boundary.xmax.layer.thickness",
            Some(toml::Value::Float(0.5)),
        )
        .unwrap_err();
    println!("layer during a run           -> {refused}");
    assert!(
        matches!(refused, SetError::NotRuntime { .. }),
        "{refused:?}"
    );

    // Every problem names its key.
    let face = |body: &str| issue_of(&format!("[boundary.xmin]\n{body}"));
    let (key, reason) = face("type = \"outflow\"\npressure = 1.0\n");
    assert_eq!(key, "boundary.xmin.pressure");
    assert!(
        reason.contains("unknown key") && reason.contains("pressure_gradient"),
        "{reason}"
    );
    let (key, _) =
        face("type = \"wall\"\n[boundary.xmin.layer]\nkind = \"sponge\"\nthickness = 0.2\n");
    assert_eq!(key, "boundary.xmin.layer");
    let (key, reason) = face("type = \"velocity_inlet\"\n");
    assert_eq!(key, "boundary.xmin.velocity");
    assert!(reason.contains("missing"), "{reason}");
    let (key, reason) = face("type = \"far_field\"\nvelocity = \"fast\"\n");
    assert_eq!(key, "boundary.xmin.velocity");
    assert!(reason.contains("string"), "{reason}");
    let (key, _) = face("type = \"outflow\"\nvelocity_gradient = [1.0, 2.0]\n");
    assert_eq!(key, "boundary.xmin.velocity_gradient");
    let (key, reason) = face("type = \"outflow\"\npressure_gradient = nan\n");
    assert_eq!(key, "boundary.xmin.pressure_gradient");
    assert!(reason.contains("finite"), "{reason}");

    let layer = |body: &str| {
        issue_of(&format!(
            "[boundary.xmin]\ntype = \"far_field\"\n[boundary.xmin.layer]\n{body}"
        ))
    };
    let (key, reason) = layer("thickness = 0.2\n");
    assert_eq!(key, "boundary.xmin.layer.kind");
    assert!(reason.contains("missing"), "{reason}");
    let (key, reason) = layer("kind = \"perfect\"\nthickness = 0.2\n");
    assert_eq!(key, "boundary.xmin.layer.kind");
    assert!(
        reason.contains("perfect") && reason.contains("sponge") && reason.contains("pml"),
        "{reason}"
    );
    let (key, reason) = layer("kind = \"sponge\"\n");
    assert_eq!(key, "boundary.xmin.layer.thickness");
    assert!(reason.contains("missing"), "{reason}");
    let (key, reason) = layer("kind = \"sponge\"\nthicknes = 0.2\n");
    assert_eq!(key, "boundary.xmin.layer.thicknes");
    assert!(
        reason.contains("unknown key") && reason.contains("thickness"),
        "{reason}"
    );
    let (key, _) = layer("kind = \"sponge\"\nthickness = -0.2\n");
    assert_eq!(key, "boundary.xmin.layer.thickness");
    let (key, reason) = layer("kind = \"sponge\"\nthickness = 1.5\n");
    assert_eq!(key, "boundary.xmin.layer.thickness");
    assert!(reason.contains("size of the domain"), "{reason}");
    // Thinner than attenuation * dx0 = 1.25 * 0.0625 m: the rate would exceed 1.
    let (key, reason) = layer("kind = \"sponge\"\nthickness = 0.07\n");
    assert_eq!(key, "boundary.xmin.layer.thickness");
    assert!(
        reason.contains("too thin") && reason.contains("0.078125"),
        "{reason}"
    );
    let (key, _) = layer("kind = \"sponge\"\nthickness = 0.2\nattenuation = 0.0\n");
    assert_eq!(key, "boundary.xmin.layer.attenuation");
    let (key, reason) = layer("kind = \"sponge\"\nthickness = 0.2\nviscosity_added = 0.1\n");
    assert_eq!(key, "boundary.xmin.layer.viscosity_thickness");
    assert!(reason.contains("together"), "{reason}");
    let (key, _) = layer("kind = \"sponge\"\nthickness = 0.2\nviscosity_thickness = 0.4\n");
    assert_eq!(key, "boundary.xmin.layer.viscosity_added");
    let (key, _) = layer(
        "kind = \"sponge\"\nthickness = 0.2\nviscosity_thickness = 0.4\nviscosity_added = -1.0\n",
    );
    assert_eq!(key, "boundary.xmin.layer.viscosity_added");
    // Layers of two axes overlap along an edge of the domain, where their rates add up:
    // 1.25 * 0.0625 / 0.125 = 0.625 each is fine alone but not together.
    let corner = |thickness: f64| {
        minimal_plus(&format!(
            "[boundary.xmin]\ntype = \"far_field\"\n[boundary.xmin.layer]\nkind = \"sponge\"\nthickness = {thickness:?}\n[boundary.zmax]\ntype = \"outflow\"\n[boundary.zmax.layer]\nkind = \"sponge\"\nthickness = {thickness:?}\n"
        ))
    };
    let error = corner(0.125).unwrap_err();
    show("two layers in a corner", &error);
    let (key, reason) = key_and_reason(&error);
    assert_eq!(key, "boundary.xmin.layer.thickness");
    assert!(
        reason.contains("xmin, zmax") && reason.contains("0.6250 + 0.6250 = 1.2500"),
        "{reason}"
    );
    assert!(corner(0.25).is_ok());
    // The two layers of one axis meet only when together they are thicker than the
    // domain: 0.625 at each end of x is accepted, 0.6 m of layer from both ends is not.
    let ends = |thickness: f64, attenuation: f64| {
        let layer = format!(
            "kind = \"sponge\"\nthickness = {thickness:?}\nattenuation = {attenuation:?}\n"
        );
        minimal_plus(&format!(
            "[boundary.xmin]\ntype = \"far_field\"\n[boundary.xmin.layer]\n{layer}[boundary.xmax]\ntype = \"far_field\"\n[boundary.xmax.layer]\n{layer}"
        ))
    };
    assert!(ends(0.125, 1.25).is_ok());
    let error = ends(0.6, 6.0).unwrap_err();
    show("two layers of one axis", &error);
    let (key, reason) = key_and_reason(&error);
    assert_eq!(key, "boundary.xmin.layer.thickness");
    assert!(reason.contains("xmin, xmax"), "{reason}");
    // The line of the error is the line of the value, not of the table.
    let error = minimal_plus(
        "[boundary.xmin]\ntype = \"far_field\"\n[boundary.xmin.layer]\nkind = \"sponge\"\nthickness = \"thick\"\n",
    )
    .unwrap_err();
    assert!(
        matches!(&error, ConfigError::Key { key, line: Some(22), .. } if key == "boundary.xmin.layer.thickness"),
        "{error:?}"
    );
}

/// An edit of a layer is ignored during a run, but it does not hold back a change of
/// the face's values made in the same edit; a change of `type` does.
#[test]
fn a_layer_edit_does_not_lock_the_values_of_its_face() {
    let face = |pressure: f64, thickness: f64| {
        minimal_plus(&format!(
            "[boundary.xmin]\ntype = \"far_field\"\npressure = {pressure:?}\n[boundary.xmin.layer]\nkind = \"sponge\"\nthickness = {thickness:?}\n"
        ))
        .unwrap()
    };
    let (old, new) = (face(0.0, 0.25), face(5.0, 0.5));
    let (applied, diff) = old.apply_runtime_changes(&new).unwrap();
    for line in diff.log_lines() {
        println!("{line}");
    }
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(diff.applied[0].key, "boundary.xmin.pressure");
    assert_eq!(diff.ignored.len(), 1);
    assert_eq!(diff.ignored[0].change.key, "boundary.xmin.layer.thickness");
    assert_eq!(diff.ignored[0].reason, IgnoreReason::Fixed);
    let far = applied.face(Face::Xmin);
    assert!(
        matches!(far, BoundaryCondition::FarField { pressure, .. } if pressure == 5.0),
        "{far:?}"
    );
    assert_eq!(far.layer().map(|l| l.thickness), Some(0.25));

    // Removing the layer altogether is the same kind of change.
    let bare = minimal_plus("[boundary.xmin]\ntype = \"far_field\"\npressure = 5.0\n").unwrap();
    let (_, diff) = old.apply_runtime_changes(&bare).unwrap();
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(diff.ignored[0].change.key, "boundary.xmin.layer");

    // A new type is a different setup: the value that came with it is held back.
    let other =
        minimal_plus("[boundary.xmin]\ntype = \"pressure_outlet\"\npressure = 5.0\n").unwrap();
    let (applied, diff) = old.apply_runtime_changes(&other).unwrap();
    assert!(diff.applied.is_empty(), "{:?}", diff.applied);
    assert_eq!(applied, old);
    assert!(diff.ignored.iter().any(|i| matches!(
        &i.reason,
        IgnoreReason::Locked { by } if by == "boundary.xmin.type"
    )));
}

#[test]
fn the_free_stream_is_one_key_of_the_frame() {
    let config = minimal_plus(
        "[frame]\nfree_stream = [30.0, 0.0, 0.0]\n[boundary.xmin]\ntype = \"far_field\"\n",
    )
    .unwrap();
    // The domain moves the other way through fluid at rest.
    assert_eq!(config.frame.free_stream, [30.0, 0.0, 0.0]);
    assert_eq!(config.frame.origin_velocity(), [-30.0, 0.0, 0.0]);
    assert!(!config.frame.is_at_rest());
    assert_eq!(config.frame.axis, None);
    assert_eq!(config.frame.angular_velocity(), [0.0; 3]);
    // The far field holds the undisturbed fluid of the inertial frame: nothing to add.
    assert_eq!(
        config.face(Face::Xmin),
        BoundaryCondition::FarField {
            velocity: [0.0; 3],
            pressure: 0.0,
            layer: None
        }
    );
    assert!(config.lints().is_empty(), "lints: {:?}", config.lints());
    // Writing the free stream at the face as well would count it twice: a note.
    let twice = minimal_plus(
        "[frame]\nfree_stream = [30.0, 0.0, 0.0]\n[boundary.xmin]\ntype = \"far_field\"\nvelocity = [30.0, 0.0, 0.0]\n",
    )
    .unwrap();
    let lints = twice.lints();
    println!("free stream given twice      -> {lints:?}");
    assert_eq!(lints.len(), 1);
    assert!(lints[0].contains("boundary.xmin.velocity") && lints[0].contains("frame.free_stream"));

    // The free stream and the angular velocity change during a run; the axis does not.
    let (changed, diff) = config
        .set_json("frame.free_stream", &serde_json::json!([40, 0, 0]))
        .unwrap();
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(changed.frame.free_stream, [40.0, 0.0, 0.0]);
    assert!(is_runtime_key("frame.omega") && !is_runtime_key("frame.axis"));
    assert!(matches!(
        config.set_json("frame.origin", &serde_json::json!([1, 0, 0])),
        Err(SetError::NotRuntime { .. })
    ));

    // A frame that turns: about an axis through a point.
    let turning =
        minimal_plus("[frame]\naxis = [0.0, 0.0, 2.0]\norigin = [0.5, 0.5, 0.0]\nomega = 3.0\n")
            .unwrap();
    assert_eq!(turning.frame.angular_velocity(), [0.0, 0.0, 3.0]);
    assert_eq!(turning.frame.origin, [0.5, 0.5, 0.0]);
    let (key, reason) = issue_of("[frame]\nomega = 3.0\n");
    assert_eq!(key, "frame.axis");
    assert!(reason.contains("required"), "{reason}");
    let (key, _) = issue_of("[frame]\naxis = [0.0, 0.0, 0.0]\nomega = 3.0\n");
    assert_eq!(key, "frame.axis");
    let (key, _) = issue_of("[frame]\nfree_stream = [inf, 0.0, 0.0]\n");
    assert_eq!(key, "frame.free_stream");
    let (key, reason) = issue_of("[frame]\nvelocity = [1.0, 0.0, 0.0]\n");
    assert_eq!(key, "frame.velocity");
    assert!(
        reason.contains("unknown key") && reason.contains("free_stream"),
        "{reason}"
    );
    // The angular velocity cannot be switched on during a run without an axis.
    let refused = config
        .set_json("frame.omega", &serde_json::json!(2.0))
        .unwrap_err();
    println!("omega without an axis        -> {refused}");
    assert!(refused.to_string().contains("frame.axis"), "{refused}");
    // A new axis with a new angular velocity belongs to another setup.
    let other =
        minimal_plus("[frame]\naxis = [1.0, 0.0, 0.0]\norigin = [0.5, 0.5, 0.0]\nomega = 4.0\n")
            .unwrap();
    let (applied, diff) = turning.apply_runtime_changes(&other).unwrap();
    assert_eq!(applied, turning);
    assert!(diff.ignored.iter().any(|i| i.change.key == "frame.omega"
        && i.reason
            == IgnoreReason::Locked {
                by: "frame.axis".to_string()
            }));
}

#[test]
fn a_wall_can_turn_in_itself() {
    let geometry = "[[geometry]]\nname = \"wheel\"\nfile = \"wheel.stl\"\n[[geometry]]\nfile = \"parts/shaft.obj\"\n";
    let config = minimal_plus(&format!(
        "{geometry}[[rotating_wall]]\nface = \"zmax\"\naxis = [0, 0, -1]\norigin = [0.5, 0.5, 1.0]\nomega = 2.0\n[[rotating_wall]]\ngeometry = \"wheel\"\naxis = [0, 1, 0]\norigin = [0.3, 0.0, 0.2]\nomega = 95.0\n[[rotating_wall]]\ngeometry = \"shaft\"\naxis = [1, 0, 0]\norigin = [0.0, 0.5, 0.5]\nomega = -10.0\n"
    ))
    .unwrap();
    assert_eq!(config.rotating_wall.len(), 3);
    assert_eq!(config.rotating_wall[0].face, Some(Face::Zmax));
    assert_eq!(config.rotating_wall[0].label(), "face zmax");
    assert_eq!(config.rotating_wall[1].geometry.as_deref(), Some("wheel"));
    assert_eq!(config.rotating_wall[2].label(), "geometry shaft");
    assert_eq!(
        Config::from_toml_str(&config.to_toml_string().unwrap()).unwrap(),
        config
    );
    // The angular velocity is a runtime key; which wall turns, and about what, is not.
    let (changed, diff) = config
        .set_json("rotating_wall[1].omega", &serde_json::json!(120))
        .unwrap();
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(changed.rotating_wall[1].omega, 120.0);
    assert!(matches!(
        config.set_json("rotating_wall[1].geometry", &serde_json::json!("shaft")),
        Err(SetError::NotRuntime { .. })
    ));

    let wall = |body: &str| issue_of(&format!("{geometry}[[rotating_wall]]\n{body}"));
    let rest = "axis = [0, 0, 1]\norigin = [0.5, 0.5, 1.0]\nomega = 2.0\n";
    let (key, reason) = wall(rest);
    assert_eq!(key, "rotating_wall[0].face");
    assert!(
        reason.contains("face") && reason.contains("geometry"),
        "{reason}"
    );
    let (key, _) = wall(&format!("face = \"zmax\"\ngeometry = \"wheel\"\n{rest}"));
    assert_eq!(key, "rotating_wall[0].geometry");
    let (key, reason) = wall(&format!("geometry = \"weel\"\n{rest}"));
    assert_eq!(key, "rotating_wall[0].geometry");
    assert!(
        reason.contains("`wheel`") && reason.contains("`shaft`"),
        "{reason}"
    );
    let (key, reason) =
        wall("face = \"zmax\"\naxis = [0, 1, 1]\norigin = [0.5, 0.5, 1.0]\nomega = 2.0\n");
    assert_eq!(key, "rotating_wall[0].axis");
    assert!(reason.contains("normal to the face"), "{reason}");
    let (key, _) =
        wall("face = \"zmax\"\naxis = [0, 0, 0]\norigin = [0.5, 0.5, 1.0]\nomega = 2.0\n");
    assert_eq!(key, "rotating_wall[0].axis");
    let (key, reason) = wall(&format!("face = \"top\"\n{rest}"));
    assert_eq!(key, "rotating_wall[0].face");
    assert!(reason.contains("zmax"), "{reason}");
    let (key, _) = wall("face = \"zmax\"\naxis = [0, 0, 1]\norigin = [0.5, 0.5, 1.0]\n");
    assert_eq!(key, "rotating_wall[0].omega");
    // Only a wall can turn in itself.
    let (key, reason) = issue_of(&format!(
        "[boundary.zmax]\ntype = \"symmetry\"\n[[rotating_wall]]\nface = \"zmax\"\n{rest}"
    ));
    assert_eq!(key, "rotating_wall[0].face");
    assert!(
        reason.contains("symmetry") && reason.contains("not a wall"),
        "{reason}"
    );
    // One entry per wall.
    let (key, reason) = wall(&format!(
        "geometry = \"wheel\"\n{rest}[[rotating_wall]]\ngeometry = \"wheel\"\n{rest}"
    ));
    assert_eq!(key, "rotating_wall[1].geometry");
    assert!(reason.contains("more than one"), "{reason}");
}

#[test]
fn commanded_quantities_can_have_a_schedule() {
    // Every commanded quantity is a runtime key: a change during a run starts a
    // transition, as a schedule entry does.
    for pattern in COMMANDED_KEYS {
        let key = pattern.replace('*', "xmin").replace("[]", "[0]");
        assert!(is_commanded_key(&key), "{key}");
        assert!(
            is_runtime_key(&key),
            "{key} is commanded but not a runtime key"
        );
    }
    assert!(!is_commanded_key("fluid.viscosity") && !is_commanded_key("frame.axis"));

    let setup = "[boundary.zmax]\ntype = \"wall\"\nvelocity = [1.0, 0.0, 0.0]\n[boundary.xmin]\ntype = \"far_field\"\n[boundary.xmax]\ntype = \"outflow\"\n[frame]\naxis = [0, 0, 1]\n[[rotating]]\nname = \"rotor\"\naxis = [0, 0, 1]\norigin = [0.5, 0.5, 0.5]\nomega = 100.0\nshape = { type = \"sphere\", radius = 0.1 }\n[startup]\nramp_time = 4.0\n";
    let config = minimal_plus(&format!(
        "{setup}[[schedule]]\nkey = \"boundary.zmax.velocity\"\nstart = 20.0\nvalue = [0.5, 0, 0]\nduration = 2.0\n[[schedule]]\nkey = \"rotating[0].omega\"\nstart = 10\nvalue = 300\n[[schedule]]\nkey = \"rotating[0].omega\"\nstart = 5.0\nvalue = 200.0\nduration = 0.0\n[[schedule]]\nkey = \"boundary.xmin.pressure\"\nstart = 1.0\nvalue = -2.5\n[[schedule]]\nkey = \"boundary.xmax.velocity_gradient\"\nstart = 1.0\nvalue = [0.0, 0.0, 0.1]\n[[schedule]]\nkey = \"frame.omega\"\nstart = 0.0\nvalue = 1.0\n"
    ))
    .unwrap();
    assert_eq!(config.schedule.len(), 6);
    // The entries of one quantity come in the order of their start times.
    let omega = config.schedule_of("rotating[0].omega");
    let plan: Vec<(f64, ScheduleValue, f64)> = omega
        .iter()
        .map(|e| (e.start, e.value, config.transition_time(e)))
        .collect();
    println!("schedule of rotating[0].omega (start, value, duration): {plan:?}");
    assert_eq!(
        plan,
        [
            (5.0, ScheduleValue::Scalar(200.0), 0.0),
            // Without a duration the transition takes startup.ramp_time.
            (10.0, ScheduleValue::Scalar(300.0), 4.0),
        ]
    );
    // The value of the key itself is where the first transition, from time 0, leads.
    assert_eq!(
        config.commanded_value("rotating[0].omega"),
        Ok(ScheduleValue::Scalar(100.0))
    );
    assert_eq!(
        config.commanded_value("boundary.zmax.velocity"),
        Ok(ScheduleValue::Vector([1.0, 0.0, 0.0]))
    );
    assert!(config.schedule_of("frame.free_stream").is_empty());
    assert_eq!(
        Config::from_toml_str(&config.to_toml_string().unwrap()).unwrap(),
        config
    );
    // A schedule is read when the run starts: an edit during the run is reported, not
    // applied.
    assert!(!is_runtime_key("schedule") && !is_runtime_key("schedule[0].value"));
    let lid = |value: f64| {
        minimal_plus(&format!(
            "{setup}[[schedule]]\nkey = \"boundary.zmax.velocity\"\nstart = 20.0\nvalue = [{value:?}, 0, 0]\nduration = 2.0\n"
        ))
        .unwrap()
    };
    let (one, edited) = (lid(0.5), lid(0.25));
    let (applied, diff) = one.apply_runtime_changes(&edited).unwrap();
    assert_eq!(applied, one);
    assert_eq!(diff.ignored.len(), 1);
    assert_eq!(diff.ignored[0].change.key, "schedule[0].value");
    assert_eq!(diff.ignored[0].reason, IgnoreReason::Fixed);

    let entry = |body: &str| issue_of(&format!("{setup}[[schedule]]\n{body}"));
    let (key, reason) = entry("key = \"fluid.viscosity\"\nstart = 1.0\nvalue = 1e-5\n");
    assert_eq!(key, "schedule[0].key");
    assert!(
        reason.contains("not a commanded quantity") && reason.contains("frame.free_stream"),
        "{reason}"
    );
    // The face is a wall: it has a velocity but no pressure.
    let (key, reason) = entry("key = \"boundary.zmax.pressure\"\nstart = 1.0\nvalue = 1.0\n");
    assert_eq!(key, "schedule[0].key");
    assert!(
        reason.contains("does not exist") && reason.contains("\"wall\""),
        "{reason}"
    );
    let (key, reason) = entry("key = \"rotating[3].omega\"\nstart = 1.0\nvalue = 1.0\n");
    assert_eq!(key, "schedule[0].key");
    assert!(reason.contains("does not exist"), "{reason}");
    let (key, reason) = entry("key = \"boundary.zmax.velocity\"\nstart = 1.0\nvalue = 0.5\n");
    assert_eq!(key, "schedule[0].value");
    assert!(reason.contains("three numbers"), "{reason}");
    let (key, reason) = entry("key = \"frame.omega\"\nstart = 1.0\nvalue = [0, 0, 1]\n");
    assert_eq!(key, "schedule[0].value");
    assert!(reason.contains("one number"), "{reason}");
    let (key, reason) = entry("key = \"boundary.zmax.velocity\"\nstart = 1.0\nvalue = \"fast\"\n");
    assert_eq!(key, "schedule[0].value");
    assert!(
        reason.contains("a number or a list of three numbers"),
        "{reason}"
    );
    // A wall moves in its own plane, at every time.
    let (key, reason) =
        entry("key = \"boundary.zmax.velocity\"\nstart = 1.0\nvalue = [0, 0, 0.5]\n");
    assert_eq!(key, "schedule[0].value");
    assert!(reason.contains("own plane"), "{reason}");
    let (key, _) = entry("key = \"frame.omega\"\nstart = -1.0\nvalue = 1.0\n");
    assert_eq!(key, "schedule[0].start");
    let (key, _) = entry("key = \"frame.omega\"\nstart = 1.0\nvalue = 1.0\nduration = -2.0\n");
    assert_eq!(key, "schedule[0].duration");
    let (key, _) = entry("key = \"frame.omega\"\nstart = 1.0\nvalue = inf\n");
    assert_eq!(key, "schedule[0].value");
    let (key, _) = entry("key = \"frame.omega\"\nvalue = 1.0\n");
    assert_eq!(key, "schedule[0].start");
    let (key, reason) = entry(
        "key = \"frame.omega\"\nstart = 1.0\nvalue = 1.0\n[[schedule]]\nkey = \"frame.omega\"\nstart = 1.0\nvalue = 2.0\n",
    );
    assert_eq!(key, "schedule[1].start");
    assert!(reason.contains("already"), "{reason}");
    // A frame that is to turn later needs its axis from the start.
    let (key, _) = issue_of("[[schedule]]\nkey = \"frame.omega\"\nstart = 1.0\nvalue = 1.0\n");
    assert_eq!(key, "frame.axis");
    // An entry that starts after the end of the run is pointed out.
    let late = minimal_plus(
        "[run]\nmax_time = 5.0\n[[schedule]]\nkey = \"frame.free_stream\"\nstart = 6.0\nvalue = [1, 0, 0]\n",
    )
    .unwrap();
    let lints = late.lints();
    println!("schedule after the end       -> {lints:?}");
    assert_eq!(lints.len(), 1);
    assert!(lints[0].contains("schedule[0]") && lints[0].contains("run.max_time"));
}

#[test]
fn a_run_can_start_from_a_solution_in_a_file() {
    // The file alone is enough for a volume file of this solver.
    let config = minimal_plus("[initial]\nfile = \"coarse/vtk/coarse_00012000.vtu\"\n").unwrap();
    let initial = config.initial.as_ref().unwrap();
    assert_eq!(initial.data, SourceData::Auto);
    assert!(!initial.equilibrium_only && !initial.is_table());
    assert_eq!(
        (initial.scale, initial.rotate, initial.translate),
        (1.0, [0.0; 3], [0.0; 3])
    );
    assert_eq!(initial.columns.velocity.names(), ["velocity"]);
    assert_eq!(initial.columns.pressure.as_deref(), Some("pressure"));
    assert_eq!(initial.columns.density, None);
    assert_eq!(initial.columns.coordinates.names(), ["x", "y", "z"]);
    assert_eq!(initial.source, InitialSource::default());
    assert_eq!(
        (initial.source.velocity, initial.source.density),
        (None, None)
    );
    assert!(initial.frame.is_at_rest());
    assert_eq!(initial.interpolation, InterpolationConfig::default());
    assert_eq!(
        (
            initial.interpolation.neighbors,
            initial.interpolation.average_min_points,
            initial.interpolation.cover_factor
        ),
        (32, 8, 2.0)
    );
    assert_eq!(
        initial.resolved_file(Path::new("cases")),
        Path::new("cases").join("coarse/vtk/coarse_00012000.vtu")
    );

    // A table from another code, in millimetres, turned and moved into place.
    let config = minimal_plus(
        r#"
[initial]
file = "fvm/solution.csv"
equilibrium_only = true
scale = 2.0
rotate = [0.0, 0.0, 90.0]
translate = [0.1, 0.0, 0.0]
[initial.columns]
velocity = ["Ux", "Uy", "Uz"]
density = "rho"
temperature = "T"
eddy_viscosity = "nut"
mask = "valid"
mask_value = 1
coordinates = ["Points:0", "Points:1"]
[initial.source]
length_unit = 0.001
velocity_unit = 1.0
pressure_unit = 100.0
velocity = 8.0
pressure = 1013.25
density = 1.2
[initial.frame]
free_stream = [8.0, 0.0, 0.0]
[initial.interpolation]
neighbors = 16
average_min_points = 4
cover_factor = 3.0
cover_distance = 0.05
blend_width = 0.1
"#,
    )
    .unwrap();
    let initial = config.initial.as_ref().unwrap();
    assert!(initial.is_table() && initial.equilibrium_only);
    assert_eq!(initial.columns.velocity.names(), ["Ux", "Uy", "Uz"]);
    assert_eq!(
        initial.columns.coordinates.names(),
        ["Points:0", "Points:1"]
    );
    assert_eq!(initial.columns.mask_value, 1.0);
    assert_eq!(initial.source.velocity, Some(8.0));
    assert_eq!(initial.frame.origin_velocity(), [-8.0, 0.0, 0.0]);
    assert_eq!(initial.interpolation.cover_distance, Some(0.05));
    // The placement is that of [[geometry]]: the same angles give the same matrix.
    let geometry = minimal_plus(
        "[[geometry]]\nfile = \"a.stl\"\nscale = 2.0\nrotate = [0.0, 0.0, 90.0]\ntranslate = [0.1, 0.0, 0.0]\n",
    )
    .unwrap();
    let (r, m) = (initial.rotation(), geometry.geometry[0].matrix());
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (r[i][j] * initial.scale - m[i][j]).abs() < 1e-15,
                "{r:?} {m:?}"
            );
        }
    }
    assert!(
        (r[1][0] - 1.0).abs() < 1e-15 && r[0][0].abs() < 1e-15,
        "{r:?}"
    );
    let text = config.to_toml_string().unwrap();
    assert!(
        text.contains("velocity = [\"Ux\", \"Uy\", \"Uz\"]"),
        "{text}"
    );
    assert_eq!(Config::from_toml_str(&text).unwrap(), config);
    // Nothing of it can change during a run.
    let fixed = config
        .entries()
        .iter()
        .filter(|e| e.key.starts_with("initial."))
        .inspect(|e| assert!(!e.runtime, "{} must not be a runtime key", e.key))
        .count();
    println!("keys of [initial] in the full example, all fixed: {fixed}");
    assert_eq!(fixed, 28);

    let initial = |body: &str| issue_of(&format!("[initial]\n{body}"));
    let (key, reason) = initial("data = \"cell\"\n");
    assert_eq!(key, "initial.file");
    assert!(reason.contains("missing"), "{reason}");
    let (key, reason) = initial("file = \"solution.h5\"\n");
    assert_eq!(key, "initial.file");
    assert!(
        reason.contains(".vtu") && reason.contains(".csv"),
        "{reason}"
    );
    let (key, reason) = initial("file = \"a.vtu\"\ndata = \"both\"\n");
    assert_eq!(key, "initial.data");
    assert!(
        reason.contains("auto") && reason.contains("point"),
        "{reason}"
    );
    let (key, _) = initial("file = \"a.vtu\"\nscale = 0.0\n");
    assert_eq!(key, "initial.scale");
    let (key, reason) = initial("file = \"a.vtu\"\n[initial.columns]\nvelocity = [\"u\", \"v\"]\n");
    assert_eq!(key, "initial.columns.velocity");
    assert!(reason.contains("three"), "{reason}");
    let (key, reason) = initial("file = \"a.vtu\"\n[initial.columns]\nvelocity = 3\n");
    assert_eq!(key, "initial.columns.velocity");
    assert!(reason.contains("column name"), "{reason}");
    let (key, _) = initial("file = \"a.csv\"\n[initial.columns]\ncoordinates = [\"x\"]\n");
    assert_eq!(key, "initial.columns.coordinates");
    let (key, _) = initial("file = \"a.vtu\"\n[initial.columns]\ndensity = \"\"\n");
    assert_eq!(key, "initial.columns.density");
    let (key, _) = initial("file = \"a.vtu\"\n[initial.source]\nlength_unit = -1.0\n");
    assert_eq!(key, "initial.source.length_unit");
    let (key, _) = initial("file = \"a.vtu\"\n[initial.source]\nvelocity = 0.0\n");
    assert_eq!(key, "initial.source.velocity");
    let (key, _) = initial("file = \"a.vtu\"\n[initial.frame]\nomega = 1.0\n");
    assert_eq!(key, "initial.frame.axis");
    let (key, _) = initial("file = \"a.vtu\"\n[initial.interpolation]\nneighbors = 0\n");
    assert_eq!(key, "initial.interpolation.neighbors");
    let (key, _) = initial("file = \"a.vtu\"\n[initial.interpolation]\nblend_width = 0.0\n");
    assert_eq!(key, "initial.interpolation.blend_width");
    // The settle phase is not part of the schema.
    let (key, reason) = initial("file = \"a.vtu\"\n[initial.settle]\nsteps = 100\n");
    assert_eq!(key, "initial.settle");
    assert!(reason.contains("unknown key"), "{reason}");
}

#[test]
fn the_steady_tolerance_and_the_precision_of_volume_files() {
    let config = minimal();
    assert_eq!(config.run.steady_tolerance, None);
    let with =
        minimal_plus("[run]\nsteady_tolerance = 1e-6\n[output.vtk]\nprecision = \"float64\"\n")
            .unwrap();
    assert_eq!(with.run.steady_tolerance, Some(1.0e-6));
    assert_eq!(with.output.vtk.precision, FloatPrecision::Float64);
    // Both change during a run; removing the tolerance ends the search for a steady
    // state.
    let (changed, diff) = config
        .set_json("run.steady_tolerance", &serde_json::json!(1e-5))
        .unwrap();
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(changed.run.steady_tolerance, Some(1.0e-5));
    let (cleared, _) = changed
        .set_json("run.steady_tolerance", &serde_json::Value::Null)
        .unwrap();
    assert_eq!(cleared.run.steady_tolerance, None);
    let (changed, _) = config
        .set_json("output.vtk.precision", &serde_json::json!("float64"))
        .unwrap();
    assert_eq!(changed.output.vtk.precision, FloatPrecision::Float64);
    let (key, _) = issue_of("[run]\nsteady_tolerance = 0.0\n");
    assert_eq!(key, "run.steady_tolerance");
    let (key, _) = issue_of("[run]\nsteady_tolerance = -1e-6\n");
    assert_eq!(key, "run.steady_tolerance");
    let (key, reason) = issue_of("[output.vtk]\nprecision = \"double\"\n");
    assert_eq!(key, "output.vtk.precision");
    assert!(
        reason.contains("float32") && reason.contains("float64"),
        "{reason}"
    );

    // The arrays of a volume file take the precision of the configuration, and the
    // file says so. Density near 1.2 kg/m^3 with deviations of 5e-6 and less.
    let dir = std::env::temp_dir().join(format!("lbm-io-precision-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let patches = [PatchGeom {
        origin: [0.0; 3],
        dx: 0.25,
        level: 0,
    }];
    let deviation: Vec<f64> = (0..64)
        .map(|c| 1.0e-5 * ((c * 37 % 64) as f64 / 64.0 - 0.5))
        .collect();
    let flags = [0u8; 64];
    let (density0, pressure_scale) = (1.2, 1.2 * 340.0 * 340.0);
    let mut types = Vec::new();
    for vtk in [&config.output.vtk, &with.output.vtk] {
        let arrays = [
            vtk.array(
                "density",
                FieldView::scalar(&deviation[..]).scaled(density0, density0),
            ),
            vtk.array(
                "pressure",
                FieldView::scalar(&deviation[..]).scaled(pressure_scale, 0.0),
            ),
            vtk.array("flags", FieldView::scalar(&flags[..])),
        ];
        let path = dir.join(format!("{:?}.vtu", vtk.precision));
        let options = VtuOptions {
            compression: None,
            ..VtuOptions::default()
        };
        write_vtu(&path, &PatchSet::new(&patches), &arrays, &options).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        let kind = |name: &str| {
            let tag = format!("Name=\"{name}\"");
            let line = text.lines().find(|l| l.contains(&tag)).unwrap();
            let after = line.split("type=\"").nth(1).unwrap();
            after.split('"').next().unwrap().to_string()
        };
        types.push([kind("density"), kind("pressure"), kind("flags")]);
    }
    std::fs::remove_dir_all(&dir).unwrap();
    println!("array types (density, pressure, flags) at float32 and float64: {types:?}");
    assert_eq!(types[0], ["Float32", "Float32", "UInt8"]);
    assert_eq!(types[1], ["Float64", "Float64", "UInt8"]);

    // What single precision costs a run that starts from the file: the density
    // deviation read back from `density` and from `pressure`, relative to the
    // reference density.
    let error = |scale: f64, offset: f64| {
        deviation
            .iter()
            .map(|d| ((((d * scale + offset) as f32) as f64 - offset) / scale - d).abs())
            .fold(0.0, f64::max)
    };
    let (from_density, from_pressure) = (error(density0, density0), error(pressure_scale, 0.0));
    println!(
        "largest error of the density deviation read back from Float32: {from_density:.3e} from `density`, {from_pressure:.3e} from `pressure` (deviations up to 5e-6; bounds 1e-7 and 1e-12)"
    );
    assert!(from_density > 1.0e-9 && from_density < 1.0e-7);
    assert!(from_pressure < 1.0e-12);
}

// ==================== matched layer (docs/spec/boundary.md 8.1): begin
/// `kind = "pml"`: a matched layer has its own default strength (8, against 1.25 for a
/// sponge), its rate per step must not exceed 0.2, and it must not meet the layer of the
/// opposite face.
#[test]
fn a_matched_layer_has_its_own_default_and_limit() {
    let face = |body: &str| {
        minimal_plus(&format!(
            "[boundary.xmin]\ntype = \"far_field\"\n[boundary.xmin.layer]\n{body}"
        ))
    };
    // The default 8 needs 8 * dx0 / 0.2 = 2.5 m, more than this 1 m domain: the default
    // shows in the error below. Here a layer at the limit, 2 * 0.0625 / 0.625 = 0.2.
    assert_eq!(
        LayerKind::Pml.default_attenuation(),
        LayerConfig::PML_DEFAULT_ATTENUATION
    );
    let config = face("kind = \"pml\"\nthickness = 0.625\nattenuation = 2.0\n")
        .expect("a matched layer");
    let layer = config.face(Face::Xmin).layer().cloned().expect("layer");
    assert_eq!(layer.kind, LayerKind::Pml);
    assert_eq!(layer.sigma_max(0.0625), LayerConfig::PML_SIGMA_LIMIT);
    let sponge = face("kind = \"sponge\"\nthickness = 1.0\n").expect("a sponge");
    assert_eq!(
        sponge.face(Face::Xmin).layer().map(|l| l.attenuation),
        Some(LayerConfig::DEFAULT_ATTENUATION)
    );
    let text = config.to_toml_string().expect("toml");
    assert!(text.contains("kind = \"pml\""), "{text}");
    assert_eq!(Config::from_toml_str(&text).expect("round trip"), config);
    // the default 8: 8 * 0.0625 / 1.0 = 0.5, too thin for a matched layer, fine for a sponge
    let error = face("kind = \"pml\"\nthickness = 1.0\n").unwrap_err();
    show("a thin matched layer", &error);
    let (key, reason) = key_and_reason(&error);
    assert_eq!(key, "boundary.xmin.layer.thickness");
    assert!(
        reason.contains("matched layer")
            && reason.contains("0.5000")
            && reason.contains("at least 2.5 m"),
        "{reason}"
    );
    assert!(face("kind = \"sponge\"\nthickness = 1.0\nattenuation = 8.0\n").is_ok());
    assert!(face("kind = \"pml\"\nthickness = 1.0\nattenuation = 3.0\n").is_ok());
    // a matched layer and the layer of the opposite face that meet
    let ends = |kind: &str| {
        minimal_plus(&format!(
            "[boundary.xmin]\ntype = \"far_field\"\n[boundary.xmin.layer]\nkind = \"{kind}\"\nthickness = 0.6\nattenuation = 1.5\n[boundary.xmax]\ntype = \"far_field\"\n[boundary.xmax.layer]\nkind = \"sponge\"\nthickness = 0.6\nattenuation = 4.0\n"
        ))
    };
    assert!(ends("sponge").is_ok());
    let error = ends("pml").unwrap_err();
    show("a matched layer meets the opposite one", &error);
    let (key, reason) = key_and_reason(&error);
    assert_eq!(key, "boundary.xmin.layer.thickness");
    assert!(
        reason.contains("overlaps the layer of the opposite face"),
        "{reason}"
    );
}
// ==================== matched layer: end

#[test]
fn slice_data_files_are_understood_and_checked() {
    let text = format!(
        "{MINIMAL}\n[[output.slice_data]]\nname = \"wing\"\nplane = \"z\"\nposition = 0.5\nfields = [\"velocity\", \"pressure\", \"schlieren\"]\ninterval = 1\nwindow = [0.0, 0.5, 0.0, 0.5]\n"
    );
    let config = Config::from_toml_str(&text).unwrap();
    assert_eq!(config.output.slice_data.len(), 1);
    let data = &config.output.slice_data[0];
    assert_eq!(data.fields, [Field::Velocity, Field::Pressure, Field::Schlieren]);
    assert_eq!((data.interval, data.compress, data.max_side), (1, true, 4096));
    assert_eq!(data.plane().position, 0.5);
    let options = data.options();
    assert_eq!((options.window, options.pixel_size, options.scale), (Some([0.0, 0.5, 0.0, 0.5]), None, 1));
    // written out and read again it is the same
    let again = Config::from_toml_str(&config.to_toml_string().unwrap()).unwrap();
    assert_eq!(again.output.slice_data, config.output.slice_data);

    // no fields, a field twice, a name twice, a plane outside the domain
    for (change, key) in [
        ("fields = [\"velocity\", \"pressure\", \"schlieren\"]", "fields = []"),
        ("fields = [\"velocity\", \"pressure\", \"schlieren\"]", "fields = [\"pressure\", \"pressure\"]"),
        ("position = 0.5", "position = 1.0e3"),
        ("window = [0.0, 0.5, 0.0, 0.5]", "window = [0.5, 0.0, 0.0, 0.5]"),
    ] {
        let bad = text.replace(change, key);
        assert_ne!(bad, text);
        let error = Config::from_toml_str(&bad).unwrap_err().to_string();
        assert!(error.contains("output.slice_data[0]"), "{key}: {error}");
    }
    let twice = format!("{text}\n[[output.slice_data]]\nname = \"wing\"\nplane = \"x\"\nposition = 0.5\nfields = [\"density\"]\n");
    let error = Config::from_toml_str(&twice).unwrap_err().to_string();
    assert!(error.contains("output.slice_data[1].name"), "{error}");

    // a change of the list while the run goes replaces the list, and leaves the PNG slices
    let more = text.replace("interval = 1", "interval = 4");
    let new = Config::from_toml_str(&more).unwrap();
    let (applied, diff) = config.apply_runtime_changes(&new).unwrap();
    assert_eq!(applied.output.slice_data[0].interval, 4);
    assert_eq!(applied.output.slice, config.output.slice);
    assert!(diff.ignored.is_empty(), "{diff:?}");
}

/// `devices.cpu_nodes` (amr_pool.md 14.53): read as given, a node number beyond Linux's refused,
/// and a run that does not use the AMR pool says that it ignores the list.
#[test]
fn cpu_nodes_are_read_checked_and_noted() {
    let config = minimal_plus("[devices]\ncpu_nodes = [0, 1, 1]\n").unwrap();
    assert_eq!(config.devices.cpu_nodes, vec![0, 1, 1]);
    let lints = config.lints();
    assert!(
        lints.iter().any(|l| l.contains("devices.cpu_nodes")),
        "{lints:?}"
    );
    let error = minimal_plus("[devices]\ncpu_nodes = [5000]\n").unwrap_err();
    let (key, reason) = key_and_reason(&error);
    println!("{key}: {reason}");
    assert_eq!(key, "devices.cpu_nodes");
}
