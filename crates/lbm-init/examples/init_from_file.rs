//! Reads a table or a VTK file, maps it to the conditions of a target, interpolates it to a
//! box of cells and prints the summary of the initial state.
//!
//! ```text
//! cargo run -p lbm-init --release --example init_from_file -- wake.vtu \
//!     --pressure p --velocity U --source-density 1.2 --source-pressure 101325 \
//!     --lattice-speed 588.9 --dx 0.01 --nu 1.5e-5
//! ```

use std::path::Path;
use std::process::ExitCode;

use lbm_init::conditions::rotation_about;
use lbm_init::{
    Blend, Conditions, CsvOptions, FieldMap, InitOptions, InterpOptions, Model, PointCloud, Target,
    initialize, read_csv, read_vtk,
};

const USAGE: &str = "\
usage: init_from_file FILE --dx M [options]

FILE is a .vtu or .vtk unstructured grid, or a table with a header line (.csv, .txt, .dat).

columns
  --density NAME            density column (used when given)
  --pressure NAME           pressure column
  --velocity NAME           one vector column, or NAME,NAME,NAME for three scalar columns
  --temperature NAME        temperature column
  --eddy-viscosity NAME     kinematic eddy viscosity column (m^2/s)
  --mask NAME               use only the points where this column is 0 (the solver's `flags`)
  --mask-value V            the value of the mask column that marks a usable point (default 0)
  --x NAME --y NAME --z NAME   coordinate columns of a table (default x y z; --z none for a planar table)
  --point-data              take the point data of a VTK file even if the cells carry the velocity

conditions of the source and of the target
  --length-unit M           metres per unit of the coordinates (default 1)
  --scale S                 target size over source size (default 1)
  --rotate AX,AY,AZ,DEG     turn by DEG degrees about the axis (AX, AY, AZ)
  --translate X,Y,Z         shift in metres, after the rotation
  --velocity-unit V         m/s per unit of the velocity columns (default 1)
  --source-velocity U       reference velocity of the source, m/s
  --target-velocity U       reference velocity of the target, m/s
  --frame-velocity X,Y,Z    velocity of the target frame, m/s
  --frame-omega X,Y,Z       angular velocity of the target frame, rad/s
  --frame-origin X,Y,Z      a point on its axis, m
  --pressure-unit P         Pa per unit of the pressure column (default 1)
  --source-pressure P       reference pressure, in the unit of the column (default 0)
  --source-density RHO      reference density (default 1)
  --lattice-speed C         dx/dt of the target in m/s (default 1: velocities are lattice velocities)

target
  --dx M                    cell size in metres
  --origin X,Y,Z            lower corner of the box (default: the bounding box of the source)
  --cells NX,NY,NZ          cells along each axis (default: what covers the source)
  --nu NU                   kinematic viscosity in m^2/s (default 1.5e-5)
  --bulk-ratio R            bulk over shear viscosity (default 0.6)
  --reference DRHO,UX,UY,UZ reference state in lattice units for cells the source does not reach
  --blend-width M           width over which the source goes over into the reference state
  --equilibrium             leave the non-equilibrium part out
";

struct Args {
    file: String,
    map: FieldMap,
    csv: CsvOptions,
    point_data: bool,
    conditions: Conditions,
    dx: f64,
    origin: Option<[f64; 3]>,
    cells: Option<[usize; 3]>,
    nu: f64,
    bulk_ratio: f64,
    reference: Option<[f64; 4]>,
    blend_width: Option<f64>,
    equilibrium: bool,
}

fn numbers<const N: usize>(key: &str, value: &str) -> Result<[f64; N], String> {
    let parts: Vec<f64> = value
        .split(',')
        .map(|v| v.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("{key}: `{value}` is not a list of numbers"))?;
    parts
        .try_into()
        .map_err(|_| format!("{key}: expected {N} numbers separated by commas, got `{value}`"))
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        file: String::new(),
        map: FieldMap::default(),
        csv: CsvOptions::default(),
        point_data: false,
        conditions: Conditions::default(),
        dx: f64::NAN,
        origin: None,
        cells: None,
        nu: 1.5e-5,
        bulk_ratio: 0.6,
        reference: None,
        blend_width: None,
        equilibrium: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(key) = it.next() {
        if !key.starts_with("--") {
            if !args.file.is_empty() {
                return Err(format!("unexpected argument `{key}`"));
            }
            args.file = key;
            continue;
        }
        match key.as_str() {
            "--point-data" => {
                args.point_data = true;
                continue;
            }
            "--equilibrium" => {
                args.equilibrium = true;
                continue;
            }
            _ => {}
        }
        let value = it.next().ok_or_else(|| format!("{key} needs a value"))?;
        let one = |v: &str| numbers::<1>(&key, v).map(|a| a[0]);
        let c = &mut args.conditions;
        match key.as_str() {
            "--density" => args.map.density = Some(value),
            "--pressure" => args.map.pressure = Some(value),
            "--velocity" => args.map.velocity = value.split(',').map(str::to_string).collect(),
            "--temperature" => args.map.temperature = Some(value),
            "--eddy-viscosity" => args.map.eddy_viscosity = Some(value),
            "--mask" => args.map.mask = Some(value),
            "--mask-value" => args.map.mask_value = one(&value)?,
            "--x" => args.csv.x = value,
            "--y" => args.csv.y = value,
            "--z" => args.csv.z = (value != "none").then_some(value),
            "--length-unit" => c.length_unit = one(&value)?,
            "--scale" => c.scale = one(&value)?,
            "--rotate" => {
                let [x, y, z, degrees] = numbers::<4>(&key, &value)?;
                c.rotation = rotation_about([x, y, z], degrees.to_radians());
            }
            "--translate" => c.translation = numbers(&key, &value)?,
            "--velocity-unit" => c.velocity_unit = one(&value)?,
            "--source-velocity" => c.source_velocity = one(&value)?,
            "--target-velocity" => c.target_velocity = one(&value)?,
            "--frame-velocity" => c.frame_velocity = numbers(&key, &value)?,
            "--frame-omega" => c.frame_omega = numbers(&key, &value)?,
            "--frame-origin" => c.frame_origin = numbers(&key, &value)?,
            "--pressure-unit" => c.pressure_unit = one(&value)?,
            "--source-pressure" => c.source_pressure = one(&value)?,
            "--source-density" => c.source_density = one(&value)?,
            "--lattice-speed" => c.lattice_speed = one(&value)?,
            "--dx" => args.dx = one(&value)?,
            "--origin" => args.origin = Some(numbers(&key, &value)?),
            "--cells" => args.cells = Some(numbers::<3>(&key, &value)?.map(|v| v as usize)),
            "--nu" => args.nu = one(&value)?,
            "--bulk-ratio" => args.bulk_ratio = one(&value)?,
            "--reference" => args.reference = Some(numbers(&key, &value)?),
            "--blend-width" => args.blend_width = Some(one(&value)?),
            _ => return Err(format!("unknown option `{key}`")),
        }
    }
    if args.file.is_empty() {
        return Err("no input file".to_string());
    }
    if !(args.dx.is_finite() && args.dx > 0.0) {
        return Err("--dx is required and must be positive".to_string());
    }
    if args.map.velocity.is_empty() {
        return Err("--velocity is required".to_string());
    }
    if args.reference.is_some() != args.blend_width.is_some() {
        return Err("--reference and --blend-width go together".to_string());
    }
    Ok(args)
}

fn describe(cloud: &PointCloud) -> String {
    let columns: Vec<String> = cloud
        .columns
        .iter()
        .map(|c| format!("{} ({})", c.name, c.components))
        .collect();
    format!("{} points; columns: {}", cloud.len(), columns.join(", "))
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let path = Path::new(&args.file);
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let cloud = if extension == "vtu" || extension == "vtk" {
        let data = read_vtk(path)?;
        println!("point data         {}", describe(&data.points));
        println!("cell data          {}", describe(&data.cells));
        if args.point_data {
            data.points
        } else {
            data.pick(&args.map)?
        }
    } else {
        let cloud = read_csv(path, &args.csv)?;
        println!("table              {}", describe(&cloud));
        cloud
    };
    let mut map = args.map.clone();
    if map.volume.is_none() && cloud.column(lbm_init::CELL_VOLUME).is_some() {
        map.volume = Some(lbm_init::CELL_VOLUME.to_string());
    }
    let source = args.conditions.apply(&cloud, &map)?;

    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &source.points {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    println!(
        "source in target   x {:.6} to {:.6} m, y {:.6} to {:.6} m, z {:.6} to {:.6} m",
        lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]
    );
    let dx = args.dx;
    let origin = args.origin.unwrap_or(lo);
    let cells = args
        .cells
        .unwrap_or_else(|| [0, 1, 2].map(|a| (((hi[a] - origin[a]) / dx).ceil() as usize).max(1)));
    let total = cells.iter().map(|c| *c as f64).product::<f64>();
    if total > 2.0e8 {
        return Err(format!(
            "{} x {} x {} cells are too many for this example",
            cells[0], cells[1], cells[2]
        )
        .into());
    }
    println!(
        "target             {} x {} x {} cells of {dx} m from ({:.6}, {:.6}, {:.6}) m",
        cells[0], cells[1], cells[2], origin[0], origin[1], origin[2]
    );
    let target = Target::dense_box(cells, origin, dx, [false; 3]);
    let nu_lattice = args.nu / (dx * args.conditions.lattice_speed);
    println!(
        "viscosity          {} m^2/s is {nu_lattice:.4e} in lattice units",
        args.nu
    );
    let options = InitOptions {
        interp: InterpOptions {
            blend: args
                .reference
                .zip(args.blend_width)
                .map(|(reference, width)| Blend {
                    reference,
                    reference_temperature: 0.0,
                    width,
                }),
            ..InterpOptions::default()
        },
        model: Model::new(nu_lattice, args.bulk_ratio),
        equilibrium_only: args.equilibrium,
    };
    let started = std::time::Instant::now();
    let state = initialize(&source, &target, &options)?;
    println!("{}", state.summary);
    println!(
        "time               {:.2} s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("{message}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
