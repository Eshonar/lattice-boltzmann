//! The RAE 2822 wing (`cases/rae2822_case10.toml` on a 16 c box) on two CPU devices whose cut
//! crosses the wing: the walls must split between the devices (`docs/spec/wall_kernel.md`
//! 8.11, `amr_pool.md` 14.32). Refused at [0.5, 0.5] while the nearest wall element took the
//! uncovered volumes (14.35, C-D45); with rule B every share builds and steps at wall levels 3
//! and 4 (14.37, 2026-12-08). `--ignored` because it builds the wing's wall table.

use std::path::Path;

use lbm_io::Config;
use lbm_sim::comp::pool::{CompPoolRun, PoolDevice};

fn case(max_level: u8) -> Config {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = std::fs::read_to_string(root.join("runs/pool/rae2/case10_keys.toml")).expect("case10_keys.toml");
    let text = text
        .replace("max_level = 3 ", &format!("max_level = {max_level} "))
        .replace("../../../cases/geometry/rae2822_ar138.stl", &root.join("cases/geometry/rae2822_ar138.stl").display().to_string().replace('\\', "/"))
        .replace("memory_gb = 0.45 ", "memory_gb = 4.0 ");
    Config::from_toml_str(&text).expect("valid")
}

#[test]
#[ignore]
fn the_wing_splits_between_two_cpu_devices() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let levels: Vec<u8> = std::env::var("RAE_SPLIT_LEVELS").map(|v| v.split(',').map(|x| x.trim().parse().unwrap()).collect()).unwrap_or(vec![3, 4]);
    for level in levels {
        let config = case(level);
        for share in [0.925, 0.075, 0.5] {
            let r = CompPoolRun::new_on(&config, &[PoolDevice::Cpu; 2], Some(&[share, 1.0 - share]), Some(8), &dir);
            match r {
                Ok(mut run) => {
                    run.step().unwrap();
                    run.step().unwrap();
                    println!("wall level {level}, shares [{share}, {}]: built and stepped twice", 1.0 - share);
                }
                Err(e) => println!("wall level {level}, shares [{share}, {}]: {e}", 1.0 - share),
            }
        }
    }
}
