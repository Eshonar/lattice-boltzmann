//! The CPU and the GPU build of the kernels step the same case to the same bits.

mod common;

use common::{Case, advance, differing, distribution_bits};
use lbm_sim::Owner;

fn compare(case: &Case, steps: u64) {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let mut gpu = case.simulation(Owner::Gpu);
    let mut cpu = case.simulation(Owner::Cpu);
    assert_eq!(gpu.work(0)[0].device, 0);
    assert_eq!(cpu.work(0)[0].device, 1);
    assert_eq!(gpu.work(0)[0].patches, 0..gpu.grid().level_patches(0));
    advance(&mut gpu, steps);
    advance(&mut cpu, steps);
    let (f_gpu, f_cpu) = (distribution_bits(&mut gpu), distribution_bits(&mut cpu));
    let different_f = differing(&f_gpu, &f_cpu);
    gpu.sync_macros().unwrap();
    cpu.sync_macros().unwrap();
    let bits = |m: &[f64]| m.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();
    let different_m = differing(&bits(gpu.macros(0)), &bits(cpu.macros(0)));
    let (mass, momentum) = cpu.mass_and_momentum(0);
    println!(
        "{}: {} cells, {steps} steps: {different_f} of {} distribution slots and {different_m} of {} macroscopic values differ between CPU and GPU (mass {mass:+.3e}, x momentum {:+.3e})",
        case.name,
        cpu.fluid_cells(0),
        f_cpu.len(),
        gpu.macros(0).len(),
        momentum[0]
    );
    assert!(momentum[0] != 0.0, "the lid moved nothing");
    assert_eq!(different_f, 0);
    assert_eq!(different_m, 0);
}

#[test]
fn cubic_cavity_is_bit_identical_on_cpu_and_gpu() {
    compare(&Case::cube("cube16", 16), 300);
}

#[test]
fn quasi_two_dimensional_cavity_is_bit_identical_on_cpu_and_gpu() {
    let mut case = Case::cube("flat32", 32);
    case.cells = [32, 4, 32];
    case.periodic = [false, true, false];
    compare(&case, 400);
}

#[test]
fn fixed_point_storage_is_bit_identical_on_cpu_and_gpu() {
    let mut case = Case::cube("cube16_fx64", 16);
    case.storage = "format = \"fx64\"\nfrac_bits = 56";
    compare(&case, 300);
}
