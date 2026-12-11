//! The lattice and patch constants compiled into the C++ kernels must equal the tables of
//! `lbm-core` (`docs/spec/layout.md` section 1). They are read back through the C ABI twice:
//! as the host compiler evaluated them, and as a GPU kernel computes them at run time.

use lbm_core as core;
use lbm_kernels::cell::{LatticeTables, cpu_lattice_tables, gpu_lattice_tables};

fn compare(t: &LatticeTables, who: &str) {
    assert_eq!(t.q as usize, core::Q, "{who}: Q");
    assert_eq!(t.patch_n as usize, core::PATCH_N, "{who}: PATCH_N");
    assert_eq!(
        t.patch_cells as usize,
        core::PATCH_CELLS,
        "{who}: PATCH_CELLS"
    );
    assert_eq!(t.nbr as usize, core::NBR, "{who}: NBR");
    assert_eq!(t.nbr_self as usize, core::NBR_SELF, "{who}: NBR_SELF");
    assert_eq!(t.macro_ as usize, core::MACRO, "{who}: MACRO");
    assert_eq!(t.flag_fluid, core::FLAG_FLUID as i32, "{who}: FLAG_FLUID");
    assert_eq!(
        t.flag_inactive,
        core::FLAG_INACTIVE as i32,
        "{who}: FLAG_INACTIVE"
    );
    let mut weight_sum = 0.0;
    for q in 0..core::Q {
        assert_eq!(t.c[q], core::C[q], "{who}: direction {q}");
        assert_eq!(t.opp[q] as usize, core::OPP[q], "{who}: opposite of {q}");
        assert_eq!(
            t.w[q].to_bits(),
            core::W[q].to_bits(),
            "{who}: weight {q}: {:e} vs {:e}",
            t.w[q],
            core::W[q]
        );
        weight_sum += t.w[q];
    }
    let mut push_entries = 0;
    for c in 0..core::PATCH_CELLS {
        for q in 0..core::Q {
            let want = core::PUSH[c][q];
            assert_eq!(
                t.push_nbr[c][q], want.nbr,
                "{who}: push slot of cell {c}, q {q}"
            );
            assert_eq!(
                t.push_cell[c][q], want.cell,
                "{who}: push cell of cell {c}, q {q}"
            );
            push_entries += 1;
        }
    }
    println!(
        "{who}: 27 directions, opposites and weights (bitwise, sum - 1 = {:.1e}), \
         {push_entries} push entries equal lbm-core",
        weight_sum - 1.0
    );
}

#[test]
fn cpu_tables_equal_lbm_core() {
    compare(&cpu_lattice_tables().unwrap(), "CPU build");
}

#[test]
fn gpu_tables_equal_lbm_core() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    compare(&gpu_lattice_tables(0).unwrap(), "GPU kernel");
}
