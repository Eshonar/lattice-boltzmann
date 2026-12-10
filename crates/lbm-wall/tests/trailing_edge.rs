//! Sharp trailing edge: a thin wedge whose two faces fall into the same cell near its tip.
//! With sub-cells (`s = 4`) such a cell holds two nodes, one per side; the run must stay
//! finite and conserve mass to rounding.

mod common;

use common::{geometry, out_file, prism, tee};
use lbm_ref::Params;
use lbm_wall::{AxisKind, Face, WallRule, WallSim};

const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

fn wedge(s: u32, half_angle_deg: f64, rule: WallRule) -> (WallSim, f64) {
    let n = [64usize, 32, 1];
    let (tip, len, yc) = (40.0, 30.0, 16.3);
    let h = len * half_angle_deg.to_radians().tan();
    let poly = [(tip - len, yc - h), (tip, yc), (tip - len, yc + h)];
    let mesh = prism(&poly, -2.0, 3.0);
    let geo = geometry(&mesh, n, P3, s, |_| [0.0; 3]);
    let thin = 1.0 / (2.0 * half_angle_deg.to_radians().tan());
    let mut sim = WallSim::new(geo, Params::new(0.02, 0.6), FP, rule);
    sim.set_force(lbm_core::force::Force::uniform([2e-6, 0.0, 0.0]));
    sim.set_equilibrium(|_| (0.0, [0.0; 3]));
    (sim, thin)
}

#[test]
fn sharp_trailing_edge_cell_runs_and_conserves_mass() {
    let mut f = out_file("trailing_edge.txt");
    tee(
        &mut f,
        "wedge, half angle 6 deg, tip at x = 40, in a periodic 64 x 32 box, nu 0.02, body force 2e-6 along x, 4000 steps",
    );
    for (s, rule, label) in [
        (1u32, WallRule::BounceBack, "s = 1, bounce-back"),
        (4, WallRule::BounceBack, "s = 4, bounce-back"),
        (
            4,
            WallRule::WallModel {
                law: lbm_wall::Spalding::default(),
                y_min: 0.75,
            },
            "s = 4, wall model",
        ),
    ] {
        let (mut sim, thin) = wedge(s, 6.0, rule);
        let geo = sim.geometry().clone();
        let (m0, _) = sim.totals();
        sim.run(4000);
        let (m1, _) = sim.totals();
        let mac = sim.macroscopic();
        let finite = mac.iter().all(|m| m.iter().all(|v| v.is_finite()));
        let dm = (m1 - m0).to_f64() / geo.fluid_volume();
        let umax = mac
            .iter()
            .map(|m| m[1].abs().max(m[2].abs()))
            .fold(0.0, f64::max);
        // the two nodes of a split cell: their velocities
        let mut split = Vec::new();
        for slot in 0..geo.cell_nodes.len() {
            let (first, k) = geo.cell_nodes[slot];
            if k > 1 {
                let a = first as usize;
                let b = a + 1;
                split.push(format!(
                    "x {} y {}: V {:.3}/{:.3} u_y {:+.1e}/{:+.1e}",
                    geo.nodes[a].cell[0],
                    geo.nodes[a].cell[1],
                    geo.nodes[a].volume,
                    geo.nodes[b].volume,
                    mac[a][2],
                    mac[b][2]
                ));
            }
        }
        tee(
            &mut f,
            &format!(
                "  {label:<22} nodes {:5}  cells with two nodes {:2}  finite {finite}  max |u| {umax:.2e}  mass change / fluid volume {dm:+.1e} (tolerance 1e-13)",
                geo.nodes.len(),
                geo.split_cells
            ),
        );
        for line in split.iter().take(8) {
            tee(&mut f, &format!("      {line}"));
        }
        tee(
            &mut f,
            &format!(
                "      (the faces share a cell within {thin:.2} cells of the tip; sub-cells resolve the wedge down to {:.2} cells)",
                thin / f64::from(s)
            ),
        );
        assert!(finite && dm.abs() < 1e-13);
        if s > 1 {
            assert!(geo.split_cells > 0, "no cell holds two nodes");
        }
    }
}
