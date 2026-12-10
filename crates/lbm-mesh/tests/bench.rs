//! Short benchmark on a mesh of about one million patches: regrid time and topology memory.
//! Times are wall-clock on a machine that other jobs may share; they are printed, not asserted.

mod common;

use std::time::Instant;

use common::describe;
use lbm_mesh::{
    AdaptOptions, Bands, Domain, ForcedLevel, Limits, Partition, PatchKey, Pinned,
    RebalanceOptions, Regrid, RegridConfig, RegridInput, Topology, Tuning, adapt, check_pinned,
    check_topology, check_transfer, max_threads, refine_to_rules, regrid, regrid_pinned,
};

const RADIUS: f64 = 10.0;

fn distance_range(key: PatchKey, centre: [f64; 3]) -> (f64, f64) {
    let (lo, hi) = key.unit_box();
    let (mut near, mut far) = (0.0f64, 0.0f64);
    for a in 0..3 {
        near += (lo[a] - centre[a]).max(centre[a] - hi[a]).max(0.0).powi(2);
        far += (centre[a] - lo[a])
            .abs()
            .max((centre[a] - hi[a]).abs())
            .powi(2);
    }
    (near.sqrt(), far.sqrt())
}

fn cuts(key: PatchKey, centre: [f64; 3]) -> bool {
    let (near, far) = distance_range(key, centre);
    near <= RADIUS && far >= RADIUS
}

/// Smallest and median of a few timings, in milliseconds.
fn time_ms<T>(repeats: usize, mut f: impl FnMut() -> T) -> (f64, f64, T) {
    let mut times = Vec::with_capacity(repeats);
    let mut last = None;
    for _ in 0..repeats {
        let t0 = Instant::now();
        let out = f();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        last = Some(out);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    (times[0], times[times.len() / 2], last.unwrap())
}

#[test]
fn regrid_time_and_memory_for_a_million_patches() {
    // A sphere surface of radius 10 patch edges in a 32^3 box, refined to level 3 with a buffer
    // of one patch.
    let domain = Domain::new([32, 32, 32], [false; 3]).unwrap();
    let base = Topology::uniform(domain).unwrap();
    let centre = [16.0, 16.0, 16.0];
    let rule = move |k: PatchKey| -> u8 { if cuts(k, centre) { 3 } else { 0 } };
    let rules: [&ForcedLevel; 1] = [&rule];
    let cfg = RegridConfig::new(3, Limits::UNLIMITED, Tuning::balanced());
    let t0 = Instant::now();
    let t = refine_to_rules(&base, &cfg, &rules).unwrap();
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;
    let np = t.num_patches();
    let c = t.counts();
    println!("threads used by the mesh crate: {}", max_threads());
    println!(
        "mesh ({build_ms:.0} ms to build from the uniform box in 4 regrids):\n{}",
        describe(&t)
    );
    assert!(np > 900_000 && np < 1_600_000, "{np} patches");

    // Memory of the topology itself.
    let bytes = t.memory_bytes();
    println!(
        "topology memory: {:.1} MB for {} patches = {:.1} bytes per patch = {:.2} bytes per cell ({:.1} per real patch)",
        bytes as f64 / 1e6,
        np,
        bytes as f64 / np as f64,
        bytes as f64 / (np * 64) as f64,
        bytes as f64 / c.real as f64
    );
    assert!((bytes as f64 / np as f64) < 130.0);

    // 1. Explicit marks: the sphere moved by half a patch edge. Patches the new surface cuts are
    //    refined, everything else may merge.
    let moved = [16.5, 16.2, 15.9];
    let mut refine = vec![false; np];
    let mut coarsen = vec![false; np];
    for l in 0..t.num_levels() {
        for p in t.real_range(l) {
            let cut = cuts(t.key(p), moved);
            refine[p as usize] = cut;
            coarsen[p as usize] = !cut;
        }
    }
    let opts = AdaptOptions {
        max_level: 3,
        min_level: 1,
        buffer: 1,
    };
    let (best, median, out) = time_ms(5, || adapt(&t, &opts, &refine, &coarsen).unwrap());
    println!(
        "adapt with explicit marks: {best:.0} ms best, {median:.0} ms median of 5 ({} -> {} patches, {} refined, {} groups merged) = {:.0} ns per old patch",
        np,
        out.topology.num_patches(),
        out.refined,
        out.coarsened_groups,
        best * 1e6 / np as f64
    );
    let (check_ms, _, rep) = time_ms(1, || {
        check_transfer(&t, &out.topology, &out.transfer).unwrap()
    });
    println!(
        "  transfer check: {check_ms:.0} ms; copied {}, prolonged {}, restricted {}, fresh {} ({} kept their index link)",
        rep.copied, rep.prolonged, rep.restricted, rep.fresh, rep.fresh_kept
    );

    // 2. Planned regrid with a budget that binds: the indicator falls off with the distance from
    //    the moved surface and halves per level.
    let mut ind = vec![0.0f64; np];
    for l in 0..t.num_levels() {
        for p in t.real_range(l) {
            let x = t.key(p).unit_centre();
            let r = (0..3)
                .map(|a| (x[a] - moved[a]).powi(2))
                .sum::<f64>()
                .sqrt();
            ind[p as usize] = (-((r - RADIUS) / 0.6).powi(2)).exp() / (1u64 << l) as f64;
        }
    }
    let budget = t.total_cells() * 10 / 7;
    let cfg = RegridConfig::new(3, Limits::cells(budget), Tuning::balanced());
    let run = |previous| -> Regrid {
        regrid(
            &t,
            &cfg,
            &RegridInput {
                indicator: &ind,
                forced: &[],
                previous,
            },
        )
        .unwrap()
    };
    let (best, median, first) = time_ms(3, || run(None));
    let s = &first.stats;
    println!(
        "regrid with threshold search: {best:.0} ms best, {median:.0} ms median of 3; {} evaluations = {:.0} ms each; cells {} -> {} (target {}, {:.4} of it)",
        s.evaluations,
        best / (s.evaluations as f64 + 1.0),
        s.cells_before,
        s.cells_after,
        s.target_cells,
        s.cells_after as f64 / s.target_cells as f64
    );
    println!(
        "  planner work space: {:.1} MB = {:.0} bytes per old patch (on top of the old and the new topology)",
        s.workspace_bytes as f64 / 1e6,
        s.workspace_bytes as f64 / np as f64
    );
    assert!(s.cells_after <= s.target_cells);
    // 3. The same regrid when the thresholds of the previous one are passed in.
    let (best, median, again) = time_ms(3, || run(Some(first.thresholds)));
    println!(
        "regrid with the previous thresholds: {best:.0} ms best, {median:.0} ms median of 3; {} evaluations, held {}",
        again.stats.evaluations, again.stats.held_previous
    );
    assert_eq!(again.topology, first.topology);

    // 4. Supporting operations.
    let leaves = t.leaves();
    let (best, _, rebuilt) = time_ms(3, || Topology::from_leaves(domain, &leaves).unwrap());
    assert_eq!(rebuilt, t);
    println!(
        "from_leaves ({} leaves, sort included): {best:.0} ms",
        leaves.len()
    );
    let (best, _, bytes) = time_ms(3, || t.to_bytes());
    println!(
        "to_bytes: {best:.1} ms for {:.1} MB",
        bytes.len() as f64 / 1e6
    );
    let (best, _, back) = time_ms(3, || Topology::from_bytes(&bytes).unwrap());
    assert_eq!(back, t);
    println!("from_bytes (rebuilds and verifies the layers): {best:.0} ms");
    let (best, _, part) = time_ms(3, || Partition::by_shares(&t, &[0.75, 0.25], None).unwrap());
    println!("partition by shares: {best:.1} ms");
    let (best, _, halo) = time_ms(3, || {
        (0..t.num_levels())
            .map(|l| part.halo(&t, l).len())
            .sum::<usize>()
    });
    println!("halo lists of all levels: {best:.1} ms, {halo} border patches of {np}");
    let (best, _, moved_patches) = time_ms(3, || {
        let mut p = part.clone();
        let times: Vec<f64> = p
            .work()
            .iter()
            .zip([2.0, 1.0])
            .map(|(w, s)| w / s)
            .collect();
        p.rebalance(&times, &RebalanceOptions::default())
            .unwrap()
            .moved
    });
    println!("rebalance (clone included): {best:.1} ms, {moved_patches} patches change owner");
    let (best, _, carried) = time_ms(3, || part.carry_over(&t, &first.topology));
    println!("carry_over to the regridded mesh: {best:.1} ms");
    carried.check(&first.topology).unwrap();
    let (best, _, rep) = time_ms(1, || check_topology(&first.topology).unwrap());
    println!(
        "independent invariant check of the regridded mesh: {best:.0} ms ({} neighbour links)",
        rep.neighbour_links
    );
    println!("note: other jobs share this machine; the timings above may have been disturbed.");
}

/// The same sphere as a wall: band on level 3 with margin 2, no grid inside.
#[test]
fn wall_band_time_for_a_million_patches() {
    let domain = Domain::new([32, 32, 32], [false; 3]).unwrap();
    let centre = [16.0, 16.0, 16.0];
    let touches = move |k: PatchKey| cuts(k, centre);
    let absent = move |k: PatchKey| distance_range(k, centre).1 < RADIUS;
    let mut rows = Vec::new();
    for removal in [false, true] {
        let walls = [Pinned {
            level: 3,
            margin: 2,
            solid_margin: 2,
            touches: &touches,
            absent: if removal { Some(&absent) } else { None },
        }];
        let (best, _, bands) = time_ms(2, || Bands::build(domain, &walls).unwrap());
        let t = bands.base().clone();
        let c = t.counts();
        println!(
            "bands {} the interior: built in {best:.0} ms; {} band patches, {} absent positions; base mesh real {} ghost {} covered {} = {} cells",
            if removal { "without" } else { "with" },
            bands.band_patches(),
            t.holes().len(),
            c.real,
            c.ghost,
            c.covered,
            c.cells()
        );
        rows.push(c.cells());
        if !removal {
            continue;
        }
        let (check_ms, _, rep) = time_ms(1, || check_pinned(&t, &walls).unwrap());
        println!(
            "  wall check from the rules: {check_ms:.0} ms ({} wall patches, {} slots at absent positions)",
            rep.wall_patches, rep.absent_slots
        );
        // A regrid with a smooth indicator around the body; the band is locked.
        let np = t.num_patches();
        let mut ind = vec![0.0f64; np];
        for l in 0..t.num_levels() {
            for p in t.real_range(l) {
                let d = distance_range(t.key(p), [22.0, 16.0, 16.0]).0;
                ind[p as usize] = (-d * d / 50.0).exp() / (1u64 << l) as f64;
            }
        }
        let cfg = RegridConfig::new(
            4,
            Limits::cells(t.total_cells() * 3 / 2),
            Tuning::balanced(),
        );
        let input = RegridInput {
            indicator: &ind,
            forced: &[],
            previous: None,
        };
        let (best, median, out) = time_ms(3, || regrid_pinned(&t, &cfg, &input, &bands).unwrap());
        let (plain, _, _) = time_ms(3, || regrid(&t, &cfg, &input).unwrap());
        println!(
            "  regrid_pinned with threshold search: {best:.0} ms best, {median:.0} ms median of 3; {} evaluations; cells {} -> {} ({} refined, {} groups merged); the same call without the bands: {plain:.0} ms",
            out.stats.evaluations,
            out.stats.cells_before,
            out.stats.cells_after,
            out.stats.refined,
            out.stats.coarsened_groups
        );
        bands.matches(&out.topology).unwrap();
        check_transfer(&t, &out.topology, &out.transfer).unwrap();
    }
    println!(
        "removing the interior saves {:.1} % of the cells of the base mesh",
        100.0 * (1.0 - rows[1] as f64 / rows[0] as f64)
    );
    println!("note: other jobs share this machine; the timings above may have been disturbed.");
}
