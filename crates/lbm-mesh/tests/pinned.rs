//! Wall bands: a refinement-level interface never passes through a wall, and the inside of a
//! solid that is not solved holds no grid. The geometry is a stand-in given as closures: a
//! sphere and a thin plate.

mod common;

use common::{Rng, checked, cube, describe, options};
use lbm_mesh::{
    Bands, Counts, Domain, ForcedLevel, Limits, MeshError, PatchKey, PatchRule, Pinned,
    PinnedReport, RegridConfig, RegridInput, Role, Topology, Tuning, adapt, adapt_pinned,
    check_pinned, check_transfer, refine_to_rules, refine_to_rules_pinned, regrid, regrid_pinned,
};

/// A ball in level-0 patch edge lengths.
#[derive(Clone, Copy)]
struct Sphere {
    c: [f64; 3],
    r: f64,
}

impl Sphere {
    /// Smallest and largest distance from the centre to the closed box of a patch.
    fn range(&self, key: PatchKey) -> (f64, f64) {
        let (lo, hi) = key.unit_box();
        let (mut near, mut far) = (0.0f64, 0.0f64);
        for a in 0..3 {
            let d_lo = lo[a] - self.c[a];
            let d_hi = hi[a] - self.c[a];
            let n = if d_lo > 0.0 {
                d_lo
            } else if d_hi < 0.0 {
                -d_hi
            } else {
                0.0
            };
            near += n * n;
            far += d_lo.abs().max(d_hi.abs()).powi(2);
        }
        (near.sqrt(), far.sqrt())
    }

    /// The closed box reaches the surface.
    fn on_surface(&self, key: PatchKey) -> bool {
        let (near, far) = self.range(key);
        near <= self.r && self.r <= far
    }

    /// The closed box reaches the solid.
    fn in_reach(&self, key: PatchKey) -> bool {
        self.range(key).0 <= self.r
    }

    /// The box lies entirely inside, at least `depth` below the surface.
    fn inside(&self, key: PatchKey, depth: f64) -> bool {
        self.range(key).1 < self.r - depth
    }
}

/// An axis-aligned plate in level-0 patch edge lengths.
#[derive(Clone, Copy)]
struct Plate {
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Plate {
    fn touches(&self, key: PatchKey) -> bool {
        let (lo, hi) = key.unit_box();
        (0..3).all(|a| lo[a] <= self.hi[a] && self.lo[a] <= hi[a])
    }

    fn inside(&self, key: PatchKey) -> bool {
        let (lo, hi) = key.unit_box();
        (0..3).all(|a| self.lo[a] < lo[a] && hi[a] < self.hi[a])
    }
}

const SPHERE: Sphere = Sphere {
    c: [3.3, 4.1, 3.9],
    r: 1.45,
};
/// Thinner than the finest cell used here (1/32 of a level-0 patch at level 3).
const PLATE: Plate = Plate {
    lo: [6.02, 2.3, 2.6],
    hi: [6.03, 5.6, 5.2],
};

fn wall<'a>(
    level: u8,
    margin: u8,
    touches: &'a PatchRule<'a>,
    absent: Option<&'a PatchRule<'a>>,
) -> Pinned<'a> {
    Pinned {
        level,
        margin,
        solid_margin: margin,
        touches,
        absent,
    }
}

/// Topology and wall checks; panics with the message of the first violation.
fn verified(t: &Topology, walls: &[Pinned<'_>]) -> PinnedReport {
    checked(t);
    match check_pinned(t, walls) {
        Ok(r) => r,
        Err(e) => panic!("wall check failed: {e}\n{}", describe(t)),
    }
}

fn config(max_level: u8, cells: u64, tuning: Tuning) -> RegridConfig {
    RegridConfig::new(max_level, Limits::cells(cells), tuning)
}

fn level_of_point(t: &Topology, x: [f64; 3]) -> Option<usize> {
    t.locate(x).map(|p| t.level_of(p))
}

#[test]
fn bands_keep_their_level_through_regrids() {
    let domain = cube(8, false);
    let on_sphere = |k: PatchKey| SPHERE.on_surface(k);
    let in_sphere = |k: PatchKey| SPHERE.inside(k, 0.0);
    let on_plate = |k: PatchKey| PLATE.touches(k);
    let walls = [
        wall(3, 2, &on_sphere, Some(&in_sphere)),
        wall(2, 2, &on_plate, None),
    ];
    let bands = Bands::build(domain, &walls).expect("bands");
    let base = bands.base().clone();
    let rep0 = verified(&base, &walls);
    println!(
        "base mesh: {} wall patches, {} band patches, {} absent positions (volume {:.3} level-0 patches), {} cells",
        rep0.wall_patches,
        rep0.band_patches,
        rep0.holes,
        rep0.absent_volume,
        base.total_cells()
    );
    print!("{}", describe(&base));
    assert!(rep0.wall_patches > 0 && rep0.holes > 0);
    assert_eq!(
        rep0.covered_on_wall, 0,
        "margin 2 keeps covered patches off the wall"
    );
    assert_eq!(
        (rep0.solid_kept, rep0.free_at_absent),
        (0, 0),
        "a rule without depth leaves no solid behind the band"
    );
    assert_eq!(rep0.band_patches, bands.band_patches());
    assert_eq!(bands.min_cells(), base.total_cells());
    // The centre of the sphere holds no grid, the wall is on its level.
    assert_eq!(base.locate(SPHERE.c), None);
    let on_wall = [SPHERE.c[0] + SPHERE.r, SPHERE.c[1], SPHERE.c[2]];
    assert_eq!(level_of_point(&base, on_wall), Some(3));
    assert_eq!(level_of_point(&base, [6.025, 4.0, 4.0]), Some(2));

    // Initial refinement: a forced box behind the bodies, on top of the bands.
    let wake = |k: PatchKey| -> u8 {
        let (lo, hi) = k.unit_box();
        let hit = lo[0] < 7.9 && hi[0] > 4.9 && (1..3).all(|a| lo[a] < 6.5 && hi[a] > 1.5);
        if hit { 2 } else { 0 }
    };
    let forced: [&ForcedLevel<'_>; 1] = [&wake];
    let cfg = config(4, 4_000_000, Tuning::balanced());
    let mut topo = refine_to_rules_pinned(&base, &cfg, &forced, &bands).expect("initial mesh");
    let rep = verified(&topo, &walls);
    assert_eq!(rep.wall_patches, rep0.wall_patches);
    assert!(topo.total_cells() > base.total_cells());
    println!(
        "initial mesh with the forced box: {} cells (bands alone {})",
        topo.total_cells(),
        base.total_cells()
    );

    // Regrids with indicators that try to refine inside the band, to merge it, and both at
    // random. The band stays, the checks pass, the transfer map stays valid.
    let mut rng = Rng(11);
    let mut previous = None;
    println!(" step  kind            refined  merged   cells    band  wall  absent slots");
    let kinds = [
        "refine band",
        "merge band",
        "random",
        "refine band",
        "merge all",
        "random",
        "random",
        "merge all",
        "refine near",
    ];
    let mut changed = 0usize;
    for (step, kind) in kinds.iter().enumerate() {
        let mut ind = vec![0.0f64; topo.num_patches()];
        for l in 0..topo.num_levels() {
            for p in topo.real_range(l) {
                let key = topo.key(p);
                let in_band = bands.pinned_level(key).is_some();
                ind[p as usize] = match *kind {
                    // Largest inside the band: an unpinned mesh would refine there first.
                    "refine band" => {
                        if in_band {
                            100.0
                        } else {
                            rng.unit()
                        }
                    }
                    // Zero inside the band and around it: an unpinned mesh would merge it.
                    "merge band" => {
                        if in_band {
                            0.0
                        } else {
                            1.0 + rng.unit()
                        }
                    }
                    "merge all" => 0.0,
                    // High right outside the band: the buffer and the balance reach into it.
                    "refine near" => {
                        let d = SPHERE.range(key).0 - SPHERE.r;
                        if !in_band && d > 0.0 && d < 0.6 {
                            50.0
                        } else {
                            0.0
                        }
                    }
                    _ => rng.unit() * if in_band { 10.0 } else { 1.0 },
                };
            }
        }
        let out = regrid_pinned(
            &topo,
            &cfg,
            &RegridInput {
                indicator: &ind,
                forced: &[],
                previous,
            },
            &bands,
        )
        .unwrap_or_else(|e| panic!("step {step}: {e}"));
        let rep = verified(&out.topology, &walls);
        if let Err(e) = check_transfer(&topo, &out.topology, &out.transfer) {
            panic!("step {step}: transfer check failed: {e}");
        }
        bands
            .matches(&out.topology)
            .unwrap_or_else(|e| panic!("step {step}: {e}"));
        assert_eq!(rep.wall_patches, rep0.wall_patches, "step {step}");
        assert_eq!(rep.band_patches, rep0.band_patches, "step {step}");
        assert_eq!(rep.holes, rep0.holes, "step {step}");
        assert_eq!(rep.covered_on_wall, 0, "step {step}");
        assert!(out.stats.cells_after <= out.stats.budget_cells);
        println!(
            "{step:>5}  {kind:<14} {:>8} {:>7} {:>8} {:>6} {:>5} {:>8}",
            out.stats.refined,
            out.stats.coarsened_groups,
            out.stats.cells_after,
            rep.band_patches,
            rep.wall_patches,
            rep.absent_slots
        );
        changed += out.stats.refined + out.stats.coarsened_groups;
        previous = Some(out.thresholds);
        topo = out.topology;
    }
    assert!(
        changed > 0,
        "the regrids must change the mesh outside the bands"
    );

    // Explicit marks: every band patch is marked for refinement, then every patch (the band
    // included) for merging.
    for (name, target, refine_all) in [
        ("refine", "all band patches", true),
        ("merge", "all patches", false),
    ] {
        let np = topo.num_patches();
        let (mut refine, mut coarsen) = (vec![false; np], vec![false; np]);
        for l in 0..topo.num_levels() {
            for p in topo.real_range(l) {
                let in_band = bands.pinned_level(topo.key(p)).is_some();
                refine[p as usize] = refine_all && in_band;
                coarsen[p as usize] = !refine_all;
            }
        }
        for buffer in [0u8, 1, 2] {
            let out = adapt_pinned(&topo, &options(4, buffer), &refine, &coarsen, &bands)
                .unwrap_or_else(|e| panic!("{name}, buffer {buffer}: {e}"));
            let rep = verified(&out.topology, &walls);
            check_transfer(&topo, &out.topology, &out.transfer).expect("transfer");
            assert_eq!(rep.band_patches, rep0.band_patches);
            if refine_all {
                assert_eq!(out.refined, 0, "nothing but band patches was marked");
            }
            println!(
                "explicit {name:<6} of {target}, buffer {buffer}: {} refined, {} groups merged, {} cells",
                out.refined,
                out.coarsened_groups,
                out.topology.total_cells()
            );
        }
    }

    // Merging everything again and again leads back to the mesh the bands started from,
    // whatever the buffer: the band does not keep a refined shell around itself.
    for buffer in [0u8, 1, 2] {
        let mut t = topo.clone();
        let mut calls = 0;
        loop {
            let np = t.num_patches();
            let out = adapt_pinned(
                &t,
                &options(4, buffer),
                &vec![false; np],
                &vec![true; np],
                &bands,
            )
            .unwrap();
            check_transfer(&t, &out.topology, &out.transfer).expect("transfer");
            calls += 1;
            if out.coarsened_groups == 0 {
                break;
            }
            t = out.topology;
        }
        verified(&t, &walls);
        println!(
            "merge everything, buffer {buffer}: back at {} cells after {calls} calls (base {})",
            t.total_cells(),
            base.total_cells()
        );
        assert_eq!(t, base, "buffer {buffer}");
    }

    // Without the bands the same marks do break the wall.
    let np = topo.num_patches();
    let mut refine = vec![false; np];
    for l in 0..topo.num_levels() {
        for p in topo.real_range(l) {
            refine[p as usize] = bands.pinned_level(topo.key(p)).is_some();
        }
    }
    let loose = adapt(&topo, &options(4, 0), &refine, &vec![false; np]).expect("adapt");
    checked(&loose.topology);
    let e = check_pinned(&loose.topology, &walls).expect_err("the wall check must fail");
    println!("unpinned adapt of the same marks: {e}");
    assert!(loose.refined > 0);
}

#[test]
fn a_budget_below_the_bands_is_an_error() {
    let domain = cube(8, false);
    let on_sphere = |k: PatchKey| SPHERE.on_surface(k);
    let in_sphere = |k: PatchKey| SPHERE.inside(k, 0.0);
    let walls = [wall(3, 2, &on_sphere, Some(&in_sphere))];
    let bands = Bands::build(domain, &walls).unwrap();
    let base = bands.base().clone();
    let need = bands.min_cells();
    let ind = vec![1.0f64; base.num_patches()];
    let input = RegridInput {
        indicator: &ind,
        forced: &[],
        previous: None,
    };

    let e = regrid_pinned(
        &base,
        &config(4, need - 1, Tuning::balanced()),
        &input,
        &bands,
    )
    .expect_err("budget below the bands");
    println!("budget {} for bands of {need} cells: {e}", need - 1);
    assert_eq!(
        e,
        MeshError::BandBudget {
            needed_cells: need,
            budget_cells: need - 1
        }
    );
    let e = refine_to_rules_pinned(&base, &config(4, need / 2, Tuning::balanced()), &[], &bands)
        .expect_err("budget below the bands");
    assert!(matches!(e, MeshError::BandBudget { needed_cells, .. } if needed_cells == need));

    // The bands fit exactly: nothing else can be refined, the bands stay.
    let out = regrid_pinned(&base, &config(4, need, Tuning::balanced()), &input, &bands).unwrap();
    verified(&out.topology, &walls);
    assert_eq!(out.stats.cells_after, need);
    assert!(out.stats.unchanged);

    // The bands fit, the ordinary forced rule on top of them does not: the forced levels are
    // dropped, finest first, and the bands stay.
    let everywhere = |_: PatchKey| -> u8 { 3 };
    let forced: [&ForcedLevel<'_>; 1] = [&everywhere];
    let cfg = config(3, need + need / 4, Tuning::balanced());
    let mut topo = base.clone();
    let mut cap = 3u8;
    for _ in 0..4 {
        let ind = vec![0.0f64; topo.num_patches()];
        let out = regrid_pinned(
            &topo,
            &cfg,
            &RegridInput {
                indicator: &ind,
                forced: &forced,
                previous: None,
            },
            &bands,
        )
        .unwrap();
        verified(&out.topology, &walls);
        assert!(out.stats.cells_after <= out.stats.budget_cells);
        cap = cap.min(out.stats.forced_level_cap);
        topo = out.topology;
    }
    println!(
        "budget {} (bands {need}): forced level 3 everywhere was cut to level {cap}, {} cells used",
        need + need / 4,
        topo.total_cells()
    );
    assert!(cap < 3, "the forced rule cannot fit and must be cut");
}

#[test]
fn bands_of_different_levels_that_meet_are_an_error() {
    let domain = cube(8, false);
    let a = Sphere {
        c: [1.6, 4.0, 4.0],
        r: 0.9,
    };
    let on_a = |k: PatchKey| a.on_surface(k);
    // Sphere A has level 3. Sphere B of level `lb` is moved away from it step by step.
    // 'C': the bands touch or overlap, 'I': they are apart but the levels between them do not
    // fit, '.': both bands are built.
    println!(" level of B   gap between the surfaces 0.0, 0.1, ... 3.2 (level-0 patches)");
    for lb in [1u8, 2, 3] {
        let mut line = String::new();
        let mut shown = [false; 2];
        for i in 0..=32 {
            let gap = 0.1 * i as f64;
            let b = Sphere {
                c: [a.c[0] + a.r + gap + 0.7, 4.0, 4.0],
                r: 0.7,
            };
            let on_b = |k: PatchKey| b.on_surface(k);
            let walls = [wall(3, 2, &on_a, None), wall(lb, 2, &on_b, None)];
            match Bands::build(domain, &walls) {
                Ok(bands) => {
                    verified(bands.base(), &walls);
                    line.push('.');
                }
                Err(MeshError::BandConflict {
                    level,
                    coords,
                    other_level,
                }) => {
                    // The place lies between the two bodies, on one of the two bands.
                    let h = 1.0 / (1u64 << level) as f64;
                    let x = (coords[0] as f64 + 0.5) * h;
                    assert!(x > a.c[0] - a.r - 1.5 && x < b.c[0] + b.r + 1.5, "x = {x}");
                    assert!(level == 3 || level == lb);
                    let direct = other_level == 3 || other_level == lb;
                    line.push(if direct { 'C' } else { 'I' });
                    if !shown[direct as usize] {
                        shown[direct as usize] = true;
                        println!(
                            "   gap {gap:.1}: {}",
                            MeshError::BandConflict {
                                level,
                                coords,
                                other_level
                            }
                        );
                    }
                }
                Err(e) => panic!("gap {gap}: {e}"),
            }
        }
        println!("{lb:>11}   {line}");
        if lb == 3 {
            // The same level: the bands merge.
            assert!(line.chars().all(|c| c == '.'), "{line}");
        } else {
            assert!(
                line.starts_with('C'),
                "bodies in contact must collide: {line}"
            );
            assert!(line.ends_with('.'), "bodies far apart must fit: {line}");
            // Once the bands are apart they stay apart.
            let first_fit = line.find('.').expect("a fit");
            assert!(!line[first_fit..].contains('C'), "{line}");
        }
    }
}

/// The same body with the band, and with only a forced minimum level on the patches the wall
/// passes through.
#[test]
fn band_cost_against_the_forced_minimum() {
    let domain = cube(8, false);
    let on_sphere = |k: PatchKey| SPHERE.on_surface(k);
    let on_plate = |k: PatchKey| PLATE.touches(k);
    println!(" body    level  rule               real    ghost  covered    cells   wall check");
    for (name, level, touches) in [
        ("sphere", 3u8, &on_sphere as &PatchRule<'_>),
        ("plate", 3, &on_plate),
    ] {
        let row = |what: &str, c: Counts, check: String| {
            println!(
                "{name:<7} {level:>5}  {what:<16} {:>7} {:>7} {:>8} {:>8}   {check}",
                c.real,
                c.ghost,
                c.covered,
                c.cells()
            );
        };
        let need = move |k: PatchKey| -> u8 { if touches(k) { level } else { 0 } };
        let forced: [&ForcedLevel<'_>; 1] = [&need];
        let start = Topology::uniform(domain).unwrap();
        let mut forced_cells = Vec::new();
        for buffer in [0u8, 1] {
            let mut cfg = config(level, 50_000_000, Tuning::performance());
            cfg.tuning.buffer = buffer;
            let minimum = refine_to_rules(&start, &cfg, &forced).unwrap();
            checked(&minimum);
            let verdict = (1..=3u8)
                .rev()
                .find(|&m| check_pinned(&minimum, &[wall(level, m, touches, None)]).is_ok())
                .map_or("fails for margin 1".to_string(), |m| {
                    format!("passes up to margin {m}")
                });
            row(
                &format!("forced, buffer {buffer}"),
                minimum.counts(),
                verdict,
            );
            forced_cells.push(minimum.total_cells());
        }
        let mut cells = Vec::new();
        for margin in [1u8, 2, 3] {
            let walls = [wall(level, margin, touches, None)];
            let bands = Bands::build(domain, &walls).unwrap();
            let rep = verified(bands.base(), &walls);
            row(
                &format!("band, margin {margin}"),
                bands.min_counts(),
                format!(
                    "passes, {} covered patches on the wall",
                    rep.covered_on_wall
                ),
            );
            if margin >= 2 {
                assert_eq!(rep.covered_on_wall, 0);
            }
            cells.push(bands.min_cells());
        }
        assert!(cells[0] >= forced_cells[0]);
        assert!(cells.windows(2).all(|w| w[0] < w[1]));
        let pct = |a: u64, b: u64| 100.0 * (a as f64 / b as f64 - 1.0);
        println!(
            "{name}: against the forced minimum without buffer the band costs {:+.1} % (margin 1), {:+.1} % (margin 2), {:+.1} % (margin 3) cells; against the forced minimum with buffer 1: {:+.1} %, {:+.1} %, {:+.1} %",
            pct(cells[0], forced_cells[0]),
            pct(cells[1], forced_cells[0]),
            pct(cells[2], forced_cells[0]),
            pct(cells[0], forced_cells[1]),
            pct(cells[1], forced_cells[1]),
            pct(cells[2], forced_cells[1]),
        );
    }
}

/// What leaving out the solid interior saves.
#[test]
fn removal_savings() {
    let domain = cube(8, false);
    let thick = Plate {
        lo: [5.6, 2.3, 2.6],
        hi: [6.9, 5.6, 5.2],
    };
    println!(
        " body         touches   removal   real    ghost  covered    cells   absent vol  solid kept"
    );
    let mut table: Vec<(String, u64)> = Vec::new();
    let large = Sphere {
        c: [4.0, 4.0, 4.0],
        r: 2.9,
    };
    let names = ["sphere", "large sphere", "thin plate", "thick plate"];
    for (name, level) in names.map(|n| (n, 3u8)) {
        let surface = |k: PatchKey| match name {
            "sphere" => SPHERE.on_surface(k),
            "large sphere" => large.on_surface(k),
            "thin plate" => PLATE.touches(k) && !PLATE.inside(k),
            _ => thick.touches(k) && !thick.inside(k),
        };
        let volume = |k: PatchKey| match name {
            "sphere" => SPHERE.in_reach(k),
            "large sphere" => large.in_reach(k),
            "thin plate" => PLATE.touches(k),
            _ => thick.touches(k),
        };
        let solid = |k: PatchKey| match name {
            "sphere" => SPHERE.inside(k, 0.0),
            "large sphere" => large.inside(k, 0.0),
            "thin plate" => PLATE.inside(k),
            _ => thick.inside(k),
        };
        for (touches_name, touches) in [
            ("surface", &surface as &PatchRule<'_>),
            ("solid", &volume as &PatchRule<'_>),
        ] {
            for removal in [false, true] {
                let walls = [wall(
                    level,
                    2,
                    touches,
                    if removal { Some(&solid) } else { None },
                )];
                let bands = Bands::build(domain, &walls).unwrap();
                let rep = verified(bands.base(), &walls);
                let c = bands.min_counts();
                println!(
                    "{name:<12} {touches_name:<8} {:<7} {:>7} {:>7} {:>8} {:>8} {:>10.3} {:>10}",
                    if removal { "yes" } else { "no" },
                    c.real,
                    c.ghost,
                    c.covered,
                    c.cells(),
                    rep.absent_volume,
                    rep.solid_kept
                );
                table.push((format!("{name}/{touches_name}/{removal}"), c.cells()));
                if !removal {
                    assert_eq!(rep.holes, 0);
                }
            }
        }
    }
    let cells = |key: &str| table.iter().find(|t| t.0 == key).expect("row").1;
    // With the removal both ways of writing `touches` give the same mesh.
    for name in names {
        assert_eq!(
            cells(&format!("{name}/surface/true")),
            cells(&format!("{name}/solid/true")),
            "{name}"
        );
        let (band, filled, removed) = (
            cells(&format!("{name}/surface/false")),
            cells(&format!("{name}/solid/false")),
            cells(&format!("{name}/surface/true")),
        );
        assert!(removed <= band && band <= filled, "{name}");
        println!(
            "{name}: removal saves {:.1} % of the cells against the band alone and {:.1} % against an interior at the wall level",
            100.0 * (1.0 - removed as f64 / band as f64),
            100.0 * (1.0 - removed as f64 / filled as f64)
        );
    }
    // A plate thinner than a patch has no interior to remove.
    assert_eq!(
        cells("thin plate/surface/true"),
        cells("thin plate/surface/false")
    );
    assert!(cells("sphere/surface/true") < cells("sphere/surface/false"));
}

/// A body whose interior is solved: no `absent` rule. The band lies on both sides of the
/// surface and the levels are free beyond it.
#[test]
fn a_solved_body_keeps_its_interior() {
    let domain = cube(8, false);
    let big = Sphere {
        c: [4.0, 4.0, 4.0],
        r: 2.6,
    };
    let on = |k: PatchKey| big.on_surface(k);
    let walls = [wall(3, 2, &on, None)];
    let bands = Bands::build(domain, &walls).unwrap();
    let base = bands.base();
    let rep = verified(base, &walls);
    assert_eq!(rep.holes, 0);
    assert!(!base.has_holes());
    let centre = level_of_point(base, big.c).expect("the centre holds grid");
    let inner = level_of_point(base, [4.0 + 2.55, 4.0, 4.0]);
    let outer = level_of_point(base, [4.0 + 2.65, 4.0, 4.0]);
    println!(
        "solved sphere: level {centre} at the centre, {inner:?} just inside and {outer:?} just outside the surface, {} band patches",
        rep.band_patches
    );
    assert!(centre < 3, "the interior beyond the band is free");
    assert_eq!((inner, outer), (Some(3), Some(3)));

    // The interior is refined and merged like any other region.
    let cfg = config(4, 40_000_000, Tuning::balanced());
    let mut topo = base.clone();
    let mut deepest_centre = centre;
    for step in 0..3 {
        let mut ind = vec![0.0f64; topo.num_patches()];
        for l in 0..topo.num_levels() {
            for p in topo.real_range(l) {
                let d = big.range(topo.key(p)).0;
                ind[p as usize] = if step < 2 && d < 0.8 { 1.0 } else { 0.0 };
            }
        }
        let out = regrid_pinned(
            &topo,
            &cfg,
            &RegridInput {
                indicator: &ind,
                forced: &[],
                previous: None,
            },
            &bands,
        )
        .unwrap();
        verified(&out.topology, &walls);
        check_transfer(&topo, &out.topology, &out.transfer).unwrap();
        topo = out.topology;
        let now = level_of_point(&topo, big.c).unwrap();
        deepest_centre = deepest_centre.max(now);
        println!(
            "  step {step}: level {now} at the centre, {} cells",
            topo.total_cells()
        );
    }
    assert!(
        deepest_centre > centre,
        "the interior must have been refined"
    );
    let last = level_of_point(&topo, big.c).unwrap();
    assert!(
        last < deepest_centre,
        "the interior must have been merged again"
    );
}

/// A wall on a face of the box follows the same rule: the caller's function is true for the
/// patches that reach the face.
#[test]
fn walls_on_box_faces() {
    let domain = Domain::new([6, 4, 4], [true, false, false]).unwrap();
    let level = 2u8;
    // Floor z = 0 and ceiling z = 4 (level-0 patch edge lengths); x is periodic.
    let floor = |k: PatchKey| k.unit_box().0[2] <= 0.0;
    let ceiling = |k: PatchKey| k.unit_box().1[2] >= 4.0;
    for margin in [1u8, 2] {
        let walls = [
            wall(level, margin, &floor, None),
            wall(level, margin, &ceiling, None),
        ];
        let bands = Bands::build(domain, &walls).unwrap();
        let base = bands.base();
        let rep = verified(base, &walls);
        let layer = (6 * 4) << (2 * level);
        assert_eq!(rep.wall_patches, 2 * layer);
        assert_eq!(rep.band_patches, 2 * layer * (1 + margin as usize));
        assert_eq!(level_of_point(base, [0.1, 0.1, 0.01]), Some(2));
        assert_eq!(level_of_point(base, [5.9, 3.9, 3.99]), Some(2));
        assert!(level_of_point(base, [3.0, 2.0, 2.0]).unwrap() < 2);
        println!(
            "walls on the z faces, margin {margin}: {} wall patches, {} band patches, {} covered patches on the wall, {} cells",
            rep.wall_patches,
            rep.band_patches,
            rep.covered_on_wall,
            base.total_cells()
        );
        if margin >= 2 {
            assert_eq!(rep.covered_on_wall, 0);
        }

        // Regrids that try to merge the floor band and refine the middle.
        let cfg = config(3, 3_000_000, Tuning::balanced());
        let mut topo = base.clone();
        for step in 0..3 {
            let mut ind = vec![0.0f64; topo.num_patches()];
            for l in 0..topo.num_levels() {
                for p in topo.real_range(l) {
                    let z = topo.key(p).unit_centre()[2];
                    ind[p as usize] = if step != 1 && (z - 2.0).abs() < 0.8 {
                        1.0
                    } else {
                        0.0
                    };
                }
            }
            let out = regrid_pinned(
                &topo,
                &cfg,
                &RegridInput {
                    indicator: &ind,
                    forced: &[],
                    previous: None,
                },
                &bands,
            )
            .unwrap();
            let r = verified(&out.topology, &walls);
            check_transfer(&topo, &out.topology, &out.transfer).unwrap();
            assert_eq!(r.band_patches, rep.band_patches);
            topo = out.topology;
        }
    }

    // A wall face next to a body of another level: the bands meet, which is refused.
    let on = |k: PatchKey| {
        Sphere {
            c: [3.0, 2.0, 0.9],
            r: 0.6,
        }
        .on_surface(k)
    };
    let walls = [wall(level, 2, &floor, None), wall(3, 2, &on, None)];
    let e = Bands::build(domain, &walls).expect_err("the bands meet");
    println!("a level-3 body close to the level-2 floor: {e}");
    assert!(matches!(e, MeshError::BandConflict { .. }));
}

#[test]
fn rules_that_break_the_contract_are_refused() {
    let domain = cube(8, false);
    let on_sphere = |k: PatchKey| SPHERE.on_surface(k);
    let in_sphere = |k: PatchKey| SPHERE.inside(k, 0.0);

    let e = Bands::build(domain, &[wall(3, 0, &on_sphere, None)]).expect_err("margin 0");
    println!("margin 0: {e}");
    assert!(matches!(e, MeshError::InvalidInput(_)));
    let e = Bands::build(domain, &[wall(40, 1, &on_sphere, None)]).expect_err("level 40");
    assert!(matches!(e, MeshError::InvalidInput(_)));

    // `touches` that is not inherited upwards: on the wall level it also says yes for a
    // strip next to the sphere whose parents say no.
    let ragged = |k: PatchKey| {
        SPHERE.on_surface(k)
            || (k.level == 3 && {
                let d = SPHERE.range(k).0 - SPHERE.r;
                d > 0.0 && d < 0.2
            })
    };
    let e = Bands::build(domain, &[wall(3, 1, &ragged, None)]).expect_err("ragged touches");
    println!("touches not inherited: {e}");
    assert!(matches!(e, MeshError::BandRule(_)));

    // `absent` that is not inherited downwards: true only down to level 2.
    let shallow = |k: PatchKey| k.level <= 2 && SPHERE.inside(k, 0.0);
    let e = Bands::build(domain, &[wall(3, 1, &on_sphere, Some(&shallow))])
        .expect_err("shallow absent");
    println!("absent not inherited: {e}");
    assert!(matches!(e, MeshError::BandRule(_)));

    // `absent` everywhere: no leaf is left.
    let all = |_: PatchKey| true;
    let never = |_: PatchKey| false;
    let e = Bands::build(domain, &[wall(1, 1, &never, Some(&all))]).expect_err("all absent");
    println!("absent everywhere: {e}");
    assert!(matches!(e, MeshError::BandRule(_)));

    // A mesh is tied to the bands it was started from: other rules are refused.
    let walls = [wall(3, 2, &on_sphere, Some(&in_sphere))];
    let bands = Bands::build(domain, &walls).unwrap();
    let moved = Sphere {
        c: [3.8, 4.1, 3.9],
        r: 1.45,
    };
    let on_moved = |k: PatchKey| moved.on_surface(k);
    let in_moved = |k: PatchKey| moved.inside(k, 0.0);
    let other = Bands::build(domain, &[wall(3, 2, &on_moved, Some(&in_moved))]).unwrap();
    let no_removal = Bands::build(domain, &[wall(3, 2, &on_sphere, None)]).unwrap();
    let cfg = config(4, 4_000_000, Tuning::balanced());
    let topo = bands.base().clone();
    let ind = vec![0.0f64; topo.num_patches()];
    let input = RegridInput {
        indicator: &ind,
        forced: &[],
        previous: None,
    };
    for (what, b) in [("a moved body", &other), ("no removal", &no_removal)] {
        let e = regrid_pinned(&topo, &cfg, &input, b).expect_err(what);
        println!("regrid with bands of {what}: {e}");
        assert!(matches!(e, MeshError::BandMismatch(_)));
        assert!(b.matches(&topo).is_err());
        let marks = vec![false; topo.num_patches()];
        let e = adapt_pinned(&topo, &options(4, 1), &marks, &marks, b).expect_err(what);
        assert!(matches!(e, MeshError::BandMismatch(_)));
    }
    let uniform = Topology::uniform(domain).unwrap();
    let ind0 = vec![0.0f64; uniform.num_patches()];
    let e = regrid_pinned(
        &uniform,
        &cfg,
        &RegridInput {
            indicator: &ind0,
            forced: &[],
            previous: None,
        },
        &bands,
    )
    .expect_err("a mesh without the bands");
    assert!(matches!(e, MeshError::BandMismatch(_)));
    bands.matches(&topo).expect("the base matches its bands");
}

/// A rule with a depth of its own leaves a gap between the band and the removed region. The
/// gap is kept as ordinary grid.
#[test]
fn an_absent_rule_with_depth_leaves_solid_behind_the_band() {
    let domain = cube(8, false);
    let big = Sphere {
        c: [4.0, 4.0, 4.0],
        r: 2.9,
    };
    let on = |k: PatchKey| big.on_surface(k);
    println!(
        " depth of the rule   real    cells   absent volume   solid kept (rule true)   patches between band and hole"
    );
    let mut last = None;
    for depth in [0.0, 0.2, 0.5, 1.0] {
        let deep = |k: PatchKey| big.inside(k, depth);
        let walls = [wall(3, 2, &on, Some(&deep))];
        let bands = Bands::build(domain, &walls).unwrap();
        let rep = verified(bands.base(), &walls);
        let c = bands.min_counts();
        println!(
            "{depth:>18.1} {:>7} {:>8} {:>14.3} {:>12} {:>24}",
            c.real,
            c.cells(),
            rep.absent_volume,
            rep.solid_kept,
            rep.free_at_absent
        );
        if depth == 0.0 {
            assert_eq!((rep.solid_kept, rep.free_at_absent), (0, 0));
        }
        if let Some((cells, volume)) = last {
            assert!(c.cells() >= cells && rep.absent_volume <= volume);
        }
        last = Some((c.cells(), rep.absent_volume));

        // The gap is refined and merged like any other region next to holes.
        let cfg = config(4, 8_000_000, Tuning::balanced());
        let mut topo = bands.base().clone();
        let mut rng = Rng(5 + (depth * 10.0) as u64);
        for _ in 0..3 {
            let ind: Vec<f64> = (0..topo.num_patches()).map(|_| rng.unit()).collect();
            let out = regrid_pinned(
                &topo,
                &cfg,
                &RegridInput {
                    indicator: &ind,
                    forced: &[],
                    previous: None,
                },
                &bands,
            )
            .unwrap();
            verified(&out.topology, &walls);
            check_transfer(&topo, &out.topology, &out.transfer).unwrap();
            topo = out.topology;
        }
    }
}

#[test]
fn the_wall_checker_catches_damage() {
    let domain = cube(8, false);
    let on_sphere = |k: PatchKey| SPHERE.on_surface(k);
    let in_sphere = |k: PatchKey| SPHERE.inside(k, 0.0);
    let walls = [wall(3, 2, &on_sphere, Some(&in_sphere))];
    let bands = Bands::build(domain, &walls).unwrap();
    let base = bands.base().clone();
    verified(&base, &walls);
    let caught = |t: &Topology, w: &[Pinned<'_>], needle: &str| {
        let e = check_pinned(t, w).expect_err(needle);
        let text = e.to_string();
        println!("caught: {text}");
        assert!(text.contains(needle), "expected `{needle}` in `{text}`");
    };
    let mark = |t: &Topology, pick: &dyn Fn(PatchKey) -> bool| -> Vec<bool> {
        (0..t.num_patches() as u32)
            .map(|p| t.role_of(p) == Role::Real && pick(t.key(p)))
            .collect()
    };
    let none = vec![false; base.num_patches()];

    // One wall patch refined: its neighbours on the wall miss a real neighbour.
    let first_wall = PatchKey::from_morton(3, bands.wall(3)[0]);
    let refine = mark(&base, &|k| k == first_wall);
    let t = adapt(&base, &options(4, 0), &refine, &none)
        .unwrap()
        .topology;
    checked(&t);
    caught(&t, &walls, "holds a Covered patch");

    // A wall that passes through a single patch, which is refined.
    let speck = Sphere {
        c: [4.06, 4.06, 4.06],
        r: 0.02,
    };
    let on_speck = |k: PatchKey| speck.on_surface(k);
    let speck_walls = [wall(3, 2, &on_speck, None)];
    let speck_bands = Bands::build(domain, &speck_walls).unwrap();
    let sb = speck_bands.base();
    assert_eq!(verified(sb, &speck_walls).wall_patches, 1);
    let only = PatchKey::from_morton(3, speck_bands.wall(3)[0]);
    let refine = mark(sb, &|k| k == only);
    let t = adapt(sb, &options(4, 0), &refine, &vec![false; sb.num_patches()])
        .unwrap()
        .topology;
    checked(&t);
    caught(&t, &speck_walls, "lies in a wall patch");

    // A band patch that is not a wall patch refined: a ghost layer inside the margin.
    let edge = bands
        .band(3)
        .iter()
        .map(|&m| PatchKey::from_morton(3, m))
        .find(|k| !on_sphere(*k) && SPHERE.range(*k).0 > SPHERE.r)
        .expect("a band patch outside the sphere");
    let refine = mark(&base, &|k| k == edge);
    let t = adapt(&base, &options(4, 0), &refine, &none)
        .unwrap()
        .topology;
    checked(&t);
    caught(&t, &walls, "within 2 patches of the wall patch");

    // The same mesh checked for a wider margin than it was built with.
    caught(
        &base,
        &[wall(3, 4, &on_sphere, Some(&in_sphere))],
        "within 4 patches of the wall patch",
    );
    // ... and for another level.
    caught(
        &base,
        &[wall(2, 1, &on_sphere, Some(&in_sphere))],
        "lies in a wall patch of level 2",
    );
    let full = Bands::build(domain, &[wall(2, 2, &on_sphere, None)]).unwrap();
    caught(
        full.base(),
        &[wall(3, 1, &on_sphere, None)],
        "contains the wall patch",
    );

    // Absent positions where no rule allows them.
    let never = |_: PatchKey| false;
    caught(
        &base,
        &[wall(3, 2, &on_sphere, Some(&never))],
        "nor its children say it is solid",
    );

    // A hole cut into the band by hand: the wall patch next to it misses a neighbour.
    let mut leaves = base.leaves();
    let mut holes = base.holes();
    let victim = bands
        .band(3)
        .iter()
        .map(|&m| PatchKey::from_morton(3, m))
        .find(|k| !on_sphere(*k) && in_sphere(*k))
        .expect("a band patch inside the sphere");
    leaves.retain(|k| *k != victim);
    holes.push(victim);
    let t = Topology::from_leaves_with_holes(domain, &leaves, &holes).unwrap();
    checked(&t);
    caught(&t, &walls, "is absent");

    // A mesh with only the forced minimum has level interfaces at the wall.
    let need = |k: PatchKey| -> u8 { if on_sphere(k) { 3 } else { 0 } };
    let forced: [&ForcedLevel<'_>; 1] = [&need];
    let mut cfg = config(3, 50_000_000, Tuning::performance());
    cfg.tuning.buffer = 0;
    let minimum = refine_to_rules(&Topology::uniform(domain).unwrap(), &cfg, &forced).unwrap();
    caught(
        &minimum,
        &[wall(3, 1, &on_sphere, None)],
        "within 1 patches of the wall patch",
    );
}

/// Without walls the pinned functions are the plain ones.
#[test]
fn no_walls_means_no_change() {
    let domain = cube(4, true);
    let bands = Bands::build(domain, &[]).unwrap();
    assert!(bands.is_empty());
    assert_eq!(bands.base(), &Topology::uniform(domain).unwrap());
    let mut rng = Rng(77);
    let mut topo = bands.base().clone();
    let cfg = config(3, 400_000, Tuning::balanced());
    for _ in 0..4 {
        let np = topo.num_patches();
        let ind: Vec<f64> = (0..np).map(|_| rng.unit()).collect();
        let input = RegridInput {
            indicator: &ind,
            forced: &[],
            previous: None,
        };
        let a = regrid(&topo, &cfg, &input).unwrap();
        let b = regrid_pinned(&topo, &cfg, &input, &bands).unwrap();
        assert_eq!(a.topology, b.topology);
        assert_eq!(a.transfer, b.transfer);
        assert_eq!(a.thresholds, b.thresholds);
        let refine: Vec<bool> = (0..np as u32)
            .map(|p| topo.role_of(p) == Role::Real && rng.chance(0.1))
            .collect();
        let coarsen: Vec<bool> = refine.iter().map(|r| !r).collect();
        let c = adapt(&topo, &options(3, 1), &refine, &coarsen).unwrap();
        let d = adapt_pinned(&topo, &options(3, 1), &refine, &coarsen, &bands).unwrap();
        assert_eq!(c.topology, d.topology);
        assert_eq!(c.transfer, d.transfer);
        topo = a.topology;
    }
    println!(
        "4 regrids and 4 adapts without walls: identical results, {} patches at the end",
        topo.num_patches()
    );
}
