"""Order-of-magnitude grid and run-time estimate for a straight-wing (quasi-2D) LES of an
airfoil on the block-structured AMR grid of docs/DESIGN.md (cubic cells, levels by factors of
two, 4x4x4 patches, one wall level per body, wall band of two patches).

Arithmetic only, standard library only. Prints the tables used in
docs/reports/airfoil_estimate.md.

Model
- Turbulent boundary layer from the trip on (flat-plate correlations, zero pressure
  gradient, so thinner than on the real airfoil and the estimate errs on the side of more
  cells): delta = 0.37 x' Re_x'^-0.2, with a virtual origin that matches the laminar momentum
  thickness at the trip.
- The wall level is uniform over the body (DESIGN 6), so its cell size is set by the thinnest
  boundary layer that must be resolved, at x = x_res.
- Around the body each level occupies a band `band` cells of its own size thick (the wall
  level: max(band, 12) cells, wall patch plus two patches); the band area at distance d from
  the surface is P d + pi d^2. The coarsest level fills the rest of a disc of radius R.
- A periodic span L_z must hold one patch (4 cells) of the coarsest level, so the coarsest
  cell is at most L_z / 4: with a narrow span the far field cannot coarsen further.
- Time: acoustic scaling on the finest level, lattice velocity u = Ma c_s (c_s = 1/sqrt 3);
  each coarser level takes half as many steps.
"""

import math

PERIMETER = 2.03  # RAE 2822 surface length per side pair, in chords
C_S = 1.0 / math.sqrt(3.0)


def delta(x, re, x_trip):
    """Turbulent boundary-layer thickness (chords) at station x, tripped at x_trip."""
    theta_lam = 0.664 * x_trip / math.sqrt(re * x_trip)
    # 0.036 x0 (re x0)^-0.2 = theta_lam  ->  x0^0.8 = theta_lam re^0.2 / 0.036
    x0 = (theta_lam * re**0.2 / 0.036) ** 1.25
    xe = x - x_trip + x0
    return 0.37 * xe * (re * xe) ** -0.2


def u_tau_ratio(re_x):
    cf = 0.0576 * re_x**-0.2
    return math.sqrt(cf / 2.0)


def levels(d_wall, span, radius, band, far_2d=False, fold=0.0):
    """Cells per level, finest first: list of (dx, cells). With `far_2d`, levels coarser than
    a quarter of the span are counted as a single layer of cells (a spanwise-folded far
    field, which the design does not have yet). `fold` is the distance from the surface (in
    chords) where folding may start: inside it the coarsest three-dimensional level (cell at
    most span / 4) fills the space out to `fold`."""
    d_max = span / 4.0
    out = []
    dx, reach = d_wall, 0.0

    def inside(r):
        # area within distance r of the section; the outer boundary is a disc of radius R
        return math.pi * r**2 if r >= radius else PERIMETER * r + math.pi * r**2

    def ring(r0, r1):
        return inside(r1) - inside(r0)

    while True:
        folded = far_2d and dx > d_max
        width = (max(band, 12) if not out else band) * dx
        if not folded and 2.0 * dx > d_max:
            # coarsest three-dimensional level: fills the disc, or out to the fold distance
            outer = radius if not far_2d else min(max(reach + width, fold), radius)
        elif folded and dx >= radius / 8.0:
            outer = radius
        else:
            outer = min(reach + width, radius)
        area = ring(reach, outer)
        reach = outer
        depth = 1.0 if folded else span / dx
        out.append((dx, area / dx**2 * depth))
        if reach >= radius:
            return out
        dx *= 2.0


def extra_regions(span, dx_wake, dx_shock):
    """Wake (1 chord long, 0.06 chord high) and shock (0.1 x 0.5 chord) refinement."""
    wake = 1.0 * 0.06 / dx_wake**2 * span / dx_wake
    shock = 0.1 * 0.5 / dx_shock**2 * span / dx_shock
    return wake + shock


def run(name, re, mach, d_wall, span, radius, band, far_2d=False, fold=0.0):
    lv = levels(d_wall, span, radius, band, far_2d, fold)
    u_lat = mach * C_S
    steps_finest = 1.0 / (u_lat * d_wall)  # finest steps per convective time c/U
    k_extra = max(0, round(math.log2(0.002 / d_wall)))
    extra = extra_regions(span, d_wall * 2**k_extra, d_wall * 2**k_extra)
    cells = sum(c for _, c in lv) + extra
    updates = sum(c * steps_finest / 2**k for k, (_, c) in enumerate(lv))
    updates += extra * steps_finest / 2**k_extra
    wall_updates = lv[0][1] * steps_finest
    return {
        "name": name,
        "d_wall": d_wall,
        "levels": len(lv),
        "cells": cells,
        "wall": lv[0][1],
        "far": lv[-1][1],
        "steps": steps_finest,
        "updates": updates,
        "wall_upd": wall_updates / updates,
    }


def wall_dx(target):
    """Nearest power-of-two fraction of the chord to `target`."""
    return 2.0 ** -round(math.log2(1.0 / target))


def fmt(r, rates, tc=30):
    hours = "  ".join(f"{r['updates'] / (m * 1e6) / 3600:7.2f}" for m in rates)
    days = r["updates"] * tc / (rates[1] * 1e6) / 86400
    return (
        f"{r['name']:<30} {1 / r['d_wall']:>6.0f} {r['levels']:>3} {r['cells']:>9.3g} "
        f"{r['wall'] / r['cells']:>5.2f} {r['far'] / r['cells']:>5.2f} "
        f"{r['cells'] * 470e-9:>7.0f} {r['cells'] * 260e-9:>7.0f} "
        f"{r['steps']:>8.3g} {r['updates']:>9.3g} {r['wall_upd']:>5.2f}  {hours}  {days:6.1f}"
    )


HEAD = (
    f"{'configuration':<30} {'c/dx':>6} {'lv':>3} {'cells':>9} {'wall':>5} {'far':>5} "
    f"{'GB 470':>7} {'GB 260':>7} {'steps/Tc':>8} {'upd/Tc':>9} {'wallU':>5}  "
    f"h/Tc at 150, 300, 600 MLUPS   days for 30 Tc at 300"
)


def main():
    re, mach, x_trip = 6.2e6, 0.75, 0.03
    print("Case 10 conditions: Re_c = 6.2e6, M = 0.75, trip at 3 % chord")
    print("boundary-layer thickness (flat plate from the trip, chords):")
    for x in (0.03, 0.05, 0.1, 0.2, 0.5, 1.0):
        print(f"  x = {x:4.2f}: delta = {delta(x, re, x_trip):.2e}")
    ut = u_tau_ratio(re * 0.5)
    print(f"u_tau/U at x = 0.5: {ut:.4f}; viscous length nu/u_tau = {1 / (re * ut):.2e} chord")
    rates = (150, 300, 600)

    print()
    print(HEAD)
    for x_res, n_delta in ((0.2, 10), (0.1, 10), (0.1, 20), (0.03, 10)):
        d = wall_dx(delta(x_res, re, x_trip) / n_delta)
        for span, radius in ((0.05, 20.0), (0.05, 50.0), (0.1, 50.0)):
            for far_2d in (False, True):
                tag = " 2Dfar" if far_2d else ""
                name = f"WM x{x_res:g} d/{n_delta} Lz{span:g} R{radius:g}{tag}"
                print(fmt(run(name, re, mach, d, span, radius, 16, far_2d), rates))
        print()

    print("wall-resolved, isotropic cells (dx+ at x = 0.5), Lz 0.05, R 50:")
    for dplus in (1.0, 2.0, 4.0):
        d = wall_dx(dplus / (re * ut))
        print(fmt(run(f"WR dx+={dplus:g}", re, mach, d, 0.05, 50.0, 16), rates))

    print()
    print("low-speed cases (isothermal model, real Mach 0.15), Lz 0.1, R 50:")
    for name, re2, xt in (("NACA 0012 Re 6e6", 6e6, 0.03), ("NACA 4412 Re 1.52e6", 1.52e6, 0.025)):
        d = wall_dx(delta(0.1, re2, xt) / 10)
        for far_2d in (False, True):
            tag = " 2Dfar" if far_2d else ""
            print(fmt(run(f"{name} d/10{tag}", re2, 0.15, d, 0.1, 50.0, 16, far_2d), rates))


if __name__ == "__main__":
    main()
