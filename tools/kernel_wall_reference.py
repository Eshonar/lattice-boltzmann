"""Reference profiles for the wall tests of lbm-kernels.

A channel between two solid cell layers, uniform along x and z, stepped with `collide` of
tools/check_collision_spec.py and with the rules of the specifications written out here
independently of the kernels:

  - macro pass and the two-phase step of docs/spec/layout.md section 6 (push, half-way
    bounce-back with the moving-wall term -6 w_q rho (c_q . u_w)),
  - velocity and density gradients next to walls, docs/spec/collision.md section 7,
  - WALE viscosity, section 8, and the r_zeta rule, section 4.2.

Because nothing varies along x and z, a column of cells along y is the whole problem: a
population moving sideways lands in the same column. Writes
crates/lbm-kernels/tests/data/wall_reference.txt, which tests/walls.rs compares with the
kernels on a 4 x (H + 2) x 4 box.

Run:  python tools/kernel_wall_reference.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from check_collision_spec import C, LINES_FL, W, collide, equilibrium  # noqa: E402
from kernel_golden import bits, wale  # noqa: E402

OUT = os.path.join(HERE, "..", "crates", "lbm-kernels", "tests", "data", "wall_reference.txt")
WF = [float(w) for w in W]


def initial_state(j, h, at_rest):
    """Density and velocity of fluid cell j = 1..h. tests/walls.rs repeats these formulas."""
    if at_rest:
        return 1.0, [0.0, 0.0, 0.0]
    s = (j - 0.5) / h
    return 1.0 + 0.01 * (s - 0.5), [0.03 * s * (1.0 - s), 0.004 * (s - 0.5), -0.02 * s]


def run(h, steps, nu, r_zeta, omega2_direct, sigma, cw, acc, u_lo, u_hi, at_rest):
    """Returns [drho, ux, uy, uz] of the fluid cells after `steps` steps."""
    has_grad = sigma < 1.0 or cw > 0.0
    solid = [j == 0 or j == h + 1 for j in range(h + 2)]
    wall = [u_lo if j == 0 else u_hi for j in range(h + 2)]
    f = [None] * (h + 2)
    for j in range(1, h + 1):
        rho, u = initial_state(j, h, at_rest)
        f[j] = equilibrium(rho, u, float)

    def macros():
        m = []
        for j in range(h + 2):
            if solid[j]:
                m.append([0.0] + list(wall[j]))
                continue
            drho = sum(f[j])
            rho = 1.0 + drho
            mom = [sum(C[q][a] * f[j][q] for q in range(27)) for a in range(3)]
            # u = w + k with the kick k = acc (the force of the step and the step before)
            m.append([drho] + [mom[a] / rho + acc[a] for a in range(3)])
        return m

    for _ in range(steps):
        m = macros()
        new = [None if solid[j] else [0.0] * 27 for j in range(h + 2)]
        for j in range(1, h + 1):
            G = [[0.0] * 3 for _ in range(3)]
            Grho = [0.0] * 3
            if has_grad:
                lo, own, hi = m[j - 1], m[j], m[j + 1]
                for b in range(3):
                    um, uc, up = lo[1 + b], own[1 + b], hi[1 + b]
                    if not solid[j - 1] and not solid[j + 1]:
                        G[1][b] = (up - um) / 2
                    elif solid[j - 1] and not solid[j + 1]:
                        G[1][b] = -(4.0 / 3.0) * um + uc + (1.0 / 3.0) * up
                    elif solid[j + 1] and not solid[j - 1]:
                        G[1][b] = (4.0 / 3.0) * up - uc - (1.0 / 3.0) * um
                    else:
                        G[1][b] = up - um
                rm = own[0] if solid[j - 1] else lo[0]
                rp = own[0] if solid[j + 1] else hi[0]
                Grho[1] = (rp - rm) / 2
            nu_t = wale(G, cw) if (has_grad and cw > 0.0) else 0.0
            nu_eff = nu + nu_t
            if omega2_direct > 0.0:
                omega2 = omega2_direct
            else:
                omega2 = 1.0 / (9.0 * (r_zeta * nu_eff) / 2.0 + 0.5)
            out, drho, _, _ = collide(f[j], G if has_grad else None, has_grad, acc, nu_eff,
                                      omega2, sigma, float, LINES_FL,
                                      Grho=Grho if has_grad else None)
            rho = 1.0 + drho
            for q in range(27):
                t = j + C[q][1]
                if solid[t]:
                    cu = sum(C[q][a] * wall[t][a] for a in range(3))
                    new[j][26 - q] = out[q] - 6.0 * WF[q] * rho * cu
                else:
                    new[t][q] = out[q]
        f = new
    return macros()[1:h + 1]


CASES = [
    # name, H, steps, nu, r_zeta, omega2, sigma, c_wale, acc, u_lo, u_hi, at_rest
    ("cumulant only, transient", 6, 200, 0.1, 0.6, 1.0, 1.0, 0.0,
     [2e-5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, -0.04], False),
    ("defaults (sigma 0.98, WALE), transient", 6, 200, 0.02, 0.6, 0.0, 0.98, 0.325,
     [2e-5, 0.0, 1e-5], [-0.03, 0.0, 0.02], [0.1, 0.0, -0.04], False),
    ("strong blend sigma 0.5 with WALE, low viscosity", 6, 200, 0.005, 0.6, 0.0, 0.5, 0.325,
     [2e-5, 0.0, 1e-5], [-0.03, 0.0, 0.02], [0.1, 0.0, -0.04], False),
    ("blend without WALE, two fluid cells", 2, 100, 0.05, 2.0, 0.0, 0.7, 0.0,
     [0.0, 0.0, 0.0], [0.0, 0.0, 0.03], [0.05, 0.0, 0.0], False),
    ("Couette from rest to the steady state", 6, 3000, 0.1, 0.6, 1.0, 1.0, 0.0,
     [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], True),
]


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="\n") as fh:
        fh.write("# Wall reference profiles. Generated by tools/kernel_wall_reference.py from\n")
        fh.write("# tools/check_collision_spec.py; do not edit. One case per line, every number\n")
        fh.write("# is the bit pattern of an fp64 in hex:\n")
        fh.write("#   H steps nu r_zeta omega2 sigma c_wale acc[3] u_lo[3] u_hi[3] at_rest |\n")
        fh.write("#   drho ux uy uz of the fluid cells j = 1..H\n")
        fh.write("# omega2 = 0 means it follows from r_zeta. acc is the uniform force of every step\n")
        fh.write("# and of the step before it, so the kick is k = acc (docs/spec/force.md 2.1).\n")
        for name, h, steps, nu, r_zeta, omega2, sigma, cw, acc, u_lo, u_hi, at_rest in CASES:
            prof = run(h, steps, nu, r_zeta, omega2, sigma, cw, acc, u_lo, u_hi, at_rest)
            fields = [float(h), float(steps), nu, r_zeta, omega2, sigma, cw]
            fields += acc + u_lo + u_hi + [1.0 if at_rest else 0.0]
            for m in prof:
                fields += m
            fh.write(" ".join(bits(v) for v in fields) + "\n")
            line = "%-48s H=%d steps=%d" % (name, h, steps)
            if at_rest:
                err = max(abs(prof[i][1] - u_hi[0] * (i + 0.5) / h) for i in range(h))
                line += "  max |u_x - linear| / u_wall = %.4e" % (err / u_hi[0])
            print(line)
    print("wrote %d cases to %s" % (len(CASES), os.path.normpath(OUT)))


if __name__ == "__main__":
    main()
