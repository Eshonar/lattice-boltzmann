"""Golden vectors for the collision unit test of lbm-kernels.

Evaluates `collide` of tools/check_collision_spec.py (the checked executable copy of
docs/spec/collision.md) in fp64 on random inputs and writes inputs and outputs to
crates/lbm-kernels/tests/data/collision_golden.txt, which tests/collision.rs reads.

The reference `collide` takes the effective viscosity and omega2 directly, so the WALE
viscosity (spec section 8) and the r_zeta rule (section 4.2) are evaluated here, WALE with
pow() as an independent check of the sqrt form used by the kernel. The velocity gradient G
and the density gradient Grho are random inputs.

Run:  python tools/kernel_golden.py
"""

import os
import random
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from check_collision_spec import LINES_FL, W, collide, equilibrium  # noqa: E402

OUT = os.path.join(HERE, "..", "crates", "lbm-kernels", "tests", "data", "collision_golden.txt")


def bits(v):
    return "%016x" % struct.unpack("<Q", struct.pack("<d", float(v)))[0]


def wale(G, cw):
    """Spec section 8. G[a][b] = d u_b / d x_a, g_ij = d u_i / d x_j = G[j][i]."""
    g = [[G[j][i] for j in range(3)] for i in range(3)]
    S = [[(g[i][j] + g[j][i]) / 2 for j in range(3)] for i in range(3)]
    g2 = [[sum(g[i][k] * g[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    tr = g2[0][0] + g2[1][1] + g2[2][2]
    Sd = [[(g2[i][j] + g2[j][i]) / 2 - (tr / 3 if i == j else 0.0) for j in range(3)]
          for i in range(3)]
    sdsd = sum(Sd[i][j] * Sd[i][j] for i in range(3) for j in range(3))
    ss = sum(S[i][j] * S[i][j] for i in range(3) for j in range(3))
    op1 = sdsd ** 1.5
    op2 = ss ** 2.5 + sdsd ** 1.25
    return cw * cw * op1 / (op2 + 1e-30)


def reference(df, G, Grho, has_grad, acc, nu, r_zeta, omega2_direct, sigma, cw):
    nu_t = wale(G, cw) if (has_grad and cw > 0.0) else 0.0
    nu_eff = nu + nu_t
    if omega2_direct > 0.0:
        omega2 = omega2_direct
    else:
        zeta = r_zeta * nu_eff
        omega2 = 1.0 / (9.0 * zeta / 2.0 + 0.5)
    out, drho, u, _ = collide(df, G if has_grad else None, has_grad, acc, nu_eff, omega2, sigma,
                              float, LINES_FL, Grho=Grho if has_grad else None)
    return nu_t, out, drho, u


def make_cases():
    rng = random.Random(20261205)
    uni = rng.uniform
    cases = []

    def noise(scale):
        return [uni(-1.0, 1.0) * scale * float(W[q]) * 27.0 for q in range(27)]

    def near_equilibrium(rho_amp, u_amp, noise_amp):
        rho = 1.0 + uni(-rho_amp, rho_amp)
        u = [uni(-u_amp, u_amp) for _ in range(3)]
        feq = equilibrium(rho, u, float)
        n = noise(noise_amp)
        return [feq[q] + n[q] for q in range(27)]

    def grad(scale):
        return [[uni(-scale, scale) for _ in range(3)] for _ in range(3)]

    def grad_rho(scale):
        return [uni(-scale, scale) for _ in range(3)]

    zero_g = [[0.0] * 3 for _ in range(3)]
    zero_a = [0.0] * 3

    for i in range(64):
        kind = i % 8
        nu = 10.0 ** uni(-4.0, -0.7)
        r_zeta = 0.6
        omega2 = 0.0
        sigma = 1.0
        cw = 0.0
        acc = zero_a
        G = zero_g
        Grho = zero_a
        has_grad = False
        if kind == 0:  # far from equilibrium, cumulant only, omega2 given
            df = noise(0.02)
            omega2 = uni(0.6, 1.9)
        elif kind == 1:  # near equilibrium, cumulant only, bulk viscosity from r_zeta
            df = near_equilibrium(0.05, 0.2, 0.002)
        elif kind == 2:  # gradient blend, no subgrid model
            df = near_equilibrium(0.05, 0.2, 0.002)
            G = grad(0.01)
            Grho = grad_rho(0.01)
            has_grad = True
            sigma = uni(0.0, 1.0)
            r_zeta = uni(0.3, 4.0)
        elif kind == 3:  # gradient blend and WALE
            df = near_equilibrium(0.05, 0.2, 0.002)
            G = grad(0.02)
            Grho = grad_rho(0.01)
            has_grad = True
            sigma = 0.98
            cw = 0.325
        elif kind == 4:  # body force, cumulant only
            df = near_equilibrium(0.05, 0.2, 0.002)
            acc = [uni(-1e-3, 1e-3) for _ in range(3)]
            omega2 = 1.0
        elif kind == 5:  # everything on
            df = near_equilibrium(0.1, 0.3, 0.005)
            G = grad(0.05)
            Grho = grad_rho(0.05)
            has_grad = True
            sigma = uni(0.5, 1.0)
            cw = uni(0.1, 0.6)
            acc = [uni(-1e-3, 1e-3) for _ in range(3)]
            r_zeta = uni(0.3, 4.0)
        elif kind == 6:  # exact equilibrium with zero gradients: output equals input
            rho = 1.0 + uni(-0.05, 0.05)
            u = [uni(-0.2, 0.2) for _ in range(3)]
            df = equilibrium(rho, u, float)
            has_grad = True
            sigma = 0.9
            cw = 0.325
        else:  # far from equilibrium with gradients, WALE and a given omega2
            df = noise(0.02)
            G = grad(0.03)
            Grho = grad_rho(0.03)
            has_grad = True
            sigma = uni(0.0, 1.0)
            cw = 0.325
            omega2 = uni(0.6, 1.9)
        cases.append((df, G, Grho, has_grad, acc, nu, r_zeta, omega2, sigma, cw))
    return cases


def main():
    cases = make_cases()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="\n") as fh:
        fh.write("# Collision golden vectors. Generated by tools/kernel_golden.py from\n")
        fh.write("# tools/check_collision_spec.py; do not edit. One case per line, every number\n")
        fh.write("# is the bit pattern of an fp64 in hex:\n")
        fh.write("#   has_grad nu r_zeta omega2 sigma c_wale acc[3] G[9] grho[3] df[27] |\n")
        fh.write("#   nu_t drho u[3] out[27]\n")
        fh.write("# G is row-major, G[3a+b] = d u_b / d x_a; grho[a] = d rho / d x_a;\n")
        fh.write("# omega2 = 0 means it follows from r_zeta. acc is the uniform force of the step\n")
        fh.write("# and of the step before, so the kick is k = acc (docs/spec/force.md 2.1).\n")
        for df, G, Grho, has_grad, acc, nu, r_zeta, omega2, sigma, cw in cases:
            nu_t, out, drho, u = reference(df, G, Grho, has_grad, acc, nu, r_zeta, omega2, sigma,
                                           cw)
            fields = [1.0 if has_grad else 0.0, nu, r_zeta, omega2, sigma, cw]
            fields += list(acc)
            fields += [G[a][b] for a in range(3) for b in range(3)]
            fields += list(Grho)
            fields += list(df)
            fields += [nu_t, drho]
            fields += list(u)
            fields += list(out)
            assert len(fields) == 80
            fh.write(" ".join(bits(v) for v in fields) + "\n")
    print("wrote %d cases to %s" % (len(cases), os.path.normpath(OUT)))


if __name__ == "__main__":
    main()
