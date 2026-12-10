"""Checks docs/spec/collision.md.

Part 1 uses exact rational arithmetic: transform round trip, direct moments vs transform,
equilibrium fixed point, conservation, and the deviation formulas for the higher moments.
Part 2 runs small periodic shear-wave and sound-wave decays in floating point to check the
viscosities, the Galilean correction term and the defect terms of the gradient blend.

Run:  python tools/check_collision_spec.py
"""

import cmath
import math
import random
import sys
from fractions import Fraction as Fr

W1 = [Fr(1, 6), Fr(2, 3), Fr(1, 6)]
G1 = [Fr(1), Fr(0), Fr(1, 3)]
C = [(q % 3 - 1, (q // 3) % 3 - 1, q // 9 - 1) for q in range(27)]
W = [W1[c[0] + 1] * W1[c[1] + 1] * W1[c[2] + 1] for c in C]


def fwd1(fm, f0, fp, u, K):
    s = fm + fp
    d = fp - fm
    m0 = s + f0
    m1 = d - u * (m0 + K)
    m2 = s - 2 * u * d + u * u * (m0 + K)
    return m0, m1, m2


def inv1(m0, m1, m2, u, K):
    fm = ((m0 + K) * (u * u - u) + m1 * (2 * u - 1) + m2) / 2
    f0 = m0 * (1 - u * u) - 2 * u * m1 - m2 - K * u * u
    fp = ((m0 + K) * (u * u + u) + m1 * (2 * u + 1) + m2) / 2
    return fm, f0, fp


def lines(conv):
    """(axis, index triple, K) for the three passes, in x, y, z order."""
    out = {0: [], 1: [], 2: []}
    for c in range(3):
        for b in range(3):
            out[0].append(([i + 3 * b + 9 * c for i in range(3)], conv(G1[b] * G1[c])))
    for c in range(3):
        for i in range(3):
            out[1].append(([i + 3 * j + 9 * c for j in range(3)], conv(W1[i] * G1[c])))
    for j in range(3):
        for i in range(3):
            out[2].append(([i + 3 * j + 9 * k for k in range(3)], conv(W1[i] * W1[j])))
    return out


LINES_FR = lines(lambda v: v)
LINES_FL = lines(float)


def forward(df, u, table):
    m = list(df)
    for axis in (2, 1, 0):
        for idx, K in table[axis]:
            m[idx[0]], m[idx[1]], m[idx[2]] = fwd1(m[idx[0]], m[idx[1]], m[idx[2]], u[axis], K)
    return m


# Lines that carry the momentum of an axis out of its pass: those of order 0 in the axes
# still to come.
CARRY = {
    0: [[0, 1, 2]],
    1: [[i + 3 * j for j in range(3)] for i in range(3)],
    2: [[i + 3 * j + 9 * k for k in range(3)] for j in range(3) for i in range(3)],
}


def backward(m, u, table):
    """Section 6."""
    f = list(m)
    for axis in (0, 1, 2):
        for idx, K in table[axis]:
            f[idx[0]], f[idx[1]], f[idx[2]] = inv1(f[idx[0]], f[idx[1]], f[idx[2]], u[axis], K)
    return f


REST = 13
AXIS_PAIR = [(14, 12), (16, 10), (22, 4)]   # (+e, -e) for x, y, z


def post_correction(df, out, rho, kick, conv):
    """Section 6.1: what the collision changed must add up to no mass and to the momentum
    rho * k, k the kick of the body force (docs/spec/force.md 2.2). The rest direction takes
    the sum, each pair of axis directions takes the first moment along its axis
    antisymmetrically, which leaves the second moments alone."""
    d = [out[q] - df[q] for q in range(27)]
    r0 = d[0]
    for q in range(1, 27):
        r0 = r0 + d[q]
    half = conv(Fr(1, 2))
    for a, (plus, minus) in enumerate(AXIS_PAIR):
        r = None
        for q in range(27):
            if C[q][a] != 0:
                term = d[q] if C[q][a] > 0 else -d[q]
                r = term if r is None else r + term
        r = r - rho * kick[a]
        d[plus] = d[plus] - half * r
        d[minus] = d[minus] + half * r
    d[REST] = d[REST] - r0
    return [df[q] + d[q] for q in range(27)]


def mi(a, b, c):
    return a + 3 * b + 9 * c


def collide(df, G, has_grad, kick, nu, omega2, sigma, conv, table, correction=True,
            fd_defect=True, Grho=None, post=True):
    """Section 3-6 of the spec with the half-step body force of docs/spec/force.md 2.2.
    `conv` turns Fractions into the working number type.

    `kick` is k = u - w of a uniform force, (a_prev + a_now) / 2: the second moments are taken
    about the stored velocity w = j / rho, everything after them about u = w + k, the
    post-collision first central moments are -(j - rho w) (zero in exact arithmetic) and the
    momentum grows by rho k. `Grho` is the density gradient of section 7 (None means zero).
    `correction`, `fd_defect` and `post` exist only so the tests can show what the terms do;
    the spec has all on.
    """
    third = conv(Fr(1, 3))
    drho = sum(df)
    rho = 1 + drho
    j = [sum(C[q][a] * df[q] for q in range(27)) for a in range(3)]
    w = [j[a] / rho for a in range(3)]
    u = [w[a] + kick[a] for a in range(3)]
    P = {}
    for a in range(3):
        for b in range(a, 3):
            P[(a, b)] = sum(C[q][a] * C[q][b] * df[q] for q in range(27))
    m2 = {}
    for a in range(3):
        m2[(a, a)] = P[(a, a)] - 2 * w[a] * j[a] + rho * w[a] * w[a]
        for b in range(a + 1, 3):
            m2[(a, b)] = P[(a, b)] - w[a] * j[b] - w[b] * j[a] + rho * w[a] * w[b]
    k1 = [j[a] - rho * w[a] for a in range(3)]

    Nxx = m2[(0, 0)] - drho * third
    Nyy = m2[(1, 1)] - drho * third
    Nzz = m2[(2, 2)] - drho * third
    Nxy, Nxz, Nyz = m2[(0, 1)], m2[(0, 2)], m2[(1, 2)]

    omega1 = 1 / (3 * nu + conv(Fr(1, 2)))
    ux2, uy2, uz2 = u[0] * u[0], u[1] * u[1], u[2] * u[2]
    if has_grad:
        trG = G[0][0] + G[1][1] + G[2][2]
        cs = -(rho / (3 * omega1))
        fxy = cs * (G[0][1] + G[1][0])
        fxz = cs * (G[0][2] + G[2][0])
        fyz = cs * (G[1][2] + G[2][1])
        cd = -(2 * rho / (3 * omega1))
        cb = -(2 * rho / (9 * omega2)) * trG
        fxx = cd * (G[0][0] - trG * third) + cb
        fyy = cd * (G[1][1] - trG * third) + cb
        fzz = cd * (G[2][2] - trG * third) + cb
        if fd_defect and correction:
            # Section 4.3: the populations carry the lattice's third-moment defect in their
            # diagonal non-equilibrium. Its velocity-gradient part is what the Galilean
            # correction of the relaxation step cancels; the finite-difference value must
            # carry the same terms, otherwise the blend leaves a stress error proportional
            # to (1 - sigma) u^2 that does not shrink with the viscosity.
            dfc = conv(Fr(3, 2)) * rho
            fxx = fxx + dfc * ux2 * G[0][0]
            fyy = fyy + dfc * uy2 * G[1][1]
            fzz = fzz + dfc * uz2 * G[2][2]
            if Grho is not None:
                # density-gradient part of the same defect: the relaxation step does not
                # cancel it, so it sits in the populations divided by the relaxation rate
                rx = ux2 * u[0] * Grho[0]
                ry = uy2 * u[1] * Grho[1]
                rz = uz2 * u[2] * Grho[2]
                rm = (rx + ry + rz) * third
                fxx = fxx + (rx - rm) / omega1 + rm / omega2
                fyy = fyy + (ry - rm) / omega1 + rm / omega2
                fzz = fzz + (rz - rm) / omega1 + rm / omega2
        Nxx = sigma * Nxx + (1 - sigma) * fxx
        Nyy = sigma * Nyy + (1 - sigma) * fyy
        Nzz = sigma * Nzz + (1 - sigma) * fzz
        Nxy = sigma * Nxy + (1 - sigma) * fxy
        Nxz = sigma * Nxz + (1 - sigma) * fxz
        Nyz = sigma * Nyz + (1 - sigma) * fyz

    A = Nxx - Nyy
    B = Nxx - Nzz
    T = Nxx + Nyy + Nzz
    Dx = -(omega1 / (2 * rho)) * (A + B) - (omega2 / (2 * rho)) * T
    Dy = Dx + (3 * omega1 / (2 * rho)) * A
    Dz = Dx + (3 * omega1 / (2 * rho)) * B
    half = conv(Fr(1, 2))
    g = 1 if correction else 0
    As = (1 - omega1) * A - g * 3 * rho * (1 - omega1 * half) * (ux2 * Dx - uy2 * Dy)
    Bs = (1 - omega1) * B - g * 3 * rho * (1 - omega1 * half) * (ux2 * Dx - uz2 * Dz)
    Ts = (1 - omega2) * T - g * 3 * rho * (1 - omega2 * half) * (ux2 * Dx + uy2 * Dy + uz2 * Dz)
    a = (As + Bs + Ts) * third + drho * third
    b = (Ts - 2 * As + Bs) * third + drho * third
    c = (Ts + As - 2 * Bs) * third + drho * third
    p = (1 - omega1) * Nxy
    q = (1 - omega1) * Nxz
    r = (1 - omega1) * Nyz

    ninth = conv(Fr(1, 9))
    m = [0 * drho] * 27
    m[mi(0, 0, 0)] = drho
    m[mi(1, 0, 0)], m[mi(0, 1, 0)], m[mi(0, 0, 1)] = -k1[0], -k1[1], -k1[2]
    m[mi(2, 0, 0)], m[mi(0, 2, 0)], m[mi(0, 0, 2)] = a, b, c
    m[mi(1, 1, 0)], m[mi(1, 0, 1)], m[mi(0, 1, 1)] = p, q, r
    A2 = (a * b + 2 * p * p + (a + b) * third - drho * ninth) / rho
    B2 = (a * c + 2 * q * q + (a + c) * third - drho * ninth) / rho
    C2 = (b * c + 2 * r * r + (b + c) * third - drho * ninth) / rho
    d1 = ((a + third) * r + 2 * p * q) / rho
    d2 = ((b + third) * q + 2 * p * r) / rho
    d3 = ((c + third) * p + 2 * q * r) / rho
    m[mi(2, 2, 0)], m[mi(2, 0, 2)], m[mi(0, 2, 2)] = A2, B2, C2
    m[mi(2, 1, 1)], m[mi(1, 2, 1)], m[mi(1, 1, 2)] = d1, d2, d3
    t1 = (a * C2 + b * B2 + c * A2 + (a + b + c) * ninth + (A2 + B2 + C2) * third
          + 4 * (r * d1 + q * d2 + p * d3)) / rho
    t2 = (16 * p * q * r + 4 * (q * q * b + r * r * a + p * p * c)
          + conv(Fr(4, 3)) * (p * p + q * q + r * r) + 2 * a * b * c
          + conv(Fr(2, 3)) * (a * b + b * c + c * a) + conv(Fr(2, 9)) * (a + b + c)) / (rho * rho)
    t3 = (drho - drho * drho) / (27 * rho * rho)
    m[mi(2, 2, 2)] = t1 - t2 + t3
    out = backward(m, u, table)
    if post:
        out = post_correction(df, out, rho, kick, conv)
    return out, drho, u, m


def equilibrium(rho, u, conv):
    """Tensor-product equilibrium, as a deviation from the weights."""
    third = conv(Fr(1, 3))
    phi = []
    for a in range(3):
        phi.append([(u[a] * u[a] - u[a] + third) / 2, conv(Fr(2, 3)) - u[a] * u[a],
                    (u[a] * u[a] + u[a] + third) / 2])
    return [rho * phi[0][C[q][0] + 1] * phi[1][C[q][1] + 1] * phi[2][C[q][2] + 1] - conv(W[q])
            for q in range(27)]


def rnd(rng, scale):
    return Fr(rng.randint(-10**6, 10**6), 10**6) * scale


def part1():
    rng = random.Random(12345)
    ident = lambda v: v
    ok = True

    # round trip and direct moments
    for _ in range(5):
        df = [rnd(rng, Fr(1, 50)) * W[q] * 27 for q in range(27)]
        u = [rnd(rng, Fr(1, 5)) for _ in range(3)]
        m = forward(df, u, LINES_FR)
        back = backward(m, u, LINES_FR)
        ok &= back == df
        # with u equal to the true velocity the first central moments vanish and the second
        # moments match section 3
        rho = 1 + sum(df)
        j = [sum(C[q][a] * df[q] for q in range(27)) for a in range(3)]
        ut = [j[a] / rho for a in range(3)]
        mt = forward(df, ut, LINES_FR)
        ok &= mt[mi(1, 0, 0)] == 0 and mt[mi(0, 1, 0)] == 0 and mt[mi(0, 0, 1)] == 0
        Pxx = sum(C[q][0] ** 2 * df[q] for q in range(27))
        Pxy = sum(C[q][0] * C[q][1] * df[q] for q in range(27))
        ok &= mt[mi(2, 0, 0)] == Pxx - rho * ut[0] ** 2
        ok &= mt[mi(1, 1, 0)] == Pxy - rho * ut[0] * ut[1]
    print("transform round trip, direct moments      :", "ok" if ok else "FAIL")
    allok = ok

    # equilibrium: central-moment deviations are drho * g g g, and it is a fixed point
    ok = True
    for _ in range(5):
        rho = 1 + rnd(rng, Fr(1, 20))
        u = [rnd(rng, Fr(1, 5)) for _ in range(3)]
        feq = equilibrium(rho, u, ident)
        m = forward(feq, u, LINES_FR)
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    ok &= m[mi(a, b, c)] == (rho - 1) * G1[a] * G1[b] * G1[c]
        out, drho, uo, _ = collide(feq, None, False, [Fr(0)] * 3, Fr(1, 100), Fr(1), Fr(1),
                                   ident, LINES_FR)
        ok &= out == feq and uo == u
        # also with the gradient blend switched on and a zero gradient
        Z = [[Fr(0)] * 3 for _ in range(3)]
        out2, _, _, _ = collide(feq, Z, True, [Fr(0)] * 3, Fr(1, 100), Fr(9, 10), Fr(49, 50),
                                ident, LINES_FR, Grho=[Fr(0)] * 3)
        ok &= out2 == feq
    print("equilibrium moments and fixed point       :", "ok" if ok else "FAIL")
    allok &= ok

    # conservation, post-collision cumulant structure, deviation formulas vs definition
    ok = True
    for trial in range(6):
        df = [rnd(rng, Fr(1, 50)) * W[q] * 27 for q in range(27)]
        Gm = [[rnd(rng, Fr(1, 100)) for _ in range(3)] for _ in range(3)]
        acc = [rnd(rng, Fr(1, 1000)) for _ in range(3)] if trial % 2 else [Fr(0)] * 3
        nu, om2, sig = Fr(1, 37), Fr(7, 5), Fr(9, 10)
        Gr = [rnd(rng, Fr(1, 100)) for _ in range(3)]
        # without the correction of 6.1, so that conservation is a property of the formulas
        out, drho, u, m = collide(df, Gm, True, acc, nu, om2, sig, ident, LINES_FR, Grho=Gr,
                                  post=False)
        # in exact arithmetic the correction of 6.1 changes nothing
        fixed, _, _, _ = collide(df, Gm, True, acc, nu, om2, sig, ident, LINES_FR, Grho=Gr)
        ok &= fixed == out
        rho = 1 + drho
        ok &= sum(out) == sum(df)
        for a in range(3):
            j0 = sum(C[q][a] * df[q] for q in range(27))
            j1 = sum(C[q][a] * out[q] for q in range(27))
            ok &= j1 == j0 + rho * acc[a]
        # definition of the higher moments in full central moments
        k = lambda a, b, c: m[mi(a, b, c)] + G1[a] * G1[b] * G1[c]
        k200, k020, k002 = k(2, 0, 0), k(0, 2, 0), k(0, 0, 2)
        k110, k101, k011 = k(1, 1, 0), k(1, 0, 1), k(0, 1, 1)
        ok &= k(2, 2, 0) == (k200 * k020 + 2 * k110 ** 2) / rho
        ok &= k(2, 0, 2) == (k200 * k002 + 2 * k101 ** 2) / rho
        ok &= k(0, 2, 2) == (k020 * k002 + 2 * k011 ** 2) / rho
        ok &= k(2, 1, 1) == (k200 * k011 + 2 * k110 * k101) / rho
        ok &= k(1, 2, 1) == (k020 * k101 + 2 * k110 * k011) / rho
        ok &= k(1, 1, 2) == (k002 * k110 + 2 * k101 * k011) / rho
        k222 = ((k200 * k(0, 2, 2) + k020 * k(2, 0, 2) + k002 * k(2, 2, 0)
                 + 4 * (k011 * k(2, 1, 1) + k101 * k(1, 2, 1) + k110 * k(1, 1, 2))) / rho
                - (16 * k110 * k101 * k011
                   + 4 * (k101 ** 2 * k020 + k011 ** 2 * k200 + k110 ** 2 * k002)
                   + 2 * k200 * k020 * k002) / rho ** 2)
        ok &= k(2, 2, 2) == k222
        # forward transform of the output reproduces the prescribed moments
        ok &= forward(out, u, LINES_FR) == m
    print("conservation, higher-moment formulas      :", "ok" if ok else "FAIL")
    allok &= ok
    return allok


def shear_decay(n, steps, nu, u0, diagonal, sigma, correction, eps=1e-4, fd_defect=True):
    """Periodic n x n x 1 box. Returns the viscosity measured from the decay of one mode."""
    nz = 1
    k = 2 * math.pi / n
    cells = [(x, y) for y in range(n) for x in range(n)]
    idx = {c: i for i, c in enumerate(cells)}

    def phase(x, y):
        return k * (x + y) if diagonal else k * x

    f = []
    for (x, y) in cells:
        s = eps * math.sin(phase(x, y))
        u = [u0 + s, -s, 0.0] if diagonal else [u0, s, 0.0]
        f.append(equilibrium(1.0, u, float))
    k2 = 2 * k * k if diagonal else k * k

    def amplitude(us):
        acc = 0j
        for (x, y), u in zip(cells, us):
            v = (u[0] - u[1]) if diagonal else u[1]
            acc += v * cmath.exp(-1j * phase(x, y))
        return abs(acc)

    t1, t2 = steps // 4, steps
    a1 = a2 = None
    for step in range(steps + 1):
        us, rhos = [], []
        for df in f:
            rho = 1 + sum(df)
            us.append([sum(C[q][a] * df[q] for q in range(27)) / rho for a in range(3)])
            rhos.append(rho)
        if step == t1:
            a1 = amplitude(us)
        if step == t2:
            a2 = amplitude(us)
            break
        new = [[0.0] * 27 for _ in cells]
        for (x, y), df in zip(cells, f):
            G = Gr = None
            if sigma < 1.0:
                ixp, ixm = idx[((x + 1) % n, y)], idx[((x - 1) % n, y)]
                iyp, iym = idx[(x, (y + 1) % n)], idx[(x, (y - 1) % n)]
                G = [[(us[ixp][b] - us[ixm][b]) / 2 for b in range(3)],
                     [(us[iyp][b] - us[iym][b]) / 2 for b in range(3)],
                     [0.0, 0.0, 0.0]]
                Gr = [(rhos[ixp] - rhos[ixm]) / 2, (rhos[iyp] - rhos[iym]) / 2, 0.0]
            out, _, _, _ = collide(df, G, sigma < 1.0, [0.0] * 3, nu, 1.0, sigma, float,
                                   LINES_FL, correction, fd_defect, Gr)
            for q in range(27):
                dst = idx[((x + C[q][0]) % n, (y + C[q][1]) % n)]
                new[dst][q] = out[q]
        f = new
    return -math.log(a2 / a1) / (k2 * (t2 - t1))


def acoustic_wave(n, steps, nu, omega2, u0, sigma, eps=1e-5, fd_defect=True):
    """Right-running plane sound wave in a periodic n x 1 x 1 box over a background flow u0.

    Returns (phase speed relative to the flow, damping coefficient Gamma) where the wave
    amplitude follows exp(-Gamma k^2 t). Theory: speed 1/sqrt(3), Gamma = 2 nu / 3 + zeta / 2
    with the bulk viscosity zeta = (2/9)(1/omega2 - 1/2).
    """
    k = 2 * math.pi / n
    cs = 1 / math.sqrt(3)
    f = []
    for x in range(n):
        s = eps * math.sin(k * x)
        f.append(equilibrium(1.0 + s, [u0 + cs * s, 0.0, 0.0], float))

    def right_running(us, rhos):
        acc = 0j
        for x in range(n):
            acc += ((rhos[x] - 1.0) + (us[x][0] - u0) / cs) * cmath.exp(-1j * k * x)
        return acc / 2

    t1, t2 = steps // 4, steps
    r1 = r2 = None
    unwrapped = 0.0
    prev = None
    for step in range(steps + 1):
        us, rhos = [], []
        for df in f:
            rho = 1 + sum(df)
            us.append([sum(C[q][a] * df[q] for q in range(27)) / rho for a in range(3)])
            rhos.append(rho)
        r = right_running(us, rhos)
        if prev is not None and step > t1:
            unwrapped += cmath.phase(r / prev)
        prev = r
        if step == t1:
            r1 = r
        if step == t2:
            r2 = r
            break
        new = [[0.0] * 27 for _ in range(n)]
        for x in range(n):
            G = Gr = None
            if sigma < 1.0:
                ip, im = (x + 1) % n, (x - 1) % n
                G = [[(us[ip][b] - us[im][b]) / 2 for b in range(3)], [0.0] * 3, [0.0] * 3]
                Gr = [(rhos[ip] - rhos[im]) / 2, 0.0, 0.0]
            out, _, _, _ = collide(f[x], G, sigma < 1.0, [0.0] * 3, nu, omega2, sigma, float,
                                   LINES_FL, True, fd_defect, Gr)
            for q in range(27):
                new[(x + C[q][0]) % n][q] += out[q]
        f = new
    speed = -unwrapped / (k * (t2 - t1)) - u0
    gamma = -math.log(abs(r2) / abs(r1)) / (k * k * (t2 - t1))
    return speed, gamma


def momentum_drift(post, n=4, steps=300):
    """Periodic n x n x 1 box with a uniform flow and a small perturbation, no gradients.
    Returns the velocity and the change of the total momentum per cell and step, computed
    exactly from the stored values."""
    u0 = [0.046, 0.028, 0.021]
    k = 2 * math.pi / n
    cells = [(x, y) for y in range(n) for x in range(n)]
    idx = {c: i for i, c in enumerate(cells)}
    f = []
    for (x, y) in cells:
        e = 1e-3 * math.sin(k * x) * math.cos(k * y)
        f.append(equilibrium(1.0 + e, [u0[0] + e, u0[1] - e, u0[2] + e], float))

    def total(f):
        return [sum(Fr(C[q][a]) * Fr(df[q]) for df in f for q in range(27)) for a in range(3)]

    start = total(f)
    for _ in range(steps):
        new = [[0.0] * 27 for _ in cells]
        for (x, y), df in zip(cells, f):
            out, _, _, _ = collide(df, None, False, [0.0] * 3, 1e-3, 1.0, 1.0, float, LINES_FL,
                                   post=post)
            for q in range(27):
                new[idx[((x + C[q][0]) % n, (y + C[q][1]) % n)]][q] = out[q]
        f = new
    end = total(f)
    return u0, [float(end[a] - start[a]) / (len(cells) * steps) for a in range(3)]


def sound_drift(post, n=32, steps=512, amp=1e-3):
    """Periodic n x 1 x 1 box: a plane sound wave along x on a uniform flow of Mach 0.1 in
    the direction (0.8, 0.6, 0), no gradients. The velocity across the wave is the same in
    every cell and step, so a rounding error of the inverse transform that depends on it has
    the same sign everywhere. Returns the flow velocity and the change per cell and step of
    the total mass and momentum, computed exactly from the stored values."""
    cs = 1 / math.sqrt(3)
    u0 = [0.08 * cs, 0.06 * cs, 0.0]
    k = 2 * math.pi / n
    f = []
    for x in range(n):
        e = amp * math.sin(k * x)
        f.append(equilibrium(1.0 + e, [u0[0] + cs * e, u0[1], u0[2]], float))

    def total(f):
        mass = sum(Fr(v) for df in f for v in df)
        return [mass] + [sum(Fr(C[q][a]) * Fr(df[q]) for df in f for q in range(27))
                         for a in range(3)]

    start = total(f)
    for _ in range(steps):
        new = [[0.0] * 27 for _ in range(n)]
        for x, df in enumerate(f):
            out, _, _, _ = collide(df, None, False, [0.0] * 3, 1e-3, 1.0, 1.0, float, LINES_FL,
                                   post=post)
            for q in range(27):
                new[(x + C[q][0]) % n][q] = out[q]
        f = new
    end = total(f)
    return u0, [float(end[i] - start[i]) / (n * steps) for i in range(4)]


def part2():
    ok = True
    nu = 0.02
    # plane sound wave: speed 1/sqrt(3) and viscous damping, with and without background flow
    cs = 1 / math.sqrt(3)
    print("plane sound wave, n=32 (theory: speed 0.57735, Gamma = 2nu/3 + (1/9)(1/omega2 - 1/2)):")
    for omega2, u0, sigma in ((1.0, 0.0, 1.0), (1.0, 0.1, 1.0), (1.6, 0.0, 1.0), (1.0, 0.0, 0.9)):
        speed, gamma = acoustic_wave(32, 400, nu, omega2, u0, sigma)
        theory = 2 * nu / 3 + (1.0 / 9.0) * (1 / omega2 - 0.5)
        print(f"  omega2={omega2:.1f} U0={u0:.1f} sigma={sigma:.1f}: speed {speed:.5f} "
              f"({speed / cs:.5f} of theory), Gamma {gamma:.5f} ({gamma / theory:.4f} of theory)")
        ok &= abs(speed / cs - 1) < 0.01 and abs(gamma / theory - 1) < 0.05

    # axis-aligned shear wave on a fine wave: viscosity must match
    v = shear_decay(24, 240, nu, 0.0, False, 1.0, True)
    err = abs(v / nu - 1)
    print(f"axis shear wave, n=24: nu_measured/nu = {v / nu:.5f}")
    ok &= err < 0.02
    v = shear_decay(24, 240, nu, 0.0, False, 0.9, True)
    print(f"  with gradient blend sigma=0.9      = {v / nu:.5f}")
    ok &= abs(v / nu - 1) < 0.03

    # diagonal shear wave over a background flow: the correction must remove the U0 dependence
    res = {}
    for corr in (True, False):
        for u0 in (0.0, 0.1, 0.2):
            res[(corr, u0)] = shear_decay(12, 160, nu, u0, True, 1.0, corr) / nu
    print("diagonal shear wave, n=12, nu_measured/nu:")
    for corr in (True, False):
        row = "  ".join(f"U0={u0:.1f}: {res[(corr, u0)]:.5f}" for u0 in (0.0, 0.1, 0.2))
        print(f"  correction {'on ' if corr else 'off'}  {row}")
    spread_on = abs(res[(True, 0.2)] - res[(True, 0.0)])
    spread_off = abs(res[(False, 0.2)] - res[(False, 0.0)])
    print(f"  spread over U0: on {spread_on:.5f}, off {spread_off:.5f}")
    ok &= spread_on < 0.25 * spread_off

    # sound wave over a background flow with the gradient blend: with the defect terms of
    # section 4.3 the damping must not depend on U0; without them the wave is amplified
    nu = 1e-3
    zeta = 0.6 * nu
    omega2 = 1 / (4.5 * zeta + 0.5)
    theory = 2 * nu / 3 + zeta / 2
    flows = (0.0, 0.173, -0.173)
    res = {}
    for u0 in flows:
        res[(True, u0)] = acoustic_wave(32, 600, nu, omega2, u0, 0.9)[1] / theory
    res[(False, 0.0)] = res[(True, 0.0)]
    for u0 in flows[1:]:
        res[(False, u0)] = acoustic_wave(32, 600, nu, omega2, u0, 0.9, fd_defect=False)[1] / theory
    print("sound wave over a flow with blend sigma=0.9, n=32, nu=0.001, Gamma/theory:")
    for defect in (True, False):
        row = "  ".join(f"U0={u0:+.3f}: {res[(defect, u0)]:.4f}" for u0 in flows)
        print(f"  defect terms {'on ' if defect else 'off'}  {row}")
    spread = max(abs(res[(True, u0)] - res[(True, 0.0)]) for u0 in flows[1:])
    print(f"  spread over U0 with the terms: {spread:.4f} (limit 0.05)")
    ok &= spread < 0.05

    # The line constants are binary multiples of 1/3 and 1/9. In fp64 each of them rounds to
    # (1 - 2^-54) times its value, so the y and z pass of the inverse transform return
    # 2^-54 u less momentum than they were given. The correction of 6.1 removes that.
    bias = 2.0 ** -54
    ksum = [sum(Fr(K) for idx, K in LINES_FL[ax] if idx in CARRY[ax]) - 1 for ax in range(3)]
    print("momentum carried by the rounded line constants, sum K - 1 (x, y, z), in 2^-54:",
          ", ".join(f"{float(v) / bias:+.3f}" for v in ksum))
    ok &= [float(v) / bias for v in ksum] == [0.0, -1.0, -1.0]
    print("momentum change per cell and step in a periodic box, in units of 2^-54 u:")
    for post in (False, True):
        u0, drift = momentum_drift(post)
        rel = [drift[a] / (bias * u0[a]) for a in range(3)]
        print(f"  correction {'on ' if post else 'off'}  x {rel[0]:+.3f}  y {rel[1]:+.3f}  z {rel[2]:+.3f}"
              + ("   (limit 0.05 in size)" if post else "   (expected 0, -1, -1)"))
        if post:
            ok &= all(abs(v) < 0.05 for v in rel)
        else:
            ok &= abs(rel[0]) < 0.1 and abs(rel[1] + 1) < 0.1 and abs(rel[2] + 1) < 0.1
    print("sound wave on a uniform flow, 32 x 1 x 1: change per cell and step, mass in 2^-54,"
          " momentum in 2^-54 u:")
    for post in (False, True):
        u0, drift = sound_drift(post)
        rel = [drift[0] / bias, drift[1] / (bias * u0[0]), drift[2] / (bias * u0[1])]
        print(f"  correction {'on ' if post else 'off'}  mass {rel[0]:+.4f}  x {rel[1]:+.3f}  y {rel[2]:+.3f}"
              + ("   (limit 0.05 in size)" if post else ""))
        if post:
            ok &= all(abs(v) < 0.05 for v in rel)
    return ok


if __name__ == "__main__":
    good = part1()
    good &= part2()
    print("ALL OK" if good else "SPEC CHECK FAILED")
    sys.exit(0 if good else 1)
