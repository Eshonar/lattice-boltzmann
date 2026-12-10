"""Checks the one-buffer (AA) streaming rule of docs/spec/layout.md section 8.

Runs the same small case twice, with the two-buffer push rule of section 6 and with the
one-buffer rule, and compares the logical distributions bit for bit after every step. The box
is periodic with a wall at rest, a moving wall and a solid block inside, so every branch of
the wall rule is exercised. The collision is the real operator of docs/spec/collision.md
with the gradient blend on, so the macroscopic stage is covered as well.

Then the one-buffer rule runs once more with some of the cells at rest (flag 1) left out of
memory, as a patch that does not exist (layout.md section 5): any read or write of their
places fails, and the result must still equal the two-buffer run bit for bit.

Run:  python tools/check_aa_streaming.py
"""

import random
import sys

import check_collision_spec as S

NX, NY, NZ = 6, 6, 4
STEPS = 6
NU, R_ZETA, SIGMA = 0.01, 0.6, 0.9
OMEGA2 = 1 / (4.5 * R_ZETA * NU + 0.5)
WALLS = [[0.0, 0.0, 0.0], [0.05, 0.0, 0.02]]  # wall-velocity table; flag f uses row f - 1
WQ = [float(w) for w in S.W]
C = S.C


def cell(x, y, z):
    return (x % NX) + NX * ((y % NY) + NY * (z % NZ))


def coords(i):
    return i % NX, (i // NX) % NY, i // (NX * NY)


def shifted(i, c, sign=1):
    x, y, z = coords(i)
    return cell(x + sign * c[0], y + sign * c[1], z + sign * c[2])


N = NX * NY * NZ
FLAGS = [0] * N
for z in range(NZ):
    for x in range(NX):
        FLAGS[cell(x, 0, z)] = 1          # wall at rest
        FLAGS[cell(x, NY - 1, z)] = 2     # moving wall
FLAGS[cell(2, 2, 1)] = 1                  # solid block inside the fluid
FLAGS[cell(3, 2, 1)] = 1
FLUID = [i for i in range(N) if FLAGS[i] == 0]
# Cells at rest that have no storage in the second one-buffer run: the solid block and part of
# the wall at rest, so that links into them run along every axis and diagonal.
MISSING = {cell(2, 2, 1), cell(3, 2, 1)} | {cell(x, 0, z) for x in (0, 1, 2) for z in (0, 1)}
assert all(FLAGS[i] == 1 for i in MISSING)
NEXT = [[shifted(i, C[q]) for q in range(27)] for i in range(N)]       # i + c_q
PREV = [[shifted(i, C[q], -1) for q in range(27)] for i in range(N)]   # i - c_q
AXIS_P = [[NEXT[i][S.mi(*[1 + (a == b) for b in range(3)])] for a in range(3)] for i in range(N)]
AXIS_M = [[PREV[i][S.mi(*[1 + (a == b) for b in range(3)])] for a in range(3)] for i in range(N)]


def macros(arrivals):
    """Macroscopic stage. `arrivals(i)` returns the 27 pre-collision values of fluid cell i."""
    drho = [0.0] * N
    vel = [None] * N
    for i in range(N):
        if FLAGS[i] == 0:
            df = arrivals(i)
            d = sum(df)
            rho = 1 + d
            drho[i] = d
            vel[i] = [sum(C[q][a] * df[q] for q in range(27)) / rho for a in range(3)]
        else:
            vel[i] = WALLS[FLAGS[i] - 1]
    return drho, vel


def gradients(i, drho, vel):
    """Section 7 of the collision spec, including the solid-neighbour rules."""
    G = [[0.0] * 3 for _ in range(3)]
    gr = [0.0] * 3
    for a in range(3):
        ip, im = AXIS_P[i][a], AXIS_M[i][a]
        sp, sm = FLAGS[ip] != 0, FLAGS[im] != 0
        for b in range(3):
            if not sp and not sm:
                G[a][b] = (vel[ip][b] - vel[im][b]) / 2
            elif sm and not sp:
                G[a][b] = -(4.0 / 3.0) * vel[im][b] + vel[i][b] + vel[ip][b] / 3
            elif sp and not sm:
                G[a][b] = (4.0 / 3.0) * vel[ip][b] - vel[i][b] - vel[im][b] / 3
            else:
                G[a][b] = vel[ip][b] - vel[im][b]
        gr[a] = ((drho[i] if sp else drho[ip]) - (drho[i] if sm else drho[im])) / 2
    return G, gr


def collide(df, i, drho, vel):
    G, gr = gradients(i, drho, vel)
    out, d, _, _ = S.collide(df, G, True, [0.0] * 3, NU, OMEGA2, SIGMA, float, S.LINES_FL,
                             True, True, gr)
    return out, 1 + d


def bounced(out, rho, q, wall_flag):
    uw = WALLS[wall_flag - 1]
    return out[q] - 6 * WQ[q] * rho * (C[q][0] * uw[0] + C[q][1] * uw[1] + C[q][2] * uw[2])


def step_two_buffers(F):
    """Section 6: read F, write a second buffer."""
    drho, vel = macros(lambda i: F[i])
    Fn = [[0.0] * 27 for _ in range(N)]
    for i in FLUID:
        out, rho = collide(F[i], i, drho, vel)
        for q in range(27):
            dst = NEXT[i][q]
            if FLAGS[dst] == 0:
                Fn[dst][q] = out[q]
            else:
                Fn[i][26 - q] = bounced(out, rho, q, FLAGS[dst])
    return Fn


def read_place(i, q, even, missing):
    """Where the pre-collision value of direction q of fluid cell i lies."""
    if even:
        return i, q
    src = PREV[i][q]
    if src in missing:
        return i, q          # the bounced value was put in the cell's own place
    return src, 26 - q


def write_place(i, q, even, missing):
    """Where fluid cell i puts what it sends along direction q."""
    dst = NEXT[i][q]
    if FLAGS[dst] == 0:
        return (i, 26 - q) if even else (dst, q)
    if even and dst not in missing:
        return dst, q        # into the solid cell
    return i, 26 - q         # own place: odd steps, and even steps toward a missing patch


def arrivals_aa(A, even, missing=frozenset()):
    return lambda i: [A[c][s] for c, s in (read_place(i, q, even, missing) for q in range(27))]


def step_one_buffer(A, even, missing=frozenset()):
    """Section 8: update A in place. Every cell reads its 27 values, then writes 27 values."""
    read = arrivals_aa(A, even, missing)
    drho, vel = macros(read)
    for i in FLUID:
        df = list(read(i))
        out, rho = collide(df, i, drho, vel)
        for q in range(27):
            c, s = write_place(i, q, even, missing)
            wall = FLAGS[NEXT[i][q]]
            A[c][s] = out[q] if wall == 0 else bounced(out, rho, q, wall)


def slots(i, even, missing=frozenset()):
    """The 27 (cell, slot) places fluid cell i reads in one step, and the 27 it writes."""
    reads = {read_place(i, q, even, missing) for q in range(27)}
    writes = {write_place(i, q, even, missing) for q in range(27)}
    return reads, writes


def check_no_races(missing=frozenset()):
    """A place written by one cell is neither read nor written by any other cell, and no
    place of a missing cell is touched."""
    ok = True
    for even in (True, False):
        owner_w, owner_r = {}, {}
        for i in FLUID:
            reads, writes = slots(i, even, missing)
            ok &= all(c not in missing for c, _ in reads | writes)
            ok &= len(reads) == 27 and len(writes) == 27
            for s in writes:
                ok &= s not in owner_w
                owner_w[s] = i
            for s in reads:
                owner_r.setdefault(s, set()).add(i)
        for s, i in owner_w.items():
            ok &= owner_r.get(s, {i}) == {i}
    return ok


def main():
    rng = random.Random(2026)
    F = [[0.0] * 27 for _ in range(N)]
    for i in FLUID:
        u = [0.03 * rng.uniform(-1, 1) for _ in range(3)]
        feq = S.equilibrium(1 + 0.01 * rng.uniform(-1, 1), u, float)
        F[i] = [v + 1e-4 * WQ[q] * rng.uniform(-1, 1) for q, v in enumerate(feq)]
    A = [row[:] for row in F]
    # Without storage: reading or writing a missing cell fails (None is not subscriptable).
    B = [None if i in MISSING else row[:] for i, row in enumerate(F)]

    ok = check_no_races()
    print("no cell writes a place another cell reads or writes:", "ok" if ok else "FAIL")
    races = check_no_races(MISSING)
    print(f"the same with {len(MISSING)} cells at rest left out of memory:",
          "ok" if races else "FAIL")
    ok &= races

    for t in range(STEPS):
        F = step_two_buffers(F)
        step_one_buffer(A, t % 2 == 0)
        step_one_buffer(B, t % 2 == 0, MISSING)
        logical = arrivals_aa(A, (t + 1) % 2 == 0)
        same = all(list(logical(i)) == F[i] for i in FLUID)
        logical_b = arrivals_aa(B, (t + 1) % 2 == 0, MISSING)
        same_b = all(list(logical_b(i)) == F[i] for i in FLUID)
        mass = sum(sum(F[i]) for i in FLUID)
        print(f"step {t + 1}: one buffer == two buffers bit for bit: {'ok' if same else 'FAIL'};"
              f" without the missing cells: {'ok' if same_b else 'FAIL'}"
              f"   (mass deviation {mass:+.6e})")
        ok &= same and same_b
    print("ALL OK" if ok else "AA CHECK FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
