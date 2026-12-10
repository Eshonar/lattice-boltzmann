"""Checks the AA rule for wall nodes of docs/spec/wall_kernel.md section 7.

A level with wall nodes runs the same small case twice: with two buffers (wall_kernel.md
section 4: the regular step skips the wall-node cells, the wall-node stages read and write
the level's F_dst) and on one buffer (layout.md section 8 for the regular cells, section 7 of
wall_kernel.md for the wall nodes, which keep their own distributions in two node buffers and
use the level's places of their cells only to pass values to and from regular cells). After
every step the logical distributions of the regular cells and of the wall nodes must agree
bit for bit, and no place written in a phase may be read or written by anyone else in it.

The wall-node stages are a model, not wall.md: what matters here is which place each value
goes through. A wall node collides like a regular cell; along each direction it sends its
post-collision value to a regular cell (K3), copies it to another wall node, or reflects it
from a solid cell (K6 'copy' and 'reflect'), and it receives from regular cells through the
level (K6 'regular'). One cell holds two nodes (a split cell): the first node owns the cell's
places, the second exchanges with regular cells only by sending, as the kernel table allows.

Run:  python tools/check_aa_walls.py
"""

import random
import sys

import check_aa_streaming as A

S = A.S
N, C, NEXT, PREV, FLAGS = A.N, A.C, A.NEXT, A.PREV, A.FLAGS

# Wall-node cells: fluid cells next to the solid block and some next to the wall at rest.
WALL_CELLS = sorted({A.cell(x, y, z) for (x, y, z) in [
    (1, 2, 1), (4, 2, 1), (2, 3, 1), (3, 3, 1), (2, 1, 1), (3, 1, 1), (2, 2, 0), (3, 2, 2),
    (0, 1, 0), (1, 1, 0), (5, 1, 3), (0, 1, 3),
]})
assert all(FLAGS[i] == 0 for i in WALL_CELLS)
SPLIT = A.cell(2, 3, 1)  # this cell holds a second node
REGULAR = [i for i in A.FLUID if i not in WALL_CELLS]

# Nodes: (cell, first?). Node k of the split cell's second node is the last one.
NODES = [(i, True) for i in WALL_CELLS] + [(SPLIT, False)]
NODE_OF_CELL = {i: k for k, (i, first) in enumerate(NODES) if first}
SECOND = len(NODES) - 1


def sender_to_regular(z, q):
    """The node that sends along q into regular cell z from the wall-node cell z - c_q, or
    None. Of a split cell, the second node sends along the directions with c_q . (1, 1, 1)
    odd, so each (z, q) has one sender (two-buffer rule)."""
    y = PREV[z][q]
    if y not in NODE_OF_CELL:
        return None
    if y == SPLIT and sum(C[q]) % 2 == 1:
        return SECOND
    return NODE_OF_CELL[y]


def in_case(k, q):
    """How node k gets direction q at t + 1: ('regular', x), ('copy', j) or ('reflect',)."""
    y, first = NODES[k]
    src = PREV[y][q]
    if FLAGS[src] != 0:
        return ("reflect",)
    if src in NODE_OF_CELL:
        if src == SPLIT and sum(C[q]) % 2 == 1:
            return ("copy", SECOND)
        return ("copy", NODE_OF_CELL[src])
    # from a regular cell: only the first node receives through the level
    return ("regular", src) if first else ("reflect",)


def node_macros(drho, vel, NF):
    """K1: every node's moments from its own distributions; the first node's go to the cell."""
    for k, (y, first) in enumerate(NODES):
        if first:
            df = NF[k]
            d = sum(df)
            drho[y] = d
            vel[y] = [sum(C[q][a] * df[q] for q in range(27)) / (1 + d) for a in range(3)]


def node_collide(NF, drho, vel):
    posts = []
    for k, (y, _) in enumerate(NODES):
        out, rho = A.collide(NF[k], y, drho, vel)
        posts.append((out, rho))
    return posts


def node_gather(k, q, posts, regular_value):
    case = in_case(k, q)
    if case[0] == "regular":
        return regular_value
    if case[0] == "copy":
        return posts[case[1]][0][q]
    out, rho = posts[k]
    return out[26 - q]  # reflection from a solid: the node's own value of the opposite direction


def step_two_buffers(F, NF):
    """wall_kernel.md section 4: regular cells (wall-node cells skipped) and wall stages."""
    drho, vel = A.macros(lambda i: F[i])
    node_macros(drho, vel, NF)
    Fn = [[0.0] * 27 for _ in range(N)]
    for i in REGULAR:
        out, rho = A.collide(F[i], i, drho, vel)
        for q in range(27):
            dst = NEXT[i][q]
            if FLAGS[dst] == 0:
                Fn[dst][q] = out[q]
            else:
                Fn[i][26 - q] = A.bounced(out, rho, q, FLAGS[dst])
    posts = node_collide(NF, drho, vel)
    for z in REGULAR:  # K3: post values to regular cells
        for q in range(27):
            k = sender_to_regular(z, q)
            if k is not None:
                Fn[z][q] = posts[k][0][q]
    NFn = [[node_gather(k, q, posts, Fn[NODES[k][0]][q]) for q in range(27)]
           for k in range(len(NODES))]
    return Fn, NFn


def k3_place(k, z, q, even):
    """Section 7: where node k (cell y) puts the value it sends along q to regular cell z."""
    y = NODES[k][0]
    return (y, 26 - q) if even else (z, q)


def k6_place(k, q, even):
    """Section 7: where first node k (cell y) finds what regular cell x = y - c_q sent it."""
    y = NODES[k][0]
    x = PREV[y][q]
    return (x, 26 - q) if even else (y, q)


def regular_reads(i, even):
    return [A.read_place(i, q, even, frozenset()) for q in range(27)]


def regular_writes(i, even):
    return [A.write_place(i, q, even, frozenset()) for q in range(27)]


def step_one_buffer(L, NF, even):
    """layout.md section 8 for the regular cells, wall_kernel.md section 7 for the nodes."""
    drho, vel = A.macros(lambda i: [L[c][s] for c, s in regular_reads(i, even)]
                         if i not in WALL_CELLS else [0.0] * 27)
    node_macros(drho, vel, NF)
    for i in REGULAR:
        df = [L[c][s] for c, s in regular_reads(i, even)]
        out, rho = A.collide(df, i, drho, vel)
        for q, (c, s) in enumerate(regular_writes(i, even)):
            wall = FLAGS[NEXT[i][q]]
            L[c][s] = out[q] if wall == 0 else A.bounced(out, rho, q, wall)
    posts = node_collide(NF, drho, vel)
    for z in REGULAR:
        for q in range(27):
            k = sender_to_regular(z, q)
            if k is not None:
                c, s = k3_place(k, z, q, even)
                L[c][s] = posts[k][0][q]
    NFn = []
    for k in range(len(NODES)):
        row = []
        for q in range(27):
            case = in_case(k, q)
            v = None
            if case[0] == "regular":
                c, s = k6_place(k, q, even)
                v = L[c][s]
            row.append(node_gather(k, q, posts, v))
        NFn.append(row)
    return NFn


def check_places():
    """Phase of the regular step + K3 (concurrent): every place written once, and not read by
    anyone else in the phase. K6 (after it) reads only places written in the phase."""
    ok = True
    for even in (True, False):
        writer, readers = {}, {}
        for i in REGULAR:
            for p in regular_reads(i, even):
                readers.setdefault(p, set()).add(("cell", i))
            for p in regular_writes(i, even):
                ok &= p not in writer
                writer[p] = ("cell", i)
        for z in REGULAR:
            for q in range(27):
                k = sender_to_regular(z, q)
                if k is not None:
                    p = k3_place(k, z, q, even)
                    ok &= p not in writer
                    writer[p] = ("node", k)
        for p, w in writer.items():
            ok &= readers.get(p, {w}) <= {w}
        # K6 reads: written in this phase, by the regular cell that sends to the node
        for k, (y, first) in enumerate(NODES):
            for q in range(27):
                case = in_case(k, q)
                if case[0] == "regular":
                    p = k6_place(k, q, even)
                    ok &= writer.get(p) == ("cell", case[1])
        # regular reads of the next step find what their sender wrote in this phase
        for i in REGULAR:
            for q, p in enumerate(regular_reads(i, not even)):
                src = PREV[i][q]
                if FLAGS[src] != 0:
                    continue
                k = sender_to_regular(i, q)
                ok &= writer.get(p) == (("node", k) if k is not None else ("cell", src))
    return ok


def main():
    rng = random.Random(2027)
    F = [[0.0] * 27 for _ in range(N)]
    for i in A.FLUID:
        u = [0.03 * rng.uniform(-1, 1) for _ in range(3)]
        feq = S.equilibrium(1 + 0.01 * rng.uniform(-1, 1), u, float)
        F[i] = [v + 1e-4 * A.WQ[q] * rng.uniform(-1, 1) for q, v in enumerate(feq)]
    NF = [F[y][:] for y, _ in NODES]
    NF[SECOND] = [v * (1 + 1e-3 * rng.uniform(-1, 1)) for v in NF[SECOND]]
    for y in WALL_CELLS:
        F[y] = [0.0] * 27  # the wall-node cells hold no distributions of their own
    L = [row[:] for row in F]
    NFa = [row[:] for row in NF]

    ok = check_places()
    print(f"{len(NODES)} wall nodes in {len(WALL_CELLS)} cells; places of the regular step, K3 "
          f"and K6 (both parities): {'ok' if ok else 'FAIL'}")
    for t in range(A.STEPS):
        even = t % 2 == 0
        F, NF = step_two_buffers(F, NF)
        NFa = step_one_buffer(L, NFa, even)
        nxt = (t + 1) % 2 == 0
        same_cells = all([L[c][s] for c, s in regular_reads(i, nxt)] == F[i] for i in REGULAR)
        same_nodes = NFa == NF
        print(f"step {t + 1}: regular cells {'ok' if same_cells else 'FAIL'}, wall nodes "
              f"{'ok' if same_nodes else 'FAIL'} (one buffer == two buffers bit for bit)")
        ok &= same_cells and same_nodes
    print("ALL OK" if ok else "AA WALL CHECK FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
