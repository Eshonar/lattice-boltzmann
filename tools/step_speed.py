#!/usr/bin/env python3
"""Speed of a compressible run on the AMR pool, read from its log.

usage: python tools/step_speed.py <log> [<log> ...]

Every regrid prints the seconds per level-0 step since the one before it ("step times") and the
patches of every level ("regrid ... after step"). This tool multiplies the cells of every level
by its steps per level-0 step (2^level), divides by the seconds, and prints one row per regrid.
The last row is over all steps but those of the first regrid, which carry the warm-up.

Only the Python standard library is used.
"""

import re
import sys

CELLS_PER_PATCH = 64
TIMES = re.compile(r"^step times \(s per level-0 step over (\d+) steps.*?\): ([0-9.]+) in all")
REGRID = re.compile(r"^regrid \d+ after step (\d+): real patches per level \[([0-9, ]+)\].*?cells (\d+) -> (\d+)")
KEEP = ("compressible case", "arithmetic:", "memory held after the start", "start (amr_pool.md")


def updates(patches):
    """Cell updates of one level-0 step."""
    return sum(n * CELLS_PER_PATCH * 2**level for level, n in enumerate(patches))


def rows(lines):
    """(last step, steps, seconds per step, cells, updates per step or None) of every regrid."""
    mesh, timed = None, None
    for line in lines:
        if m := TIMES.match(line):
            timed = (int(m[1]), float(m[2]))
        elif m := REGRID.match(line):
            patches = [int(n) for n in m[2].split(",")]
            before, after = int(m[3]), int(m[4])
            # the steps ran on the mesh from before this regrid
            ran = mesh if mesh is not None else (patches if before == after else None)
            if timed is not None:
                yield int(m[1]), timed[0], timed[1], before, updates(ran) if ran else None
            mesh, timed = patches, None


def report(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    print(f"== {path}")
    for line in lines:
        if line.startswith(KEEP):
            print(line[:260])
    print(f"{'step':>7} {'s/step':>9} {'cells':>13} {'updates/step':>14} {'M updates/s':>12}")
    total_steps, total_s, total_u, first = 0, 0.0, 0, True
    for step, steps, seconds, cells, u in rows(lines):
        speed = f"{u / seconds / 1e6:12.2f}" if u and seconds > 0 else f"{'-':>12}"
        print(f"{step:7d} {seconds:9.3f} {cells:13d} {u if u else '-':>14} {speed}")
        if u and not first:
            total_steps, total_s, total_u = total_steps + steps, total_s + steps * seconds, total_u + steps * u
        first = False
    if total_s > 0:
        print(
            f"all but the first regrid's steps: {total_steps} steps, {total_s / total_steps:.3f} s per level-0 step, "
            f"{total_u / total_s / 1e6:.2f} M cell updates/s"
        )
    else:
        print("not enough steps yet: at least two regrids are needed")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        report(p)
