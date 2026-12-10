"""Static size of the GPU kernels in the built library: per kernel the registers, the stack
frame (bytes per thread; register spills land there), the SASS instruction count, calls,
branches and local-memory loads and stores (spill traffic). Used to compare kernel variants
(docs/reports/kernel_bench.md section 10).

    python crates/lbm-kernels/devtools/sass_stats.py <lbm_kernels_gpu.lib> [name filter]

Needs cuobjdump (CUDA Toolkit) on PATH. Standard library only.
"""

import re
import subprocess
import sys


def demangle_short(name):
    """A readable short form of a mangled kernel name: the kernel and its template arguments."""
    m = re.search(r"(\d+)([a-z_]+kernel)I(.*?)EEv", name)
    if not m:
        plain = re.search(r"\d+([a-z_]+_kernel)E", name)
        return plain.group(1) if plain else name
    kernel = m.group(2)
    args = m.group(3)
    parts = re.findall(r"Li(-?\d+)E|N3lbm(\d+)(\w+?)E|IN3lbm(\d+)(\w+?)E", args)
    out = []
    for lit, _, _, _, _ in parts:
        if lit:
            out.append(lit)
    storage = re.findall(r"Storage(Fp64|Fx64)", args)
    return f"{kernel}<{','.join(storage + out)}>"


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace").stdout


def main():
    lib = sys.argv[1]
    filt = sys.argv[2] if len(sys.argv) > 2 else ""
    regs = {}
    stack = {}
    lines = run(["cuobjdump", "-res-usage", lib]).splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"\s*Function (\S+):", line)
        if m and i + 1 < len(lines):
            r = re.search(r"REG:(\d+)", lines[i + 1])
            if r:
                regs[m.group(1)] = int(r.group(1))
            st = re.search(r"STACK:(\d+)", lines[i + 1])
            if st:
                stack[m.group(1)] = int(st.group(1))
    sass = run(["cuobjdump", "-sass", lib]).splitlines()
    stats = {}
    current = None
    for line in sass:
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            current = m.group(1)
            stats[current] = {"ins": 0, "call": 0, "bra": 0, "ldl": 0, "stl": 0}
            continue
        if current is None:
            continue
        m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(.*?);", line)
        if not m:
            continue
        text = re.sub(r"^@!?U?P[T0-9]+\s+", "", m.group(1).strip())
        op = text.split()[0].split(".")[0]
        s = stats[current]
        s["ins"] += 1
        if op == "CALL":
            s["call"] += 1
        elif op == "BRA":
            s["bra"] += 1
        elif op == "LDL":
            s["ldl"] += 1
        elif op == "STL":
            s["stl"] += 1
    print("| kernel | registers | stack bytes | SASS instructions | calls | branches | LDL / STL |")
    print("|---|---|---|---|---|---|---|")
    for name in sorted(stats, key=lambda n: demangle_short(n)):
        short = demangle_short(name)
        if filt and filt not in name and filt not in short:
            continue
        s = stats[name]
        print(
            f"| `{short}` | {regs.get(name, '?')} | {stack.get(name, '?')} | {s['ins']} | "
            f"{s['call']} | {s['bra']} | {s['ldl']} / {s['stl']} |"
        )


if __name__ == "__main__":
    main()
