"""Summarise the raw CSV page of Nsight Compute for the kernels of this crate.

Usage: python ncu_summary.py <ncu-output> [label]

The input is what `ncu --csv --page raw --metrics <list>` prints (lines before the CSV header
are skipped). Prints one Markdown row per profiled kernel: time, registers, occupancy,
instructions, threads per instruction, cycles per issued instruction, the five largest stall
reasons and the "no instruction" stall, DRAM traffic. Only the standard library; no timing
is done here, the numbers are those the profiler measured.
"""

import csv
import re
import sys

STALL = re.compile(r"smsp__average_warps_issue_stalled_(.*)_per_issue_active\.ratio")


def num(s):
    s = s.replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def short_name(name):
    m = re.search(r"(\w+_kernel)(<[^>]*>)?", name)
    if not m:
        return name
    base = m.group(1)
    args = m.group(2) or ""
    args = re.sub(r"lbm::Storage(\w+)", r"\1", args).replace(" ", "")
    return base + args


def main():
    path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith('"ID"'))
    rows = list(csv.reader(lines[start:]))
    hdr, units, data = rows[0], rows[1], rows[2:]
    col = {h: i for i, h in enumerate(hdr)}

    def get(r, metric):
        i = col.get(metric)
        return num(r[i]) if i is not None and i < len(r) else None

    for r in data:
        if len(r) < len(hdr) // 2:
            continue
        name = short_name(r[col["Kernel Name"]])
        t = get(r, "gpu__time_duration.sum")
        t_unit = units[col["gpu__time_duration.sum"]]
        scale = {"ns": 1e-6, "usecond": 1e-3, "us": 1e-3, "msecond": 1.0, "ms": 1.0}.get(
            t_unit, 1e-6
        )
        stalls = []
        for h, i in col.items():
            m = STALL.fullmatch(h)
            if m and num(r[i]) is not None:
                stalls.append((num(r[i]), m.group(1)))
        stalls.sort(reverse=True)
        no_inst = next((v for v, k in stalls if k == "no_instruction"), None)
        top = ", ".join(f"{k} {v:.1f}" for v, k in stalls[:5])
        rd = get(r, "dram__bytes_read.sum")
        wr = get(r, "dram__bytes_write.sum")
        rd_unit = units[col.get("dram__bytes_read.sum", 0)]
        to_mb = {"byte": 1e-6, "Kbyte": 1e-3, "Mbyte": 1.0, "Gbyte": 1e3}.get(rd_unit, 1e-6)
        wr_unit = units[col.get("dram__bytes_write.sum", 0)]
        to_mb_w = {"byte": 1e-6, "Kbyte": 1e-3, "Mbyte": 1.0, "Gbyte": 1e3}.get(wr_unit, 1e-6)

        def f(v, fmt):
            return "?" if v is None else format(v, fmt)

        print(
            f"| {label} | `{name}` | {f(t * scale if t is not None else None, '.3f')} | "
            f"{f(get(r, 'launch__registers_per_thread'), '.0f')} | "
            f"{f(get(r, 'sm__maximum_warps_per_active_cycle_pct'), '.0f')} / "
            f"{f(get(r, 'sm__warps_active.avg.pct_of_peak_sustained_active'), '.0f')} | "
            f"{f((get(r, 'smsp__inst_executed.sum') or 0) / 1e6, '.1f')} | "
            f"{f(get(r, 'smsp__thread_inst_executed_per_inst_executed.ratio'), '.1f')} | "
            f"{f(get(r, 'smsp__average_warp_latency_per_inst_issued.ratio'), '.1f')} | "
            f"{f(get(r, 'smsp__issue_active.avg.pct_of_peak_sustained_active'), '.0f')} | "
            f"{f(get(r, 'sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active'), '.0f')} | "
            f"{f(no_inst, '.2f')} | {top} | "
            f"{f(rd * to_mb if rd is not None else None, '.0f')} / "
            f"{f(wr * to_mb_w if wr is not None else None, '.0f')} |"
        )


if __name__ == "__main__":
    main()
