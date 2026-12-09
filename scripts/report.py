"""Markdown tables from bench_layers.py JSON lines.

    python scripts/report.py results/h200.jsonl [--base 4 2048 1024 4 1] > results/h200.md

For every sweep (one factor varied around the base config) prints forward, backward and
forward+backward time per implementation, the mHC overhead (time above no_mhc), the speed-up of
the fused layer over the kernel baselines, and memory.
"""
import argparse
import json
from collections import defaultdict

ORDER = ["no_mhc", "manual", "nvidiaref", "tilelangref", "triton", "tilelang", "triton_fused_v1", "triton_fused"]
FACTORS = [("B", "batch"), ("T", "seq len"), ("C", "hidden"), ("n", "streams n"), ("L", "layers")]


def load(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(json.loads(line))
    latest = {}
    for r in rows:  # keep the last measurement of each (config, impl)
        latest[(r["B"], r["T"], r["C"], r["n"], r["L"], r["impl"])] = r
    return list(latest.values())


def fmt(v, digits=2):
    if v is None:
        return "–"
    return str(v) if isinstance(v, int) else f"{v:.{digits}f}"


def table(rows, base, factor, metric, title):
    key = dict(zip("BTCnL", base))
    others = [k for k in "BTCnL" if k != factor]
    sel = [r for r in rows if all(r[k] == key[k] for k in others)]
    values = sorted({r[factor] for r in sel})
    impls = [i for i in ORDER if any(r["impl"] == i for r in sel)]
    by = {(r[factor], r["impl"]): r for r in sel}
    out = [f"\n**{title}**\n", "| " + factor + " | " + " | ".join(impls) + " |",
           "|---" * (len(impls) + 1) + "|"]
    for v in values:
        cells = []
        for i in impls:
            r = by.get((v, i))
            if r is None or "error" in r or "skipped" in r:
                cells.append("n/a" if r is None or "skipped" in r else "err")
            else:
                cells.append(fmt(metric(r, by, v)))
        out.append(f"| {v} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def ms(field):
    return lambda r, by, v: r.get(field)


def overhead(field):
    def f(r, by, v):
        base = by.get((v, "no_mhc"))
        return None if base is None or field not in base else r[field] - base[field]
    return f


def speedup_vs(ref, field):
    def f(r, by, v):
        b = by.get((v, ref))
        return None if b is None or field not in b or field not in r else b[field] / r[field]
    return f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jsonl")
    p.add_argument("--base", nargs=5, type=int, default=[4, 2048, 1024, 4, 1])
    args = p.parse_args()
    rows = load(args.jsonl)
    for factor, name in FACTORS:
        if len({r[factor] for r in rows}) < 2:
            continue
        print(f"\n### Varying {name} ({factor}); others at base {dict(zip('BTCnL', args.base))}")
        print(table(rows, args.base, factor, ms("fwdbwd_ms"), "forward + backward (ms)"))
        print(table(rows, args.base, factor, ms("fwd_ms"), "forward (ms)"))
        print(table(rows, args.base, factor, ms("bwd_ms"), "backward (ms)"))
        print(table(rows, args.base, factor, overhead("fwdbwd_ms"), "mHC overhead: forward + backward above no_mhc (ms)"))
        print(table(rows, args.base, factor, speedup_vs("triton", "fwdbwd_ms"),
                    "speed-up over TE kernels (triton), forward + backward (x)"))
        print(table(rows, args.base, factor, ms("peak_mb"), "peak memory, forward + backward (MB)"))
        print(table(rows, args.base, factor, ms("act_mb"), "activations saved for backward (MB)"))
        if any("kernels" in r for r in rows):
            print(table(rows, args.base, factor, lambda r, by, v: r.get("kernels"), "GPU kernels per forward + backward"))


if __name__ == "__main__":
    main()
