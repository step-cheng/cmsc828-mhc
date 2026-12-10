"""Plots of the final decoder-layer sweep: one figure per swept variable (batch, seq, hidden, layers),
each with two panels, forward time (ms) and peak memory (MB, forward + backward), one line per
implementation.

    python results/plotting.py [results/final_sweep/h200]   -> <dir>/plot_<sweep>.png

Reads <dir>/sweep_<sweep>.jsonl as written by bench_layers.py (rows with an "error" are left out of
the lines; out-of-memory points are named in the legend). Needs only matplotlib.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# fixed order and color per implementation, so each one looks the same in every figure
IMPLS = [("no_mhc", "no mHC", "#8a8a8a", "o", "-"),
         ("manual", "manual PyTorch", "#f47230", "s", "-"),
         ("triton", "unfused (TE)", "#257de0", "^", "-"),
         ("triton_fused", "fused (ours)", "#6a4ce2", "v", "-")]
SWEEPS = [("batch", "B", "batch size B", True),
          ("seq", "T", "sequence length T (tokens)", True),
          ("hidden", "C", "hidden size C", False),
          ("layers", "L", "layers L", False)]
BASE_KEYS = ("B", "T", "C", "n", "L")
PANELS = [("fwd_ms", "forward (ms)", "Forward time"),
          ("peak_mb", "peak memory (MB)", "Peak memory, forward + backward")]


def load(path):
    meta, rows = {}, []
    with open(path) as f:
        for line in f:
            if line.startswith("# {"):
                meta = json.loads(line[2:])
            elif line.startswith("{"):
                rows.append(json.loads(line))
    return meta, rows


def plot_sweep(d, name, key, xlabel, log2):
    meta, rows = load(os.path.join(d, f"sweep_{name}.jsonl"))
    base = dict(zip(BASE_KEYS, meta.get("args", {}).get("base", [])))
    fixed = ", ".join(f"{k}={v}" for k, v in base.items() if k != key)
    gpu = meta.get("gpu", os.path.basename(d.rstrip("/")))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    xs_all = sorted({r[key] for r in rows})
    for ax, (metric, ylabel, title) in zip(axes, PANELS):
        ax.set_title(title)
        for impl, label, color, marker, ls in IMPLS:
            pts = sorted((r[key], r[metric]) for r in rows
                         if r["impl"] == impl and not r.get("error") and r.get(metric) is not None)
            oom = sorted(r[key] for r in rows if r["impl"] == impl and r.get("error") == "OOM")
            if oom:  # say why the line stops
                label = f"{label} (out of memory at {key}={', '.join(map(str, oom))})"
            if pts:
                ax.plot(*zip(*pts), color=color, marker=marker, markersize=6, linewidth=2, linestyle=ls, label=label)
        if log2:
            ax.set_xscale("log", base=2)
        ax.set_xticks(xs_all)
        ax.set_xticklabels([str(x) for x in xs_all])
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"mHC decoder layer on {gpu}: varying {xlabel} ({fixed})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
    out = os.path.join(d, f"plot_{name}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("dir", nargs="?", default=os.path.join(here, "final_sweep", "h200"))
    args = p.parse_args()
    for name, key, xlabel, log2 in SWEEPS:
        if os.path.exists(os.path.join(args.dir, f"sweep_{name}.jsonl")):
            print(plot_sweep(args.dir, name, key, xlabel, log2))


if __name__ == "__main__":
    main()
