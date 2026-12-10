"""Plots of the final decoder-layer sweep: one figure per swept variable (batch, seq, hidden, layers).
Each figure is a 2 x 2 grid, one row per GPU (H100, H200) and one column per metric (forward time in ms;
peak memory over forward + backward in MB), with one line per implementation and a shared title and
legend; the y axis is shared down each column, so the GPUs compare directly.

    python results/plotting.py [--root results/final_sweep] [--gpus h100 h200]
        -> <root>/plot_<sweep>.png

Reads <root>/<gpu>/sweep_<sweep>.jsonl as written by bench_layers.py. Rows with an "error" are left out
of the lines; out-of-memory points are named in the legend. Needs only matplotlib.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# fixed order and color per implementation, so each one looks the same in every panel
IMPLS = [("no_mhc", "no mHC", "#8a8a8a", "o"),
         ("manual", "manual PyTorch", "#f47230", "s"),
         ("triton", "unfused (TE)", "#257de0", "^"),
         ("triton_fused", "fused (ours)", "#6a4ce2", "v")]
SWEEPS = [("batch", "B", "batch size B", True),
          ("seq", "T", "sequence length T (tokens)", True),
          ("hidden", "C", "hidden size C", False),
          ("layers", "L", "layers L", False)]
BASE_KEYS = ("B", "T", "C", "n", "L")
METRICS = [("fwd_ms", "Forward time", "forward (ms)"),
           ("peak_mb", "Peak memory, forward + backward", "peak memory (MB)")]
GPU_NAMES = {"h100": "H100", "h200": "H200"}


def load(path):
    meta, rows = {}, []
    with open(path) as f:
        for line in f:
            if line.startswith("# {"):
                meta = json.loads(line[2:])
            elif line.startswith("{"):
                rows.append(json.loads(line))
    return meta, rows


def plot_sweep(root, gpus, name, key, xlabel, log2):
    data = {g: load(os.path.join(root, g, f"sweep_{name}.jsonl")) for g in gpus
            if os.path.exists(os.path.join(root, g, f"sweep_{name}.jsonl"))}
    if not data:
        return None
    meta = next(iter(data.values()))[0]
    base = dict(zip(BASE_KEYS, meta.get("args", {}).get("base", [])))
    fixed = ", ".join(f"{k}={v}" for k, v in base.items() if k != key)

    fig, axes = plt.subplots(len(data), len(METRICS), figsize=(11, 3.4 * len(data) + 0.8),
                             constrained_layout=True, squeeze=False, sharey="col")
    oom = {}  # impl -> {gpu: [x values that ran out of memory]}
    for row, (gpu, (_, rows)) in enumerate(data.items()):
        gname = GPU_NAMES.get(gpu, gpu)
        xs = sorted({r[key] for r in rows})
        for col, (metric, title, ylabel) in enumerate(METRICS):
            ax = axes[row][col]
            for impl, _, color, marker in IMPLS:
                pts = sorted((r[key], r[metric]) for r in rows
                             if r["impl"] == impl and not r.get("error") and r.get(metric) is not None)
                if pts:
                    ax.plot(*zip(*pts), color=color, marker=marker, markersize=6, linewidth=2)
                bad = sorted(r[key] for r in rows if r["impl"] == impl and r.get("error") == "OOM")
                if bad:
                    oom.setdefault(impl, {})[gname] = bad
            if log2:
                ax.set_xscale("log", base=2)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(x) for x in xs])
            ax.minorticks_off()
            ax.set_ylim(bottom=0)
            ax.grid(True, color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"{gname}: {title}")
            ax.set_ylabel(ylabel)
            if row == len(data) - 1:
                ax.set_xlabel(xlabel)

    handles, labels = [], []
    for impl, label, color, marker in IMPLS:
        if impl in oom:  # say why the line stops
            label += " (out of memory: " + "; ".join(
                f"{g} at {key}={', '.join(map(str, v))}" for g, v in oom[impl].items()) + ")"
        handles.append(Line2D([], [], color=color, marker=marker, markersize=6, linewidth=2))
        labels.append(label)
    fig.suptitle(f"mHC decoder layer: varying {xlabel} ({fixed})")
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
    out = os.path.join(root, f"plot_{name}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join(here, "final_sweep"))
    p.add_argument("--gpus", nargs="+", default=["h100", "h200"])
    args = p.parse_args()
    for name, key, xlabel, log2 in SWEEPS:
        out = plot_sweep(args.root, args.gpus, name, key, xlabel, log2)
        if out:
            print(out)


if __name__ == "__main__":
    main()
