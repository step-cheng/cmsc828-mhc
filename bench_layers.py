"""
Decoder-layer benchmark of the mHC implementations in layers/ (forward and forward + backward).

Every implementation gets the same weights (layers.common.make_canonical_layer) and the same input
in its native layout. Attention / MLP / norms are the shared modules for all non-fused layers.

Measured per (config, implementation):
  fwd_ms      training-mode forward (autograd graph built), median of triton.testing.do_bench
  fwdbwd_ms   forward + backward with a fixed output gradient (bwd_ms = fwdbwd_ms - fwd_ms)
  act_mb      memory still allocated after the forward (activations saved for backward)
  peak_mb     peak memory above the inputs / weights during forward + backward
  kernels     GPU kernels launched by one forward + backward (torch.profiler), with --kernels
  first_call_s  wall time of the first forward + backward: Triton JIT compilation + autotuning (TE's
              kernels and our post_proj autotune per new shape), excluded from the timings above
  wall_s      wall time for the whole implementation (first call, timing, memory, kernel count)

Sweeps vary one factor at a time around the base config (--base B T C n L):
    python bench_layers.py --sweep batch seq hidden n layers --out results/h200.jsonl
Override a sweep's values with --values, e.g. --values batch=1,2,4 hidden=1024,2560. With --resume, rows
already in --out (same config and implementation) are skipped, so a preempted job can be re-run.
"""
import argparse
import json
import os
import sys
import time

import torch
import triton

from layers import (IMPLEMENTATIONS, LayerConfig, build_stack, get_layer_class, make_canonical_layer,
                    to_layout)

SWEEPS = {
    "batch": ("B", [1, 2, 4, 8, 16]),
    "seq": ("T", [512, 1024, 2048, 4096, 8192]),
    "hidden": ("C", [512, 1024, 2048, 4096]),
    "layers": ("L", [1, 5]),
}


def bench(fn, args, grad_to_none=None):
    return triton.testing.do_bench(fn, warmup=args.warmup, rep=args.rep, grad_to_none=grad_to_none,
                                   return_mode="median")


def count_kernels(step):
    from torch.profiler import ProfilerActivity, profile

    step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.device_type.name == "CUDA")


def run_impl(name, cfg, canons, x, gy, args):
    cls = get_layer_class(name)
    if cls.supports_n is not None and cfg.n_channels not in cls.supports_n:
        return {"skipped": f"n={cfg.n_channels} not supported"}
    stack = build_stack(name, cfg, canons)
    if name == "no_mhc":  # plain residual, one stream of width C
        xin = x[:, :, 0].contiguous().requires_grad_(True)
        g = gy[:, :, 0].contiguous()
    else:
        xin = to_layout(x, stack.layout).requires_grad_(True)
        g = to_layout(gy, stack.layout)
    params = [p for p in stack.parameters()]

    def fwd():
        return stack(xin)

    def step():
        stack(xin).backward(g)

    rec = {}
    t0 = time.time()
    step()  # compile / autotune
    torch.cuda.synchronize()
    rec["first_call_s"] = round(time.time() - t0, 2)
    rec["fwd_ms"] = bench(fwd, args)
    rec["fwdbwd_ms"] = bench(step, args, grad_to_none=[xin] + params)
    rec["bwd_ms"] = rec["fwdbwd_ms"] - rec["fwd_ms"]

    for p in [xin] + params:
        p.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    y = stack(xin)
    torch.cuda.synchronize()
    rec["act_mb"] = (torch.cuda.memory_allocated() - base - y.numel() * y.element_size()) / 2**20
    y.backward(g)
    torch.cuda.synchronize()
    rec["peak_mb"] = (torch.cuda.max_memory_allocated() - base) / 2**20
    del y
    if args.kernels:
        rec["kernels"] = count_kernels(step)
    del stack, xin, g, params
    torch.cuda.empty_cache()
    return rec


def run_config(B, T, C, n, L, impls, args, out, done=frozenset()):
    impls = [i for i in impls if (B, T, C, n, L, i) not in done]
    if not impls:
        return
    cfg = LayerConfig(C, n, head_dim=args.head_dim, ffn_mult=args.ffn_mult)
    canons = [make_canonical_layer(cfg, seed=i) for i in range(L)]
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(B, T, n, C, device="cuda", generator=gen).to(torch.bfloat16)
    gy = torch.randn(B, T, n, C, device="cuda", generator=gen).to(torch.bfloat16)
    for name in impls:
        row = {"B": B, "T": T, "C": C, "n": n, "L": L, "impl": name}
        t0 = time.time()
        try:
            row.update(run_impl(name, cfg, canons, x, gy, args))
        except torch.OutOfMemoryError:
            row["error"] = "OOM"
        except Exception as e:  # keep going: one broken implementation must not hide the others
            row["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
        torch.cuda.empty_cache()
        row["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True)
        if out:
            out.write(json.dumps(row) + "\n")
            out.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impls", nargs="+", default=["no_mhc"] + IMPLEMENTATIONS)
    p.add_argument("--base", nargs=5, type=int, default=[4, 2048, 1024, 4, 1], metavar=("B", "T", "C", "n", "L"))
    p.add_argument("--sweep", nargs="*", default=["base"], choices=["base"] + list(SWEEPS))
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--ffn-mult", type=int, default=4)
    p.add_argument("--warmup", type=int, default=25, help="ms")
    p.add_argument("--rep", type=int, default=200, help="ms")
    p.add_argument("--kernels", action="store_true", help="count GPU kernels per fwd+bwd with torch.profiler")
    p.add_argument("--out", default=None, help="append JSON lines here")
    p.add_argument("--values", nargs="*", default=[], metavar="SWEEP=V1,V2",
                   help="override a sweep's values, e.g. batch=1,2,4,8,16")
    p.add_argument("--resume", action="store_true", help="skip (config, impl) rows already in --out")
    args = p.parse_args()

    assert torch.cuda.is_available()
    for v in args.values:
        name, vals = v.split("=")
        SWEEPS[name] = (SWEEPS[name][0], [int(x) for x in vals.split(",")])
    done = set()
    if args.resume and args.out and os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                if line.startswith("{"):
                    r = json.loads(line)
                    if "error" not in r or r["error"] == "OOM":
                        done.add((r["B"], r["T"], r["C"], r["n"], r["L"], r["impl"]))
    from layers.kernels import mhc_fused_triton as _K
    meta = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "triton": triton.__version__,
            "args": vars(args), "sweeps": {k: v for k, v in SWEEPS.items()},
            "tuned_configs": os.environ.get("MHC_TUNED_CONFIGS"), "tuned": _K.TUNED,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "resumed_rows": len(done)}
    print("#", json.dumps(meta), flush=True)
    out = None
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        out = open(args.out, "a")
        out.write("# " + json.dumps(meta) + "\n")

    base = dict(zip("BTCnL", args.base))
    configs = []
    for sweep in args.sweep:
        if sweep == "base":
            configs.append(dict(base))
            continue
        key, values = SWEEPS[sweep]
        configs += [{**base, key: v} for v in values]
    seen = set()
    for c in configs:
        k = tuple(c[x] for x in "BTCnL")
        if k in seen:
            continue
        seen.add(k)
        run_config(*k, args.impls, args, out, done)


if __name__ == "__main__":
    sys.exit(main())
