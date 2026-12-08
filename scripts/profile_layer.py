"""Per-kernel GPU time of one forward and one backward of a layer (torch.profiler).

    python scripts/profile_layer.py --impls triton triton_fused [--base B T C n L]
"""
import argparse
import os
import sys
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from layers import LayerConfig, build_stack, make_canonical_layer, to_layout  # noqa: E402


def kernel_times(fn, iters=5):
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    agg = defaultdict(lambda: [0, 0.0])
    for e in prof.events():
        if e.device_type.name == "CUDA":
            agg[e.name][0] += 1
            agg[e.name][1] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
    return {k: (c // iters, t / iters) for k, (c, t) in agg.items()}


def show(title, kt, top):
    total = sum(t for _, t in kt.values())
    print(f"\n== {title}: {sum(c for c, _ in kt.values())} kernels, {total / 1e3:.3f} ms GPU time")
    for name, (c, t) in sorted(kt.items(), key=lambda kv: -kv[1][1])[:top]:
        print(f"  {t:9.1f} us  x{c:<3d} {name[:110]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impls", nargs="+", default=["triton", "triton_fused"])
    p.add_argument("--base", nargs=5, type=int, default=[4, 2048, 1024, 4, 1])
    p.add_argument("--top", type=int, default=25)
    args = p.parse_args()
    B, T, C, n, L = args.base
    cfg = LayerConfig(C, n)
    canons = [make_canonical_layer(cfg, seed=i) for i in range(L)]
    x = torch.randn(B, T, n, C, device="cuda").to(torch.bfloat16)
    gy = torch.randn_like(x)
    for name in args.impls:
        stack = build_stack(name, cfg, canons)
        xin = to_layout(x, stack.layout).requires_grad_(True)
        g = to_layout(gy, stack.layout)
        show(f"{name} forward", kernel_times(lambda: stack(xin)), args.top)
        holder = {}

        def fwd_bwd():
            stack(xin).backward(g)

        show(f"{name} forward+backward", kernel_times(fwd_bwd), args.top)


if __name__ == "__main__":
    main()
