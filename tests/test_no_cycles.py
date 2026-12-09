"""A forward whose output is dropped without backward must free its memory at once (no reference
cycles through the autograd graph), for every implementation.

    scripts/gpu.sh python tests/test_no_cycles.py
"""
import gc
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layers import IMPLEMENTATIONS, build_stack, get_layer_class  # noqa: E402
from layers.common import LayerConfig, make_canonical_layer, to_layout  # noqa: E402


def main():
    gc.disable()
    cfg = LayerConfig(hidden_dim=256, n_channels=4, head_dim=64)
    canons = [make_canonical_layer(cfg, seed=i, device="cuda", dtype=torch.float32, realistic=False) for i in range(2)]
    x = torch.randn(2, 128, cfg.n_channels, cfg.hidden_dim, device="cuda", dtype=torch.bfloat16)
    failed = []
    for name in IMPLEMENTATIONS:
        try:
            cls = get_layer_class(name)
        except Exception as e:  # backend not installed (as in tests/test_layers.py)
            print(f"[skip] {name}: {type(e).__name__}: {e}")
            continue
        if cls.supports_n not in (None,) and 4 not in cls.supports_n:
            continue
        stack = build_stack(name, cfg, canons)
        xin = to_layout(x, stack.layout).requires_grad_(True)
        stack(xin)  # warm-up / compile
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        for _ in range(5):
            stack(xin)  # output dropped: graph must be freed by reference counting
        torch.cuda.synchronize()
        leaked = (torch.cuda.memory_allocated() - base) / 2**20
        status = "ok" if leaked < 1 else "LEAK"
        print(f"[{status}] {name:13s} memory held after 5 dropped forwards: {leaked:.1f} MB")
        if leaked >= 1:
            failed.append(name)
        del stack, xin
        gc.collect()
        torch.cuda.empty_cache()
    gc.enable()
    if failed:
        sys.exit(f"reference cycles in: {failed}")
    print("NO CYCLES")


if __name__ == "__main__":
    main()
