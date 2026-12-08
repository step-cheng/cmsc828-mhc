"""Which projection tiles compile (shared memory) and how fast they are, across n and C.

    scripts/gpu.sh python scripts/check_proj_configs.py
"""
import itertools
import os
import sys

import torch
from triton.testing import do_bench

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layers.kernels import mhc_fused_triton as K  # noqa: E402


def main():
    dev = "cuda"
    M = 8192
    ns = [int(a) for a in sys.argv[1:]] or [2, 4, 8, 16]
    for n, C in itertools.product(ns, (128, 256, 1024, 4096)):
        if n * C > 32768:
            continue
        x3 = torch.randn(M, n, C, device=dev, dtype=torch.bfloat16)
        phi = torch.randn(K.mix_count(n), n * C, device=dev) * 0.02
        res = []
        for BM, BK, nw, bf in itertools.product((32, 64), (64, 128, 256), (4, 8), (True, False)):
            if (n * C) % BK:
                continue
            cfg = dict(BM=BM, BK=BK, num_warps=nw, BF16X2=bf)
            tag = "bf16x2" if bf else "tf32"
            try:
                K.mhc_proj(x3, phi, cfg)
                torch.cuda.synchronize()
                ms = do_bench(lambda: K.mhc_proj(x3, phi, cfg))
                res.append((ms * 1e3, f"{tag} BM={BM} BK={BK} w{nw}"))
            except Exception as e:  # noqa: BLE001
                res.append((float("inf"), f"{tag} BM={BM} BK={BK} w{nw}: {type(e).__name__}"))
        res.sort()
        ok = [r for r in res if r[0] != float("inf")]
        bad = [r[1] for r in res if r[0] == float("inf")]
        gbs = M * n * C * 2 / (ok[0][0] * 1e-6) / 1e9 if ok else 0
        print(f"n={n:2d} C={C:5d}  best " + "  ".join(f"{t:6.1f}us {c}" for t, c in ok[:3]) + f"  ({gbs:.0f} GB/s)")
        if bad:
            print("      fail: " + "; ".join(bad))
        default = K._cfg("proj", n, C, None)
        print(f"      default {default}")


if __name__ == "__main__":
    main()
