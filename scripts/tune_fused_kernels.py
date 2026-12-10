"""Time every fused Triton kernel over a grid of block sizes; report us and effective GB/s
(minimum bytes the kernel must move / time).

    python scripts/tune_fused_kernels.py --M 8192 --n 4 --C 1024 [--kernels pre_fwd post_fwd ...]
"""
import argparse
import json
import itertools
import os
import sys
import time

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from layers.common import LayerConfig, make_canonical_mhc  # noqa: E402
from layers.kernels import mhc_fused_triton as K  # noqa: E402

EPS = torch.finfo(torch.float32).eps


def timed(fn):
    return triton.testing.do_bench(fn, warmup=10, rep=50, return_mode="median") * 1e3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--M", type=int, default=8192)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--C", type=int, default=1024)
    p.add_argument("--kernels", nargs="+",
                   default=["proj", "pre_fwd", "post_fwd", "post_bwd_gf", "pre_bwd_reduce", "pre_bwd_dx"])
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--json", default=None,
                   help="write each kernel's default / best time, best config (BC as elements per token row, "
                        "n*BC, so it carries over to other C) and the tuning wall time here; usable as "
                        "MHC_TUNED_CONFIGS for the layer")
    p.add_argument("--min-gain", type=float, default=0.02,
                   help="with --json: keep the default config unless the best one is this much faster")
    args = p.parse_args()
    t_start = time.time()
    M, n, C = args.M, args.n, args.C
    Kd = n * C
    bf = torch.bfloat16
    dev = "cuda"
    torch.manual_seed(0)
    mhc = make_canonical_mhc(LayerConfig(C, n), device=dev, realistic=False)
    phi, alpha, beta = mhc["phi"], mhc["alpha"], mhc["beta"]
    x3 = torch.randn(M, n, C, device=dev).to(bf)
    f2 = torch.randn(M, C, device=dev).to(bf)
    go3 = torch.randn(M, n, C, device=dev).to(bf)
    gu2 = torch.randn(M, C, device=dev).to(bf)
    w = torch.ones(C, device=dev, dtype=bf)
    # the backward's inputs come from the layer's (2-kernel) forward
    part = K.mhc_post_proj(None, x3, None, None, K.phi_split(phi, n))[1]
    u, H, sq, pre, post, R, s = K.mhc_pre_part(x3, part, alpha, beta, w, 20, EPS, 1e-6)
    MB = 2**20
    xb, cb = M * Kd * 2, M * C * 2  # bytes of one residual / one hidden tensor

    def bc_values(elems_list):
        return sorted({K._block_c(C, n, e) for e in elems_list if K._block_c(C, n, e) <= C})

    if "proj" in args.kernels:
        H64 = x3.double().view(M, Kd) @ phi.double().T
        for label, bf in (("tf32", False), ("bf16x2", True)):
            Hx, _ = K.mhc_proj(x3, phi, dict(BF16X2=bf))
            err = ((Hx[:, :phi.shape[0]].double() - H64).norm() / H64.norm()).item()
            print(f"# projection {label}: rel. error vs fp64 {err:.2e}")
    spaces = {
        "proj": (lambda c: K.mhc_proj(x3, phi, c), xb,
                 dict(BM=[16, 32, 64, 128], BK=[64, 128, 256], num_warps=[4, 8], BF16X2=[True, False])),
        "post_fwd_nonext": (lambda c: K.mhc_post_fwd(f2, x3, post, R, None, c), 2 * xb + cb,
                            dict(BM=[4, 8, 16, 32], BC=bc_values([256, 512, 1024]), num_warps=[2, 4, 8])),
        "post_fwd_fused_proj": (lambda c: K.mhc_post_fwd(f2, x3, post, R, phi, c), 2 * xb + cb,
                                dict(BM=[16, 32, 64], BC=bc_values([64, 128, 256]), num_warps=[2, 4, 8],
                                     FUSE_PROJ=[True], BF16X2=[True, False])),
        "pre_fwd": (lambda c: K.mhc_pre_fwd(x3, H, sq, alpha, beta, w, 20, EPS, 1e-6, c), xb + 3 * cb,
                    dict(BM=[2, 4, 8, 16, 32], BC=bc_values([256, 512, 1024, 2048]), num_warps=[2, 4, 8])),
        "post_fwd": (lambda c: K.mhc_post_fwd(f2, x3, post, R, phi, c), 2 * xb + cb,
                     dict(BM=[16, 32, 64, 128], BC=bc_values([64, 128, 256]), num_warps=[4, 8])),
        "post_bwd_gf": (lambda c: K.mhc_post_bwd_gf(go3, post, c), xb + cb,
                        dict(BM=[4, 8, 16, 32], BC=bc_values([256, 512, 1024]), num_warps=[2, 4, 8])),
        "pre_bwd_reduce": (lambda c: K.mhc_pre_bwd(x3, go3, f2, gu2, w, phi, alpha, beta, H, sq, pre, R, s, 20, EPS,
                                                   post, cfg_reduce=c), None,
                           dict(BM=[2, 4, 8, 16, 32], BC=bc_values([256, 512, 1024]), num_warps=[2, 4, 8])),
        "pre_bwd_dx": (lambda c: K.mhc_pre_bwd(x3, go3, f2, gu2, w, phi, alpha, beta, H, sq, pre, R, s, 20, EPS,
                                               post, cfg_dx=c), None,
                       dict(BM=[16, 32, 64], BC=bc_values([64, 128, 256]), num_warps=[2, 4, 8])),
    }
    # the two backward kernels run together; time the whole backward for each, with the other at default
    bwd_bytes = (2 * xb + 2 * cb) + (2 * xb + cb + xb + cb)
    print(f"# {torch.cuda.get_device_name()}  M={M} n={n} C={C}  x={xb / MB:.0f} MB  hidden={cb / MB:.0f} MB")
    summary = {"gpu": torch.cuda.get_device_name(), "M": M, "n": n, "C": C, "kernels": {}}
    for name in args.kernels:
        t_kernel = time.time()
        fn, nbytes, space = spaces[name]
        nbytes = nbytes or bwd_bytes
        keys = list(space)
        results = []
        for vals in itertools.product(*(space[k] for k in keys)):
            cfg = dict(zip(keys, vals))
            try:
                fn(cfg)
                torch.cuda.synchronize()
                us = timed(lambda: fn(cfg))
            except Exception as e:  # invalid combination (resources, shapes)
                print(f"  {name} {cfg}: {type(e).__name__}: {str(e).splitlines()[0][:100]}")
                continue
            results.append((us, cfg))
        results.sort(key=lambda r: r[0])
        default_us = timed(lambda: fn(None))
        print(f"\n== {name}: default {default_us:.1f} us ({nbytes / default_us / 1e3:.0f} GB/s)")
        for us, cfg in results[:args.top]:
            print(f"  {us:8.1f} us  {nbytes / us / 1e3:6.0f} GB/s  {cfg}")
        if results:
            best_us, best = results[0]
            default = K.DEFAULTS[name](n, C)
            use_best = best_us < (1 - args.min_gain) * default_us
            chosen = dict(best if use_best else default)
            if "BC" in chosen:  # store the column tile as elements per token row so it carries over to any C
                chosen["elems"] = n * chosen.pop("BC")
            summary["kernels"][name] = {
                "default_us": round(default_us, 2), "best_us": round(best_us, 2), "use_best": use_best,
                "config": chosen, "configs_tried": len(results), "tuning_s": round(time.time() - t_kernel, 1)}
            print(f"  -> {'tuned' if use_best else 'default'} config kept: {chosen}"
                  f"  (tuning took {time.time() - t_kernel:.0f} s)")
    summary["tuning_s_total"] = round(time.time() - t_start, 1)
    print(f"\n# total tuning time {summary['tuning_s_total']:.0f} s")
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
