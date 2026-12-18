"""
This isn't very necessary for the project
Forward of one mHC block boundary, kernels only:  x' = post * f + R^T x,  then the next block's
H = x' phi^T, sum(x'^2), mix scaling, Sinkhorn, aggregate and the sublayer RMSNorm -> u.

  v1      : mhc_post_fwd (combine) + mhc_proj (projection) + mhc_pre_fwd    3 kernels (Stephen)
  v2      : mhc_post_proj (combine + projection partials) + mhc_pre_part    2 kernels (ypeng12 design)
  ypeng12 : the original n = 4 only kernels of the ypeng12 branch (fused_mhc.py, TE layout (M, C, 4)),
            to check that v2 in this layer's (M, n, C) layout is as fast as the original (--ypeng12-dir)

v2 is checked against v1 on every shape (x', u, H, sum x^2, pre, post, R, s). Times are medians in us:
eager (triton.testing.do_bench, as bench_layers.py) and CUDA graph (do_bench_cudagraph, no launch cost).

    python scripts/bench_forward_v2.py --ypeng12-dir /path/with/fused_mhc.py
"""
import argparse
import importlib.util
import os
import sys

import torch
import triton
from triton.testing import do_bench, do_bench_cudagraph

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from layers.common import phi_to_te  # noqa: E402
from layers.kernels import mhc_fused_triton as K  # noqa: E402

EPS_RMS = torch.finfo(torch.float32).eps
EPS_NORM = 1e-6
ITERS = 20


def load_ypeng12(d):
    if not d:
        return None
    spec = importlib.util.spec_from_file_location("fused_mhc_ypeng12", os.path.join(d, "fused_mhc.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def inputs(M, n, C, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, device="cuda")
    N = K.mix_count(n)
    return dict(
        x=r(M, n, C).bfloat16(), f=r(M, C).bfloat16(),
        post=2 * torch.sigmoid(r(M, n)), R=torch.softmax(r(M, n, n), -1).contiguous(),
        phi=(0.02 * r(N, n * C)).contiguous(), alpha=torch.tensor([0.8, 1.2, 1.5], device="cuda"),
        beta=(0.5 * r(N)).contiguous(), w=(1 + 0.1 * r(C)).bfloat16())


def v1(d):
    out, H, sq = K.mhc_post_fwd(d["f"], d["x"], d["post"], d["R"], d["phi"])
    u, pre, post, R, s = K.mhc_pre_fwd(out, H, sq, d["alpha"], d["beta"], d["w"], ITERS, EPS_RMS, EPS_NORM)
    return dict(out=out, u=u, H=H, sq=sq, pre=pre, post=post, R=R, s=s)


def v2(d, phis):
    out, part = K.mhc_post_proj(d["f"], d["x"], d["post"], d["R"], phis)
    u, H, sq, pre, post, R, s = K.mhc_pre_part(out, part, d["alpha"], d["beta"], d["w"], ITERS, EPS_RMS, EPS_NORM)
    return dict(out=out, u=u, H=H, sq=sq, pre=pre, post=post, R=R, s=s)


def check(a, b, n):
    """v2 vs v1. x' is the same bf16 combine; H / sq differ by fp32 summation order (split, tiles);
    u by at most a bf16 rounding flip where that reaches the norm."""
    N = K.mix_count(n)
    errs = {}
    for k in a:
        x, y = a[k].float(), b[k].float()
        if k == "H":
            x, y = x[:, :N], y[:, :N]
        errs[k] = ((x - y).abs().max() / y.abs().max().clamp_min(1e-30)).item()
    lim = dict(out=1e-2, u=1e-2, H=1e-4, sq=1e-4, pre=1e-4, post=1e-4, R=1e-3, s=1e-4)
    bad = {k: v for k, v in errs.items() if v > lim[k]}
    return errs, bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, nargs="+", default=[4])
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 4096])
    p.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 64, 1024, 8192, 16384])
    p.add_argument("--ypeng12-dir", default=None)
    p.add_argument("--rep", type=int, default=100)
    args = p.parse_args()
    fm = load_ypeng12(args.ypeng12_dir)
    print(f"# {torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__}")
    print("| n | C | M | v1 eager | v2 eager | ypeng12 eager | v1 graph | v2 graph | ypeng12 graph |"
          " v1/v2 graph | ypeng12/v2 graph | max rel diff v2 vs v1 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    failed = []
    for n in args.n:
        for C in args.hidden:
            for M in args.tokens:
                d = inputs(M, n, C)
                phis = K.phi_split(d["phi"], n)
                with torch.no_grad():
                    a, b = v2(d, phis), v1(d)
                errs, bad = check(a, b, n)
                if bad:
                    failed.append((n, C, M, bad))
                f1 = lambda: v1(d)
                f2 = lambda: v2(d, phis)
                t = {"v1e": do_bench(f1, rep=args.rep), "v2e": do_bench(f2, rep=args.rep),
                     "v1g": do_bench_cudagraph(f1, rep=args.rep), "v2g": do_bench_cudagraph(f2, rep=args.rep)}
                ye = yg = None
                if fm is not None and n == 4:
                    xt = d["x"].transpose(1, 2).contiguous().view(M, 4 * C)  # TE layout (M, C, 4)
                    phi4 = fm.prep_phi(phi_to_te(d["phi"], n))
                    Rt = d["R"]

                    def f3():
                        xn, part = fm.combine_project(d["f"], d["post"], xt, Rt, phi4)
                        return fm.mix_aggregate_norm(part, xn, d["alpha"], d["beta"], d["w"], EPS_NORM)
                    f3()
                    ye, yg = do_bench(f3, rep=args.rep), do_bench_cudagraph(f3, rep=args.rep)
                us = lambda v: "–" if v is None else f"{v * 1e3:.1f}"
                worst = max(errs, key=errs.get)
                yr = "–" if yg is None else f"{yg / t['v2g']:.2f}x"
                print(f"| {n} | {C} | {M} | {us(t['v1e'])} | {us(t['v2e'])} | {us(ye)} | {us(t['v1g'])} |"
                      f" {us(t['v2g'])} | {us(yg)} | {t['v1g'] / t['v2g']:.2f}x |"
                      f" {yr} |"
                      f" {worst} {errs[worst]:.1e} |", flush=True)
                del d, phis, a, b
                torch.cuda.empty_cache()
    if failed:
        for f in failed:
            print("MISMATCH", f)
        sys.exit(1)
    print("v2 matches v1 on every shape")


if __name__ == "__main__":
    main()
