"""
Per-kernel forward times (CUDA graph, us) to see which kernel of a forward path is slow.

  v1      : combine (mhc_post_fwd, no projection) | proj (mhc_proj) | pre (mhc_pre_fwd)
  v2      : post_proj (combine + projection partials) | pre_part
  ypeng12 : combine_project (K1) | mix_aggregate_norm (K2), n = 4 only (--ypeng12-dir)

"min" is the memory-traffic lower bound of the whole forward at 3.35 TB/s (H100 SXM): read x, f, write x',
read x' again, write u.  "cfg" is the tile the autotuner picked for v2's first kernel.

    python scripts/bench_forward_parts.py --ypeng12-dir /path/with/fused_mhc.py
"""
import argparse
import os
import sys

import torch
import triton
from triton.testing import do_bench_cudagraph

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_forward_v2 import EPS_NORM, EPS_RMS, ITERS, inputs, load_ypeng12  # noqa: E402
from layers.common import phi_to_te  # noqa: E402
from layers.kernels import mhc_fused_triton as K  # noqa: E402
from layers.kernels import mhc_post_proj_gen as G  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 4096])
    p.add_argument("--tokens", type=int, nargs="+", default=[1024, 8192, 16384])
    p.add_argument("--ypeng12-dir", default=None)
    p.add_argument("--rep", type=int, default=100)
    args = p.parse_args()
    fm = load_ypeng12(args.ypeng12_dir)
    t = lambda f: do_bench_cudagraph(f, rep=args.rep) * 1e3
    print(f"# {torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__}")
    print("| n | C | M | min | v1 combine | v1 proj | v1 pre | v1 sum | v2 post_proj | v2 pre_part | v2 sum |"
          " ypeng12 K1 | ypeng12 K2 | v2 cfg (split) |")
    print("|" + "---|" * 14)
    for n in args.n:
        for C in args.hidden:
            for M in args.tokens:
                d = inputs(M, n, C)
                phis = K.phi_split(d["phi"], n)
                with torch.no_grad():
                    out, _, _ = K.mhc_post_fwd(d["f"], d["x"], d["post"], d["R"], None)
                    H, sq = K.mhc_proj(out, d["phi"])
                    o2, part = K.mhc_post_proj(d["f"], d["x"], d["post"], d["R"], phis)
                c1 = t(lambda: K.mhc_post_fwd(d["f"], d["x"], d["post"], d["R"], None))
                p1 = t(lambda: K.mhc_proj(out, d["phi"]))
                r1 = t(lambda: K.mhc_pre_fwd(out, H, sq, d["alpha"], d["beta"], d["w"], ITERS, EPS_RMS, EPS_NORM))
                k1 = t(lambda: K.mhc_post_proj(d["f"], d["x"], d["post"], d["R"], phis))
                k2 = t(lambda: K.mhc_pre_part(o2, part, d["alpha"], d["beta"], d["w"], ITERS, EPS_RMS, EPS_NORM))
                bc = G.KERNELS[n].best_config
                cfg = f"BM{bc.kwargs['BM']} BC{bc.kwargs['BC']} w{bc.num_warps} s{bc.num_stages} ({part[0].shape[0]})"
                y1 = y2 = "–"
                if fm is not None and n == 4:
                    xt = d["x"].transpose(1, 2).contiguous().view(M, 4 * C)
                    phi4 = fm.prep_phi(phi_to_te(d["phi"], n))
                    xn, yp = fm.combine_project(d["f"], d["post"], xt, d["R"], phi4)
                    y1 = f"{t(lambda: fm.combine_project(d['f'], d['post'], xt, d['R'], phi4)):.1f}"
                    y2 = f"{t(lambda: fm.mix_aggregate_norm(yp, xn, d['alpha'], d['beta'], d['w'], EPS_NORM)):.1f}"
                nbytes = 2 * M * C * (3 * n + 2)
                lo = nbytes / 3.35e12 * 1e6
                print(f"| {n} | {C} | {M} | {lo:.0f} | {c1:.1f} | {p1:.1f} | {r1:.1f} | {c1 + p1 + r1:.1f} |"
                      f" {k1:.1f} | {k2:.1f} | {k1 + k2:.1f} | {y1} | {y2} | {cfg} |", flush=True)
                del d, phis, out, H, sq, o2, part
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
