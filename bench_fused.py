"""
Kernel-level check + timing of the fused mHC kernels (fused_mhc.py) against TransformerEngine's
separate Triton kernels, for one sub-layer boundary:

  TE    : expand_combine -> projection | scale -> sinkhorn -> aggregate -> RMSNorm (torch)
  fused : K1 combine_project           | K2 mix_aggregate_norm

Rows:
  boundary  : the whole boundary (everything above)
  part1     : TE expand_combine + projection        vs K1
  part2     : TE scale + sinkhorn + aggregate + norm vs K2 (norm fused) / K2 (no norm) + torch norm

Timing: triton.testing.do_bench, median, microseconds. GB/s counts the minimum bytes each version
has to move (bf16 activations, fp32 mix values).
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F
import triton

import fused_mhc as fm
from bench_kernels import load_te_mhc

N = 4


def make_inputs(M, C, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, device="cuda")
    x = r(M, C * N).bfloat16()
    y = r(M, C).bfloat16()
    phi = (r(24, C * N) * 0.02).contiguous()
    alpha = torch.tensor([0.8, 1.2, 1.5], device="cuda")
    beta = (r(1, 24) * 0.5).contiguous()
    H_post = 2 * torch.sigmoid(r(M, N))
    H_res = torch.softmax(r(M, N, N), -1)
    w = (1 + 0.1 * r(C)).bfloat16()
    return x, y, phi, alpha, beta, H_post, H_res, w


def te_boundary(te, x, y, H_post, H_res, phi, alpha, beta, w, eps):
    M, K = x.shape
    C = K // N
    x_new = te.mhc_fused_expand_combine(y.view(M, 1, C), None, H_post.view(M, 1, N),
                                        x.view(M, 1, C, N), H_res.view(M, 1, N, N), N)
    H, ms = te.mhc_fused_projection(x_new.view(M, K), phi)
    pre, post, res = te.mhc_fused_scale(H, alpha, beta, ms, N)
    res = te.mhc_fused_sinkhorn(res.view(M, 1, N, N), N, recompute_hist=True, iters=20)
    h = te.mhc_fused_aggregate(x_new, pre.view(M, 1, N), N)
    h = F.rms_norm(h, (C,), w, eps)
    return x_new.view(M, K), H, ms, h.view(M, C), post.reshape(M, N), res.view(M, N, N)


def fused_boundary(x, y, H_post, H_res, phi4, alpha, beta, w, eps):
    x_new, part = fm.combine_project(y, H_post, x, H_res, phi4)
    h, post, res = fm.mix_aggregate_norm(part, x_new, alpha, beta, w, eps)
    return x_new, part, h, post, res


def err(a, b):
    return (a.float() - b.float()).abs().max().item()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[4, 64, 1024, 4096, 16384])
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 2048, 4096])
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--rep", type=int, default=100)
    p.add_argument("--te-root", default=os.path.join(here, "TransformerEngine"))
    args = p.parse_args()

    te = load_te_mhc(args.te_root)
    eps = 1e-7
    print(f"# {torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__}")
    bench = lambda fn: triton.testing.do_bench(fn, warmup=args.warmup, rep=args.rep,
                                               return_mode="median") * 1e3

    rows = []
    for C in args.hidden:
        for M in args.tokens:
            x, y, phi, alpha, beta, H_post, H_res, w = make_inputs(M, C)
            K = C * N
            phi4 = fm.prep_phi(phi)  # weight re-layout, done once per layer (not timed)
            with torch.no_grad():
                ref = te_boundary(te, x, y, H_post, H_res, phi, alpha, beta, w, eps)
                x_new_f, part, h_f, post_f, res_f = fused_boundary(x, y, H_post, H_res, phi4,
                                                                   alpha, beta, w, eps)
                out = (x_new_f, *fm.reduce_partials(part, K), h_f, post_f, res_f)
                names = ["x_new", "H", "ms", "h_normed", "H_post", "H_res"]
                errs = {n: err(o, r) for n, o, r in zip(names, out, ref)}
                errs["H"] = err(out[1][:, :24], ref[1][:, :24])  # cols 24..31 are padding

                x_new = ref[0]
                H, ms = ref[1], ref[2]
                t = {}
                t["te_boundary"] = bench(lambda: te_boundary(te, x, y, H_post, H_res, phi, alpha,
                                                             beta, w, eps))
                t["fused_boundary"] = bench(lambda: fused_boundary(x, y, H_post, H_res, phi4,
                                                                   alpha, beta, w, eps))
                t["te_part1"] = bench(lambda: te.mhc_fused_projection(
                    te.mhc_fused_expand_combine(y.view(M, 1, C), None, H_post.view(M, 1, N),
                                                x.view(M, 1, C, N), H_res.view(M, 1, N, N),
                                                N).view(M, K), phi))
                t["K1"] = bench(lambda: fm.combine_project(y, H_post, x, H_res, phi4))

                def te_part2():
                    pre, post, res = te.mhc_fused_scale(H, alpha, beta, ms, N)
                    te.mhc_fused_sinkhorn(res.view(M, 1, N, N), N, recompute_hist=True, iters=20)
                    h = te.mhc_fused_aggregate(x_new.view(M, 1, C, N), pre.view(M, 1, N), N)
                    return F.rms_norm(h, (C,), w, eps)

                t["te_part2"] = bench(te_part2)
                t["K2"] = bench(lambda: fm.mix_aggregate_norm(part, x_new, alpha, beta, w, eps))
                t["K2_nonorm+norm"] = bench(lambda: F.rms_norm(
                    fm.mix_aggregate_norm(part, x_new, alpha, beta)[0], (C,), w, eps))

            act = 2  # bytes per bf16 element
            gb = lambda nbytes, us: nbytes / (us * 1e-6) / 1e9
            # minimum traffic: K1 reads y (C) + x (4C), writes x_new (4C); K2 reads x_new (4C), writes h (C)
            row = dict(M=M, C=C, **{k: round(v, 1) for k, v in t.items()})
            row["boundary_speedup"] = round(t["te_boundary"] / t["fused_boundary"], 2)
            row["K1_GBps"] = round(gb(M * 9 * C * act, t["K1"]))
            row["K2_GBps"] = round(gb(M * 5 * C * act, t["K2"]))
            row.update({f"err_{k}": f"{v:.1e}" for k, v in errs.items()})
            rows.append(row)
            print(row, flush=True)
            del x, y, x_new, ref, out, part
            torch.cuda.empty_cache()

    print("\n| M | C | TE boundary | fused boundary | speedup | TE comb+proj | K1 | TE scale..norm "
          "| K2 | K2 + torch norm | K1 GB/s | K2 GB/s | max err h | max err H_res |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['M']} | {r['C']} | {r['te_boundary']} | {r['fused_boundary']} | "
              f"{r['boundary_speedup']}x | {r['te_part1']} | {r['K1']} | {r['te_part2']} | "
              f"{r['K2']} | {r['K2_nonorm+norm']} | {r['K1_GBps']} | {r['K2_GBps']} | "
              f"{r['err_h_normed']} | {r['err_H_res']} |")


if __name__ == "__main__":
    main()
