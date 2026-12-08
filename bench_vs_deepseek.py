"""
Our fused mHC kernels (fused_mhc.py, Triton) against DeepSeek's TileKernels (TileLang), forward only.

  K2 vs pre_big_fuse : both take split-K partials of the projection and do
                       scale + sigmoid + sinkhorn + aggregate in one kernel
                       (pre_big_fuse does not apply the sub-layer RMSNorm; K2 can, so both
                       "K2 without norm" and "K2 with norm" are timed)
  whole boundary     : DeepSeek style  post (combine) -> split-K projection -> pre_big_fuse -> RMSNorm
                       ours            K1 (combine + projection) -> K2 (with RMSNorm)
                       DeepSeek's projection GEMM lives in DeepGEMM (not installed here); our K1 without
                       combine stands in for it (same job: split-K x @ phi^T plus sum of squares).

Each side gets its native layout (TileKernels: streams before C; ours/TE: streams last) built from
the same data, and outputs are cross-checked. Timing: triton.testing.do_bench median, microseconds.
"""
import argparse

import torch
import torch.nn.functional as F
import triton

import fused_mhc as fm
from tile_kernels.mhc import mhc_post_fwd, mhc_pre_big_fuse_fwd

N = 4
SK_EPS = 1e-6  # DeepSeek's mhc_sinkhorn_eps, so H_res is compared under the same definition


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[4, 64, 1024, 4096, 16384])
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 2048, 4096])
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--rep", type=int, default=100)
    args = p.parse_args()
    print(f"# {torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__}")
    bench = lambda fn: triton.testing.do_bench(fn, warmup=args.warmup, rep=args.rep,
                                               return_mode="median") * 1e3
    eps = 1e-7
    rows = []
    for C in args.hidden:
        for M in args.tokens:
            K = N * C
            g = torch.Generator(device="cuda").manual_seed(0)
            r = lambda *s: torch.randn(*s, generator=g, device="cuda")
            x = r(M, C, N).bfloat16()                     # ours: (M, C, 4)
            y = r(M, C).bfloat16()
            phi = (r(24, C, N) * 0.02).reshape(24, K)    # ours: column c*4 + i
            alpha = torch.tensor([0.8, 1.2, 1.5], device="cuda")
            beta = (r(24) * 0.5)
            H_post = 2 * torch.sigmoid(r(M, N))
            H_res = torch.softmax(r(M, N, N), -1)
            w = (1 + 0.1 * r(C)).bfloat16()
            phi4 = fm.prep_phi(phi)

            # DeepSeek layout: residual (M, 4, C), fn column i*C + c
            x_tk = x.permute(0, 2, 1).contiguous()
            fn = phi.view(24, C, N).permute(0, 2, 1).reshape(24, K).contiguous()
            post_tk = torch.empty(M, N, device="cuda")
            comb_tk = torch.empty(M, N * N, device="cuda")
            h_tk = torch.empty(M, C, device="cuda", dtype=torch.bfloat16)

            def tk_partials(res_tk, n_splits=16):
                xs = res_tk.float().reshape(M, K).view(M, n_splits, K // n_splits)
                fs = fn.view(24, n_splits, K // n_splits)
                mul = torch.einsum("msk,nsk->smn", xs, fs).contiguous()
                ss = xs.square().sum(-1).T.contiguous()
                return mul, ss

            def pre_big_fuse(mul, ss, res_tk):
                mhc_pre_big_fuse_fwd(mul, ss, alpha, beta, res_tk, post_tk, comb_tk, h_tk,
                                     rms_eps=torch.finfo(torch.float32).eps, mhc_pre_eps=0.0,
                                     mhc_sinkhorn_eps=1e-6, mhc_post_mult_value=2.0,
                                     sinkhorn_repeat=20, n_splits=mul.shape[0])
                return h_tk, post_tk, comb_tk

            with torch.no_grad():
                # ---- K2 vs pre_big_fuse on the same residual (no combine in front) ----
                mul, ss = tk_partials(x_tk)
                _, part = fm.combine_project(None, None, x.view(M, K), None, phi4)
                h_ours, post_ours, res_ours = fm.mix_aggregate_norm(part, x.view(M, K), alpha, beta, sinkhorn_eps=SK_EPS)
                h_ds, post_ds, comb_ds = pre_big_fuse(mul, ss, x_tk)
                err_h = (h_ours.float() - h_ds.float()).abs().max().item()
                err_res = (res_ours.view(M, 16) - comb_ds).abs().max().item()
                t = {
                    "pre_big_fuse": bench(lambda: pre_big_fuse(mul, ss, x_tk)),
                    "K2_nonorm": bench(lambda: fm.mix_aggregate_norm(part, x.view(M, K), alpha, beta, sinkhorn_eps=SK_EPS)),
                    "pre_big_fuse+norm": bench(lambda: F.rms_norm(pre_big_fuse(mul, ss, x_tk)[0],
                                                                  (C,), w, eps)),
                    "K2": bench(lambda: fm.mix_aggregate_norm(part, x.view(M, K), alpha, beta, w, eps, sinkhorn_eps=SK_EPS)),
                }

                # ---- whole boundary (DeepSeek's pieces timed separately and summed) ----
                x_new_tk = mhc_post_fwd(y.view(1, M, C), x_tk.view(1, M, N, C),
                                        H_post.view(1, M, N, 1), H_res.view(1, M, N, N))
                t["ds_post"] = bench(lambda: mhc_post_fwd(y.view(1, M, C), x_tk.view(1, M, N, C),
                                                          H_post.view(1, M, N, 1),
                                                          H_res.view(1, M, N, N)))
                t["proj_split"] = bench(lambda: fm.combine_project(None, None, x.view(M, K), None, phi4))
                t["deepseek_boundary"] = t["ds_post"] + t["proj_split"] + t["pre_big_fuse+norm"]
                t["K1"] = bench(lambda: fm.combine_project(y, H_post, x.view(M, K), H_res, phi4))
                t["ours_boundary"] = bench(lambda: fm.mix_aggregate_norm(
                    fm.combine_project(y, H_post, x.view(M, K), H_res, phi4)[1],
                    x.view(M, K), alpha, beta, w, eps, sinkhorn_eps=SK_EPS))
                x_new_ours, _ = fm.combine_project(y, H_post, x.view(M, K), H_res, phi4)
                err_post = (x_new_ours.view(M, C, N).permute(0, 2, 1).float()
                            - x_new_tk.view(M, N, C).float()).abs().max().item()

            row = dict(M=M, C=C, **{k: round(v, 1) for k, v in t.items()},
                       err_h=f"{err_h:.1e}", err_Hres=f"{err_res:.1e}", err_combine=f"{err_post:.1e}")
            rows.append(row)
            print(row, flush=True)
            del x, x_tk, y, mul, ss, part, x_new_tk, x_new_ours
            torch.cuda.empty_cache()

    print("\n| M | C | pre_big_fuse | K2 (no norm) | pre_big_fuse + norm | K2 (norm fused) "
          "| DeepSeek post + proj + pre_big_fuse + norm | ours K1 + K2 | speedup | err h | err H_res | err combine |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        sp = r["deepseek_boundary"] / r["ours_boundary"]
        print(f"| {r['M']} | {r['C']} | {r['pre_big_fuse']} | {r['K2_nonorm']} | {r['pre_big_fuse+norm']} "
              f"| {r['K2']} | {r['deepseek_boundary']:.1f} ({r['ds_post']} + {r['proj_split']} + "
              f"{r['pre_big_fuse+norm']}) | {r['ours_boundary']} | {sp:.2f}x | {r['err_h']} "
              f"| {r['err_Hres']} | {r['err_combine']} |")


if __name__ == "__main__":
    main()
