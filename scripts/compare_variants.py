"""Check and time the experimental kernels in layers/kernels/_variants.py against the current ones."""
import argparse
import itertools
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from layers.common import LayerConfig, make_canonical_mhc  # noqa: E402
from layers.kernels import _variants as V  # noqa: E402
from layers.kernels import mhc_fused_triton as K  # noqa: E402

EPS = torch.finfo(torch.float32).eps


def t(fn):
    return triton.testing.do_bench(fn, warmup=10, rep=50, return_mode="median") * 1e3


def best(name, fn, space, nbytes, top=3):
    res = []
    keys = list(space)
    for vals in itertools.product(*(space[k] for k in keys)):
        cfg = dict(zip(keys, vals))
        try:
            fn(**cfg)
            torch.cuda.synchronize()
            res.append((t(lambda: fn(**cfg)), cfg))
        except Exception as e:
            print(f"  {name} {cfg}: {type(e).__name__}: {str(e).splitlines()[0][:90]}")
    res.sort(key=lambda r: r[0])
    for us, cfg in res[:top]:
        print(f"  {name:22s} {us:8.1f} us {nbytes / us / 1e3:6.0f} GB/s  {cfg}")
    return res[0] if res else None


def diff(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--M", type=int, default=8192)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--C", type=int, default=1024)
    p.add_argument("--only-post-dx", action="store_true", help="post forward variants and dx v3 only")
    args = p.parse_args()
    M, n, C = args.M, args.n, args.C
    bf, dev = torch.bfloat16, "cuda"
    torch.manual_seed(0)
    mhc = make_canonical_mhc(LayerConfig(C, n), device=dev, realistic=False)
    phi, alpha, beta = mhc["phi"], mhc["alpha"], mhc["beta"]
    x3 = torch.randn(M, n, C, device=dev).to(bf)
    f2 = torch.randn(M, C, device=dev).to(bf)
    go3 = torch.randn(M, n, C, device=dev).to(bf)
    gu2 = torch.randn(M, C, device=dev).to(bf)
    w = torch.ones(C, device=dev, dtype=bf)
    H, sq = K.mhc_proj(x3, phi)
    u, pre, post, R, s = K.mhc_pre_fwd(x3, H, sq, alpha, beta, w, 20, EPS, 1e-6)
    xb, cb = M * n * C * 2, M * C * 2
    print(f"# {torch.cuda.get_device_name()} M={M} n={n} C={C}")

    # ---- post forward ----
    ref = K.mhc_post_fwd(f2, x3, post, R, phi)
    got = V.launch_post_fwd_v2(f2, x3, post, R, phi)
    print(f"post_fwd v2 check: out {diff(got[0], ref[0]):.1e}  H {diff(got[1], ref[1]):.1e}  sq {diff(got[2], ref[2]):.1e}")
    bcs = [b for b in (16, 32, 64, 128, 256) if C % b == 0]
    best("post_fwd current", lambda **c: K.mhc_post_fwd(f2, x3, post, R, phi, c),
         dict(BM=[16, 32, 64], BC=[b for b in bcs if b <= 64], num_warps=[4, 8]), 2 * xb + cb)
    best("post_fwd v2", lambda **c: V.launch_post_fwd_v2(f2, x3, post, R, phi, **c),
         dict(BM=[16, 32, 64], BC=bcs, num_warps=[4, 8]), 2 * xb + cb)
    got = V.launch_post_fwd_v3(f2, x3, post, R, phi)
    print(f"post_fwd v3 check: out {diff(got[0], ref[0]):.1e}  H {diff(got[1].sum(0), ref[1]):.1e}  "
          f"sq {diff(got[2].sum(0), ref[2]):.1e}")
    best("post_fwd v3", lambda **c: V.launch_post_fwd_v3(f2, x3, post, R, phi, **c),
         dict(BM=[16, 32, 64, 128], BC=[b for b in bcs if b <= 128], num_warps=[2, 4, 8]), 2 * xb + cb)
    if args.only_post_dx:
        kw = dict(BM=4, BC=32, num_warps=2)
        gH, gsq, cagg, _ = V.launch_reduce(K._pre_bwd_reduce_kernel, x3, go3, f2, gu2, w, alpha, beta, H, sq, s, 20,
                                           EPS, **kw)
        db = 3 * xb + 2 * cb
        ref_gx, _, _, _, ref_dw, ref_gf = K.mhc_pre_bwd(x3, go3, f2, gu2, w, phi, alpha, beta, H, sq, pre, R, s, 20,
                                                         EPS, post, cfg_dx=dict(FUSE_DPHI=False))
        gx, gf, gw_part = V.launch_dx_v3(x3, go3, gu2, w, pre, R, s, cagg, gsq, gH, phi, post)
        print(f"dx v3 check: gx {diff(gx, ref_gx):.1e}  gf {diff(gf, ref_gf):.1e}  dw {diff(gw_part.sum(0), ref_dw):.1e}")
        best("dx v3", lambda **c: V.launch_dx_v3(x3, go3, gu2, w, pre, R, s, cagg, gsq, gH, phi, post, **c),
             dict(BM=[16, 32, 64], BC=[b for b in (16, 32, 64) if C % b == 0], num_warps=[2, 4, 8]), db)
        return

    # ---- backward reduce ----
    rb = 2 * xb + 2 * cb
    kw = dict(BM=8, BC=K._block_c(C, n, 512), num_warps=4)
    ref = V.launch_reduce(K._pre_bwd_reduce_kernel, x3, go3, f2, gu2, w, alpha, beta, H, sq, s, 20, EPS, **kw)
    got = V.launch_reduce(V.reduce_v2, x3, go3, f2, gu2, w, alpha, beta, H, sq, s, 20, EPS, BM=2, BC=32, num_warps=4)
    print(f"reduce v2 check: gH {diff(got[0], ref[0]):.1e}  gsq {diff(got[1], ref[1]):.1e}  cagg {diff(got[2], ref[2]):.1e}")
    for iters in (20, 0):
        best(f"reduce current it={iters}",
             lambda **c: V.launch_reduce(K._pre_bwd_reduce_kernel, x3, go3, f2, gu2, w, alpha, beta, H, sq, s, iters,
                                         EPS, **c),
             dict(BM=[2, 4, 8, 16], BC=[b for b in bcs if b * n <= 1024], num_warps=[2, 4, 8]), rb)
        best(f"reduce v2 it={iters}",
             lambda **c: V.launch_reduce(V.reduce_v2, x3, go3, f2, gu2, w, alpha, beta, H, sq, s, iters, EPS, **c),
             dict(BM=[1, 2, 4], BC=[b for b in (8, 16, 32, 64) if C % b == 0], num_warps=[1, 2, 4, 8]), rb)

    # ---- backward dx ----
    gH, gsq, cagg, _ = ref
    db = 3 * xb + 2 * cb
    ref_gx, _, _, _, ref_dw, ref_gf = K.mhc_pre_bwd(x3, go3, f2, gu2, w, phi, alpha, beta, H, sq, pre, R, s, 20, EPS,
                                                     post, cfg_dx=dict(FUSE_DPHI=False))
    gx, gf, gw_part = V.launch_dx_v2(x3, go3, gu2, w, pre, R, s, cagg, gsq, gH, phi, post)
    print(f"dx v2 check: gx {diff(gx, ref_gx):.1e}  gf {diff(gf, ref_gf):.1e}  dw {diff(gw_part.sum(0), ref_dw):.1e}")

    def cur_dx(BM, BC, num_warps, waves):
        M_, n_, C_ = x3.shape
        NP = K.padded_mix_count(n_)
        col_blocks = C_ // BC
        split_m = max(1, min(triton.cdiv(M_, BM), triton.cdiv(waves * K.num_sms(x3.device), col_blocks)))
        gx_ = torch.empty_like(x3)
        gf_ = torch.empty(M_, C_, device=dev, dtype=bf)
        gw_ = torch.empty(split_m, C_, device=dev, dtype=torch.float32)
        K._pre_bwd_dx_kernel[(col_blocks, split_m)](x3, go3, gu2, w, pre, R, s, cagg, gsq, gH, phi, post, gx_, gf_,
                                                    gH, gw_, M_, C_, n_ * C_, K.mix_count(n_), n=n_, NP=NP,
                                                    HAS_PREV=True, FUSE_DPHI=False, BM=BM, BC=BC, SPLIT_M=split_m,
                                                    num_warps=num_warps)

    best("dx current", cur_dx, dict(BM=[16, 32], BC=[b for b in bcs if b <= 64], num_warps=[4, 8], waves=[2, 4]), db)
    best("dx v2", lambda **c: V.launch_dx_v2(x3, go3, gu2, w, pre, R, s, cagg, gsq, gH, phi, post, **c),
         dict(BM=[16, 32, 64], BC=bcs, num_warps=[4, 8], waves=[2, 4, 8]), db)
    print(f"  dphi cuBLAS GEMM      {t(lambda: torch.mm(gH[:, :K.mix_count(n)].T.to(bf), x3.view(M, -1), out_dtype=torch.float32)):8.1f} us")


if __name__ == "__main__":
    main()
