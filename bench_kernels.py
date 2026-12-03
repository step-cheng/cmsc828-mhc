"""
Forward-pass comparison of the mHC kernels, n = 4 streams:
  te_triton : TransformerEngine Triton kernels, loaded from the TransformerEngine submodule source
  tk_tilelang : DeepSeek TileKernels (tile_kernels.mhc)
  my_triton / my_tilelang : our own kernels in my_kernels.py
  torch     : plain PyTorch reference (eager)
  torch_c   : the same reference under torch.compile

Ops:
  sinkhorn  : (M,4,4) logits -> doubly stochastic, 20 iterations
  aggregate : x(M, 4 streams, C) * H_pre -> (M, C)              [TE: aggregate, TK: pre_apply_mix]
  combine   : f*H_post + H_res^T x -> (M, 4, C)                 [TE: expand_combine, TK: post]

Each backend gets its native layout (TE keeps the streams last, TK keeps them before C)
built from the same data, so outputs are cross-checked against one fp32 reference.
Timing: triton.testing.do_bench (CUDA events, L2 flush), median in microseconds.
"""
import argparse
import json
import os
import sys

import torch
import triton

N = 4


def log(rec):
    print(json.dumps(rec), flush=True)


def bench(fn, warmup, rep):
    return triton.testing.do_bench(fn, warmup=warmup, rep=rep, return_mode="median") * 1e3


def maxerr(a, b):
    return (a.float() - b.float()).abs().max().item()


# ---------------- fp32 references ----------------
def sinkhorn_logspace_ref(H, iters=20):
    """Log-space Sinkhorn on exp(H) (TE's convention)."""
    H = H.float()
    f = torch.zeros(H.shape[:-1], device=H.device)
    g = torch.zeros_like(f)
    for _ in range(iters):
        f = -torch.logsumexp(H + g.unsqueeze(-2), dim=-1)
        g = -torch.logsumexp(H + f.unsqueeze(-1), dim=-2)
    return torch.exp(f.unsqueeze(-1) + H + g.unsqueeze(-2))


def sinkhorn_softmax_ref(x, repeat=20, eps=1e-6):
    """TileKernels' convention: softmax(-1)+eps, then alternate col/row normalisation."""
    x = x.softmax(-1) + eps
    x = x / (x.sum(-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        x = x / (x.sum(-1, keepdim=True) + eps)
        x = x / (x.sum(-2, keepdim=True) + eps)
    return x


def aggregate_ref(x_tk, mix):  # x_tk (M,4,C), mix (M,4) fp32
    return (x_tk.float() * mix.unsqueeze(-1)).sum(-2).to(x_tk.dtype)


def combine_ref(f, res_tk, post, comb):  # f (M,C), res (M,4,C), post (M,4), comb (M,4,4)
    term = torch.einsum("mij,mic->mjc", comb, res_tk.float())
    return (f.float().unsqueeze(1) * post.unsqueeze(-1) + term).to(res_tk.dtype)


# ---------------- runners ----------------
def run_case(M, C, dtype, args, te, tk, mk, results):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    rnd = lambda *s, dt=torch.float32: torch.randn(*s, generator=g, device=dev, dtype=torch.float32).to(dt)
    shape = {"M": M, "C": C, "dtype": str(dtype).split(".")[-1]}

    def record(op, backend, fn, out_fn=None, ref=None, nbytes=0):
        rec = {"op": op, "backend": backend, **shape}
        try:
            with torch.no_grad():
                out = fn()
                if out_fn is not None:
                    out = out_fn(out)
                if ref is not None:
                    rec["max_abs_err"] = maxerr(out, ref)
                rec["us"] = bench(fn, args.warmup, args.rep)
                rec["GBps"] = nbytes / (rec["us"] * 1e-6) / 1e9
        except Exception as e:  # keep going; report what failed
            rec["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
        results.append(rec)
        log(rec)

    # ---- sinkhorn ----
    H = rnd(M, N, N)
    ref_ls = sinkhorn_logspace_ref(H)
    ref_sm = sinkhorn_softmax_ref(H)
    log({"op": "sinkhorn", "note": "conventions differ", **shape,
         "logspace_vs_softmax_ref_err": maxerr(ref_ls, ref_sm)})
    sk_bytes = M * N * N * 4 * 2
    if te:
        H_te = H.view(1, M, N, N)
        # TE default (recompute_hist=True): forward keeps nothing for backward, like TileKernels.
        record("sinkhorn", "te_triton", lambda: te.mhc_fused_sinkhorn(H_te, N, True, 20),
               lambda o: o.view(M, N, N), ref_ls, sk_bytes)
        # recompute_hist=False also writes every iteration's f/g history (for backward) to memory.
        record("sinkhorn", "te_triton_hist", lambda: te.mhc_fused_sinkhorn(H_te, N, False, 20),
               lambda o: o.view(M, N, N), ref_ls, sk_bytes)
    if tk:
        out_tk = torch.empty_like(H)
        record("sinkhorn", "tk_tilelang", lambda: tk.mhc_sinkhorn_fwd(H, out_tk, 20, 1e-6) or out_tk,
               None, ref_sm, sk_bytes)
    if mk:
        record("sinkhorn", "my_triton", lambda: mk.sinkhorn_triton(H), None, ref_sm, sk_bytes)
        if mk.HAVE_TILELANG:
            record("sinkhorn", "my_tilelang", lambda: mk.sinkhorn_tilelang(H), None, ref_sm, sk_bytes)
    record("sinkhorn", "torch", lambda: sinkhorn_softmax_ref(H), None, ref_sm, sk_bytes)
    if args.compile:
        sk_c = torch.compile(sinkhorn_softmax_ref)
        record("sinkhorn", "torch_c", lambda: sk_c(H), None, ref_sm, sk_bytes)

    # ---- aggregate (pre) ----
    x_tk = rnd(M, N, C, dt=dtype)                      # TK layout (M,4,C)
    x_te = x_tk.transpose(-1, -2).contiguous()         # TE layout (M,C,4)
    mix = rnd(M, N).softmax(-1)
    ref = aggregate_ref(x_tk, mix)
    elt = torch.finfo(dtype).bits // 8
    ag_bytes = M * N * C * elt + M * C * elt + M * N * 4
    if te:
        x_te4, mix_te = x_te.view(1, M, C, N), mix.to(dtype).view(1, M, N)
        record("aggregate", "te_triton", lambda: te.mhc_fused_aggregate(x_te4, mix_te, N),
               lambda o: o.view(M, C), ref, ag_bytes)
    if tk:
        o_tk = torch.empty(M, C, device=dev, dtype=dtype)
        record("aggregate", "tk_tilelang", lambda: tk.mhc_pre_apply_mix_fwd(x_tk, mix, o_tk) or o_tk,
               None, ref, ag_bytes)
    if mk:
        record("aggregate", "my_triton", lambda: mk.aggregate_triton(x_tk, mix), None, ref, ag_bytes)
        if mk.HAVE_TILELANG:
            record("aggregate", "my_tilelang", lambda: mk.aggregate_tilelang(x_tk, mix), None, ref, ag_bytes)
    record("aggregate", "torch", lambda: aggregate_ref(x_tk, mix), None, ref, ag_bytes)
    if args.compile:
        ag_c = torch.compile(aggregate_ref)
        record("aggregate", "torch_c", lambda: ag_c(x_tk, mix), None, ref, ag_bytes)

    # ---- expand + combine (post) ----
    f = rnd(M, C, dt=dtype)
    post = 2 * rnd(M, N).sigmoid()
    comb = sinkhorn_softmax_ref(rnd(M, N, N))
    ref = combine_ref(f, x_tk, post, comb)               # (M,4,C)
    cb_bytes = M * C * elt + 2 * M * N * C * elt + M * (N + N * N) * 4
    if te:
        f4, post4 = f.view(1, M, C), post.to(dtype).view(1, M, N)
        comb4 = comb.to(dtype).view(1, M, N, N)
        record("combine", "te_triton",
               lambda: te.mhc_fused_expand_combine(f4, None, post4, x_te4, comb4, N),
               lambda o: o.view(M, C, N).transpose(-1, -2), ref, cb_bytes)
    if tk:
        f3, res4 = f.view(1, M, C), x_tk.view(1, M, N, C)
        post4k, comb4k = post.view(1, M, N, 1).contiguous(), comb.view(1, M, N, N).contiguous()
        record("combine", "tk_tilelang", lambda: tk.mhc_post_fwd(f3, res4, post4k, comb4k),
               lambda o: o.view(M, N, C), ref, cb_bytes)
    if mk:
        record("combine", "my_triton", lambda: mk.combine_triton(f, x_tk, post, comb), None, ref, cb_bytes)
        if mk.HAVE_TILELANG:
            record("combine", "my_tilelang", lambda: mk.combine_tilelang(f, x_tk, post, comb), None, ref, cb_bytes)
    record("combine", "torch", lambda: combine_ref(f, x_tk, post, comb), None, ref, cb_bytes)
    if args.compile:
        cb_c = torch.compile(combine_ref)
        record("combine", "torch_c", lambda: cb_c(f, x_tk, post, comb), None, ref, cb_bytes)


def load_te_mhc(te_root):
    """Load TE's pure-Triton mHC wrappers straight from the TransformerEngine source tree.

    The pip package transformer_engine_torch only ships as source and needs a C++20 compiler.
    The mHC forward path never touches that compiled extension: its wrapper only imports
    general_gemm (used in the projection backward) and te_device_type, so both are stubbed.
    """
    import importlib.util
    import types

    def stub(name, **attrs):
        mod = types.ModuleType(name)
        mod.__path__ = []
        mod.__dict__.update(attrs)
        sys.modules[name] = mod
        return mod

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    def no_gemm(*a, **k):
        raise NotImplementedError("general_gemm needs the compiled TE extension")

    for name in ["transformer_engine", "transformer_engine.common", "transformer_engine.common.triton",
                 "transformer_engine.pytorch", "transformer_engine.pytorch.triton",
                 "transformer_engine.pytorch.cpp_extensions"]:
        stub(name)
    stub("transformer_engine.pytorch.cpp_extensions.gemm", general_gemm=no_gemm)
    stub("transformer_engine.pytorch.device", te_device_type=lambda: "cuda")
    load("transformer_engine.common.triton.mhc", f"{te_root}/transformer_engine/common/triton/mhc.py")
    return load("transformer_engine.pytorch.triton.mhc", f"{te_root}/transformer_engine/pytorch/triton/mhc.py")


def summarize(results):
    rows = [r for r in results if "backend" in r]
    print("\n| op | M | C | dtype | backend | us | GB/s | max_abs_err |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if "error" in r:
            print(f"| {r['op']} | {r['M']} | {r['C']} | {r['dtype']} | {r['backend']} | ERROR: {r['error']} | | |")
        else:
            print(f"| {r['op']} | {r['M']} | {r['C']} | {r['dtype']} | {r['backend']} | "
                  f"{r['us']:.1f} | {r['GBps']:.0f} | {r.get('max_abs_err', float('nan')):.2e} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, nargs="+", default=[1024, 4096, 16384])
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 4096], help="C, hidden size per stream")
    p.add_argument("--dtype", choices=["bf16", "fp32"], nargs="+", default=["bf16"])
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--rep", type=int, default=100)
    p.add_argument("--compile", action="store_true", help="also time torch.compile'd references")
    p.add_argument("--only-official", action="store_true",
                   help="skip our own kernels (my_kernels.py): only TE Triton, TileKernels TileLang, torch")
    p.add_argument("--te-root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "TransformerEngine"),
                   help="TransformerEngine source checkout (the repo's submodule by default)")
    args = p.parse_args()

    assert torch.cuda.is_available(), "needs a GPU"
    print(f"# {torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__}", flush=True)

    te = tk = None
    try:
        te = load_te_mhc(args.te_root)
    except Exception as e:
        print(f"# TE import failed: {e}", file=sys.stderr)
    try:
        import tile_kernels.mhc as tk
    except Exception as e:
        print(f"# TileKernels import failed: {e}", file=sys.stderr)

    mk = None
    try:
        if args.only_official:
            raise ImportError("skipped by --only-official")
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import my_kernels as mk
    except Exception as e:
        print(f"# my_kernels import failed: {e}", file=sys.stderr)

    dtypes = {"bf16": torch.bfloat16, "fp32": torch.float32}
    results = []
    for dt in args.dtype:
        for C in args.hidden:
            for M in args.tokens:
                run_case(M, C, dtypes[dt], args, te, tk, mk, results)
    summarize(results)


if __name__ == "__main__":
    main()
