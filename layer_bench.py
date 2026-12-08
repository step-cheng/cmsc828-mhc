"""
Layer-level benchmark for Plan A: one mHC decoder layer (causal attention + SwiGLU MLP, each wrapped
by mHC), forward pass. Only the mHC part changes between versions; attention, MLP and the RMSNorms
are the same torch modules (Stephen's mHCDecoderLayer in benchmark.py) with the same weights.

Versions:
  te_triton : mHC done by TransformerEngine's Triton kernels
              (projection -> scale -> sinkhorn -> aggregate, then expand_combine)
  te_ref    : the same mHC steps with TE's PyTorch reference ops in benchmark.py ("provided pytorch")
  naive     : Stephen's mHCDecoderLayer.forward exactly as written
  naive_fix : the same, with its sinkhorn replaced by a per-token row softmax + 20 normalizations
              (only used to check that our weight packing matches Stephen's layer)
  no_mhc    : the same attention + MLP with a plain residual on a single stream (cost without mHC)
  fused     : our kernels (fused_mhc.py): K1 = combine + next projection, K2 = scale + sinkhorn +
              aggregate + RMSNorm. The layer's first projection is K1 without combine and its last
              combine is TE's (in a deeper model it would fuse with the next layer's projection).
  *_graph   : the same version captured once into a CUDA Graph and replayed (removes launch cost
              only; no kernel changes). Control for how much of a speedup is just fewer launches.

Every version is checked against te_ref. Timing: triton.testing.do_bench, median, in ms.
"""
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton

from bench_kernels import load_te_mhc
import fused_mhc as fm

N = 4


def pack_mhc_params(layer, tag):
    """Stephen's per-sublayer mHC parameters -> TE's (phi, alpha, beta).

    Stephen flattens the streams as (n, C) -> index i*C + c; TE flattens x as (C, n) -> c*n + i,
    so phi's columns are reordered. Row order of phi is [pre (n), post (n), res (n*n)].
    """
    g = lambda name: getattr(layer, f"{name}_{tag}")
    n, C = layer.n_channels, layer.hidden_dim
    proj = torch.cat([g("proj_pre"), g("proj_post"), g("proj_res")], dim=1)  # (n*C, 24)
    phi = proj.T.reshape(2 * n + n * n, n, C).transpose(1, 2).reshape(2 * n + n * n, C * n)
    alpha = torch.cat([g("alpha_pre"), g("alpha_post"), g("alpha_res")])
    beta = torch.cat([g("b_pre"), g("b_post"), g("b_res")]).view(1, -1)
    return phi.float().contiguous(), alpha.float().contiguous(), beta.float().contiguous()


class TETritonMHC:
    def __init__(self, te):
        self.te = te

    def pre(self, x, phi, alpha, beta):
        return self.te.mhc_generate_mix_and_aggregate(x, phi, alpha, beta)

    def post(self, y, H_post, x, H_res):
        return self.te.mhc_fused_expand_combine(y, None, H_post, x, H_res, N)


class TERefMHC:
    def __init__(self, bm):
        self.bm = bm

    def pre(self, x, phi, alpha, beta):
        B, T, C, n = x.shape
        H, ms = self.bm.mhc_projection_ref(x.reshape(B * T, C * n), phi, None)
        H_pre, H_post, H_res = self.bm.mhc_scale_ref(H.float(), alpha, beta, ms, n)
        H_res = self.bm.mhc_sinkhorn_ref(H_res.reshape(B, T, n, n), n)
        out = self.bm.mhc_aggregate_ref(x, H_pre.reshape(B, T, n), n)
        return out, H_post.reshape(B, T, n), H_res

    def post(self, y, H_post, x, H_res):
        return self.bm.mhc_expand_combine_ref(y, None, H_post, x, H_res, N)


class MHCLayer(nn.Module):
    """Stephen's layer with the mHC steps delegated to `ops`. Residual x is (B, T, C, n)."""

    def __init__(self, base, ops):
        super().__init__()
        self.base, self.ops = base, ops
        self.attn_params = pack_mhc_params(base, "attn")
        self.mlp_params = pack_mhc_params(base, "mlp")

    def attention(self, h):
        T = h.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=h.device, dtype=h.dtype)
        return self.base.mhsa(h, h, h, need_weights=False, is_causal=True, attn_mask=mask)[0]

    def block(self, x, params, norm, sublayer):
        h, H_post, H_res = self.ops.pre(x, *params)
        return self.ops.post(sublayer(norm(h)), H_post, x, H_res)

    def forward(self, x):
        x = self.block(x, self.attn_params, self.base.input_layernorm, self.attention)
        return self.block(x, self.mlp_params, self.base.post_attention_layernorm, self.base.mlp)


class FusedMHCLayer(MHCLayer):
    """Same layer, mHC done by K1 / K2. The residual is kept as (M, 4C)."""

    def __init__(self, base, te):
        super().__init__(base, TETritonMHC(te))
        self.te = te
        self.w_attn = base.input_layernorm.weight
        self.w_mlp = base.post_attention_layernorm.weight
        self.eps_attn = base.input_layernorm.eps
        self.eps_mlp = base.post_attention_layernorm.eps
        self.phi4_attn = fm.prep_phi(self.attn_params[0])  # weight re-layout, once
        self.phi4_mlp = fm.prep_phi(self.mlp_params[0])

    def forward(self, x):
        B, T, C, n = x.shape
        x = x.reshape(B * T, C * n)
        _, alpha, beta = self.attn_params
        _, part = fm.combine_project(None, None, x, None, self.phi4_attn)
        h, H_post, H_res = fm.mix_aggregate_norm(part, x, alpha, beta, self.w_attn, self.eps_attn)
        y = self.attention(h.view(B, T, C))

        _, alpha, beta = self.mlp_params
        x, part = fm.combine_project(y.reshape(B * T, C), H_post, x, H_res, self.phi4_mlp)
        h, H_post, H_res = fm.mix_aggregate_norm(part, x, alpha, beta, self.w_mlp, self.eps_mlp)
        y = self.base.mlp(h.view(B, T, C))

        out = self.te.mhc_fused_expand_combine(y, None, H_post.view(B, T, n),
                                               x.view(B, T, C, n), H_res.view(B, T, n, n), n)
        return out


def cuda_graph(fn):
    """Capture fn() once (after warm-up / autotuning) and return a replay function."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()

    def replay():
        g.replay()
        return out

    return replay


def no_mhc_forward(base, h):
    """Same attention + MLP, plain pre-norm residual on one stream (B, T, C)."""
    T = h.shape[1]
    mask = nn.Transformer.generate_square_subsequent_mask(T, device=h.device, dtype=h.dtype)
    a = base.input_layernorm(h)
    h = h + base.mhsa(a, a, a, need_weights=False, is_causal=True, attn_mask=mask)[0]
    return h + base.mlp(base.post_attention_layernorm(h))


def softmax_sinkhorn(mat, iters=20, eps=1e-6):
    mat = F.softmax(mat.float(), dim=-1) + eps
    mat = mat / mat.sum(dim=-2, keepdim=True)
    for _ in range(iters - 1):
        mat = mat / mat.sum(dim=-1, keepdim=True)
        mat = mat / mat.sum(dim=-2, keepdim=True)
    return mat


def run_case(B, T, C, heads, ffn, dtype, args, te, bm, rows):
    torch.manual_seed(0)
    base = bm.mHCDecoderLayer(C, N, heads, ffn).cuda().to(dtype).eval()
    x = torch.randn(B, T, C, N, device="cuda", dtype=dtype)   # TE layout (B, T, C, n)
    x_naive = x.permute(0, 1, 3, 2).contiguous()               # Stephen's layout (B, T, n, C)
    h1 = torch.randn(B, T, C, device="cuda", dtype=dtype)

    fix_layer = bm.mHCDecoderLayer(C, N, heads, ffn).cuda().to(dtype).eval()
    fix_layer.load_state_dict(base.state_dict())
    fix_layer.sinkhorn_knopp = lambda m: softmax_sinkhorn(m, fix_layer.sk_iterations).to(m.dtype)

    # build each wrapper once, so weight packing is not inside the timed call
    tri_layer = MHCLayer(base, TETritonMHC(te)) if te else None
    fused_layer = FusedMHCLayer(base, te) if te else None
    ref_layer = MHCLayer(base, TERefMHC(bm))
    versions = {
        "te_triton": (lambda: tri_layer(x)) if te else None,
        "fused": (lambda: fused_layer(x)) if te else None,
        "te_ref": lambda: ref_layer(x),
        "naive": lambda: base(x_naive).permute(0, 1, 3, 2),
        "naive_fix": lambda: fix_layer(x_naive).permute(0, 1, 3, 2),
        "no_mhc": lambda: no_mhc_forward(base, h1),
    }

    for name in args.skip:
        versions.pop(name, None)
    for name in args.graph:
        versions[f"{name}_graph"] = ("graph", versions.get(name))

    with torch.no_grad():
        ref = versions["te_ref"]().float()
        for name, fn in versions.items():
            row = dict(B=B, T=T, C=C, version=name)
            if fn is None:
                row["error"] = "TE not loaded"
                rows.append(row)
                continue
            try:
                if isinstance(fn, tuple):
                    if fn[1] is None:
                        raise RuntimeError("base version not available")
                    fn = cuda_graph(fn[1])
                out = fn()
                torch.cuda.synchronize()
                if not name.startswith("no_mhc"):
                    err = (out.float() - ref).abs()
                    row["max_err"] = err.max().item()
                    row["mean_err"] = err.mean().item()
                row["ms"] = triton.testing.do_bench(fn, warmup=args.warmup, rep=args.rep,
                                                    return_mode="median")
            except Exception as e:  # keep going: one broken version must not hide the others
                row["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
            rows.append(row)
            print(row, flush=True)
    del base, fix_layer
    torch.cuda.empty_cache()


def summarize(rows):
    print("\n| B | T | C | version | ms | vs te_triton | max_err vs te_ref | mean_err |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if "error" in r:
            print(f"| {r['B']} | {r['T']} | {r['C']} | {r['version']} | ERROR: {r['error']} | | | |")
            continue
        tri = next((q for q in rows if q["version"] == "te_triton" and "ms" in q
                    and (q["B"], q["T"], q["C"]) == (r["B"], r["T"], r["C"])), None)
        rel = f"{r['ms'] / tri['ms']:.2f}x" if tri else ""
        me = f"{r['max_err']:.2e}" if "max_err" in r else ""
        mn = f"{r['mean_err']:.2e}" if "mean_err" in r else ""
        print(f"| {r['B']} | {r['T']} | {r['C']} | {r['version']} | {r['ms']:.3f} | {rel} | {me} | {mn} |")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, nargs="+", default=[1024, 4096])
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 2048], help="C, model width per stream")
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--ffn-mult", type=int, default=4)
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--rep", type=int, default=100)
    p.add_argument("--graph", nargs="*", default=["te_triton", "fused", "no_mhc"],
                   help="versions to also time as a CUDA Graph")
    p.add_argument("--skip", nargs="*", default=[], help="versions to skip, e.g. naive naive_fix")
    p.add_argument("--te-root", default=os.path.join(here, "TransformerEngine"))
    args = p.parse_args()

    assert torch.cuda.is_available(), "needs a GPU"
    print(f"# {torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__}")

    te = None
    try:
        te = load_te_mhc(args.te_root)
    except Exception as e:
        print(f"# TE import failed: {e}", file=sys.stderr)
    import benchmark as bm  # Stephen's file; its TE import resolves to the module loaded above

    rows = []
    for C in args.hidden:
        for T in args.seq:
            run_case(args.batch, T, C, C // args.head_dim, args.ffn_mult * C, torch.bfloat16,
                     args, te, bm, rows)
    summarize(rows)


if __name__ == "__main__":
    main()
