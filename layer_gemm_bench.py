"""
One mHC decoder layer (attention + SwiGLU MLP, n = 4 streams), forward, with mHC fused progressively
deeper into the layer. Decode (1 new token per sequence, KV cache) and prefill (causal, no cache).

Versions (same weights, same attention / SwiGLU code; only mHC and the GEMMs around it change):
  no_mhc  : plain pre-norm residual on one stream (cost floor; cuBLAS GEMMs)
  te_ref  : TE's PyTorch reference mHC ops + cuBLAS (ground truth for errors)
  te      : TE's Triton mHC kernels + cuBLAS                     (~6 mHC kernels per boundary)
  L1      : K1 + K2 (fused_mhc.py) + cuBLAS                      (2 per boundary)
  L1_tri  : L1 with our plain Triton GEMM instead of cuBLAS      (isolates our GEMM's quality)
  L1sk    : L1 with the o_proj / down GEMMs as split-K partials (gemm_mhc.splitk_partials), reduced
            (+ bias) inside K1: no cuBLAS splitKreduce kernel   (decode, M <= 64; else L1)
  L2      : o_proj / down GEMMs with combine + projection in the epilogue, then K2   (1 per boundary)
  L3      : L2's epilogue (+ Gram) -> tiny coef kernel -> QKV / up / gate GEMMs with aggregate + RMSNorm
            in the prologue                                       (1 tiny kernel per boundary)
  L4      : post-mix (postmix.py): residual stream-major, QKV / up+gate are cuBLAS GEMMs over 4M rows
            (x_i @ W'^T for all 4 streams, W' = W diag(norm w)), then a mix kernel sum_i coef_i Y_i
            (+ SwiGLU); stream-major K1 with Gram partials + a coef kernel between
  L4f     : L4 with the coef kernel fused into K1 (last program of each row block finishes the rows)
  L5      : L1sk with K2 fused into the QKV / up / gate GEMMs' prologue (gemm_mhc.prologue_linear):
            K1 -> GEMM per boundary, no K2   (decode, M <= 32; else L1sk). Correct, but slower.
  *_graph : the same, captured in a CUDA Graph (how decode is served in practice)

Steady state: a layer starts from the residual x and the projection partials of x (in a model they
come from the previous layer's last epilogue) and ends with the new residual (+ partials for the next
layer). te / te_ref start with the projection instead and end with the combine: same work.
Every version's output residual is compared with te_ref.
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F
import triton

import fused_mhc as fm
import gemm_mhc as gm
import postmix as pm
from bench_kernels import load_te_mhc
from layer_bench import TERefMHC, TETritonMHC, cuda_graph, pack_mhc_params

N = 4


class Layer:
    def __init__(self, base, head_dim):
        mha, mlp = base.mhsa, base.mlp
        self.C = base.hidden_dim
        self.H = self.C // head_dim
        self.d = head_dim
        self.Wqkv = mha.in_proj_weight.detach().contiguous()
        self.Wo = mha.out_proj.weight.detach().contiguous()
        self.bo = None if mha.out_proj.bias is None else mha.out_proj.bias.detach()
        self.Wa, self.ba = mlp.upact.weight.detach().contiguous(), mlp.upact.bias.detach()
        self.Wg, self.bg = mlp.upgate.weight.detach().contiguous(), mlp.upgate.bias.detach()
        self.Wd, self.bd = mlp.down.weight.detach().contiguous(), mlp.down.bias.detach()
        self.n1, self.e1 = base.input_layernorm.weight.detach(), base.input_layernorm.eps
        self.n2, self.e2 = base.post_attention_layernorm.weight.detach(), base.post_attention_layernorm.eps
        self.pa = pack_mhc_params(base, "attn")  # (phi, alpha, beta), TE layout
        self.pm = pack_mhc_params(base, "mlp")
        self.phi4_a = fm.prep_phi(self.pa[0])
        self.phi4_m = fm.prep_phi(self.pm[0])
        # level 4: RMSNorm weights folded into the following GEMM, up and gate in one GEMM
        self.Wqkv_f = pm.fold_norm(self.Wqkv, self.n1)
        self.Wag_f = torch.cat([pm.fold_norm(self.Wa, self.n2), pm.fold_norm(self.Wg, self.n2)]).contiguous()
        self.bag = torch.cat([self.ba, self.bg]).contiguous()

    # shared pieces ---------------------------------------------------------------------------
    def attn(self, qkv, B, T, cache):
        q, k, v = qkv.view(B, T, 3, self.H, self.d).permute(2, 0, 3, 1, 4)
        if cache is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:  # decode: write this token's k, v into the last cache slot, attend over the cache
            Kc, Vc = cache
            Kc[:, :, -1:].copy_(k)
            Vc[:, :, -1:].copy_(v)
            o = F.scaled_dot_product_attention(q, Kc, Vc)
        return o.transpose(1, 2).reshape(B * T, self.C)

    @staticmethod
    def swiglu(a, g):
        return a * F.silu(g)


def make_versions(L, te, bm, B, T, cache, sm=None):
    C, M = L.C, B * T
    lin = F.linear
    tlin = gm.linear

    def unfused(ops):
        def run(x, part_in=None):
            xv = x.view(B, T, C, N)
            h, Hp, Hr = ops.pre(xv, *L.pa)
            h = F.rms_norm(h.reshape(M, C), (C,), L.n1, L.e1)
            y = lin(L.attn(lin(h, L.Wqkv), B, T, cache), L.Wo, L.bo)
            xv = ops.post(y.view(B, T, C), Hp, xv, Hr)
            h, Hp, Hr = ops.pre(xv, *L.pm)
            h = F.rms_norm(h.reshape(M, C), (C,), L.n2, L.e2)
            y = lin(L.swiglu(lin(h, L.Wa, L.ba), lin(h, L.Wg, L.bg)), L.Wd, L.bd)
            return ops.post(y.view(B, T, C), Hp, xv, Hr).reshape(M, N * C)
        return run

    def level1(gemm):
        def run(x, part):
            _, al, be = L.pa
            h, Hp, Hr = fm.mix_aggregate_norm(part[:2], x, al, be, L.n1, L.e1)
            y = gemm(L.attn(gemm(h, L.Wqkv), B, T, cache), L.Wo, L.bo)
            x, p = fm.combine_project(y, Hp, x, Hr, L.phi4_m)
            _, al, be = L.pm
            h, Hp, Hr = fm.mix_aggregate_norm(p, x, al, be, L.n2, L.e2)
            y = gemm(L.swiglu(gemm(h, L.Wa, L.ba), gemm(h, L.Wg, L.bg)), L.Wd, L.bd)
            x, _ = fm.combine_project(y, Hp, x, Hr, L.phi4_a)  # next layer's projection
            return x
        return run

    def level1_splitk(x, part):
        # L1 with the o_proj / down GEMMs' split-K reduction (+ bias) done inside K1 (decode only;
        # with more rows than gm.SPLITK_MAX_M it is plain L1)
        def gemm_into_k1(a, w, b):
            if a.shape[0] <= gm.SPLITK_MAX_M:
                return gm.splitk_partials(a, w), b
            return lin(a, w, b), None
        _, al, be = L.pa
        h, Hp, Hr = fm.mix_aggregate_norm(part[:2], x, al, be, L.n1, L.e1)
        y, b = gemm_into_k1(L.attn(lin(h, L.Wqkv), B, T, cache), L.Wo, L.bo)
        x, p = fm.combine_project(y, Hp, x, Hr, L.phi4_m, y_bias=b)
        _, al, be = L.pm
        h, Hp, Hr = fm.mix_aggregate_norm(p, x, al, be, L.n2, L.e2)
        y, b = gemm_into_k1(L.swiglu(lin(h, L.Wa, L.ba), lin(h, L.Wg, L.bg)), L.Wd, L.bd)
        x, _ = fm.combine_project(y, Hp, x, Hr, L.phi4_a, y_bias=b)  # next layer's projection
        return x

    def level5(x, part):
        # L1sk with K2 fused into the next GEMM's prologue (gm.prologue_linear): per boundary
        # K1 -> GEMM instead of K1 -> K2 -> GEMM. Decode only (M <= gm.PROLOGUE_MAX_M), else L1sk.
        if M > gm.PROLOGUE_MAX_M:
            return level1_splitk(x, part)
        _, al, be = L.pa
        q, (Hp, Hr) = gm.prologue_linear(x, part, al, be, L.n1, L.e1, L.Wqkv)
        y = gm.splitk_partials(L.attn(q, B, T, cache), L.Wo)
        x, p = fm.combine_project(y, Hp, x, Hr, L.phi4_m, y_bias=L.bo)
        _, al, be = L.pm
        a, (Hp, Hr) = gm.prologue_linear(x, p, al, be, L.n2, L.e2, L.Wa, L.ba)
        g = gm.prologue_linear(x, p, al, be, L.n2, L.e2, L.Wg, L.bg, coefs=False)
        y = gm.splitk_partials(L.swiglu(a, g), L.Wd)
        x, _ = fm.combine_project(y, Hp, x, Hr, L.phi4_a, y_bias=L.bd)  # next layer's projection
        return x

    def level2(x, part):
        _, al, be = L.pa
        h, Hp, Hr = fm.mix_aggregate_norm(part[:2], x, al, be, L.n1, L.e1)
        o = L.attn(lin(h, L.Wqkv), B, T, cache)
        x, p = gm.gemm_combine_project(o, L.Wo, L.bo, Hp, x, Hr, L.phi4_m)
        _, al, be = L.pm
        h, Hp, Hr = fm.mix_aggregate_norm(p[:2], x, al, be, L.n2, L.e2)
        m = L.swiglu(lin(h, L.Wa, L.ba), lin(h, L.Wg, L.bg))
        x, _ = gm.gemm_combine_project(m, L.Wd, L.bd, Hp, x, Hr, L.phi4_a)
        return x

    def level3(x, part):
        _, al, be = L.pa
        coef, Hp, Hr = gm.mhc_coef(part, al, be, C, L.e1)
        o = L.attn(gm.gemm_prologue(x, coef, L.n1, L.Wqkv), B, T, cache)
        x, p = gm.gemm_combine_project(o, L.Wo, L.bo, Hp, x, Hr, L.phi4_m)
        _, al, be = L.pm
        coef, Hp, Hr = gm.mhc_coef(p, al, be, C, L.e2)
        m = L.swiglu(gm.gemm_prologue(x, coef, L.n2, L.Wa, L.ba), gm.gemm_prologue(x, coef, L.n2, L.Wg, L.bg))
        x, _ = gm.gemm_combine_project(m, L.Wd, L.bd, Hp, x, Hr, L.phi4_a)
        return x

    def level4(fused):
        _, al_a, be_a = L.pa
        _, al_m, be_m = L.pm

        def run(x_unused=None, part_unused=None):
            xs = sm["xs"]  # stream-major residual of the same x
            if fused:  # coef / H_post / H_res came from the previous layer's last K1
                c, Hp, Hr = sm["state"]
            else:
                c, Hp, Hr = pm.coef(sm["part"], al_a, be_a, C, L.e1)
            o = L.attn(pm.mix(pm.gemm4(xs, L.Wqkv_f), c), B, T, cache)
            y = lin(o, L.Wo, L.bo)
            if fused:
                xs, _, (c, Hp, Hr) = pm.combine_project_sm(y, Hp, xs, Hr, L.phi4_m, (al_m, be_m, L.e2))
            else:
                xs, p, _ = pm.combine_project_sm(y, Hp, xs, Hr, L.phi4_m)
                c, Hp, Hr = pm.coef(p, al_m, be_m, C, L.e2)
            m = pm.mix(pm.gemm4(xs, L.Wag_f), c, L.bag, swiglu=True)
            y = lin(m, L.Wd, L.bd)
            # next layer's projection (and, fused, its coef)
            xs, _, _ = pm.combine_project_sm(y, Hp, xs, Hr, L.phi4_a, (al_a, be_a, L.e1) if fused else None)
            return xs
        run.stream_major = True
        return run

    def no_mhc(x1):
        h = F.rms_norm(x1, (C,), L.n1, L.e1)
        x1 = x1 + lin(L.attn(lin(h, L.Wqkv), B, T, cache), L.Wo, L.bo)
        h = F.rms_norm(x1, (C,), L.n2, L.e2)
        return x1 + lin(L.swiglu(lin(h, L.Wa, L.ba), lin(h, L.Wg, L.bg)), L.Wd, L.bd)

    v = {"te_ref": unfused(TERefMHC(bm)), "no_mhc": no_mhc}
    if te is not None:
        v["te"] = unfused(TETritonMHC(te))
        v["L1"] = level1(lin)
        v["L1_tri"] = level1(tlin)
        v["L1sk"] = level1_splitk
        v["L5"] = level5
        v["L2"] = level2
        v["L3"] = level3
        if sm is not None:
            v["L4"] = level4(False)
            v["L4f"] = level4(True)
    return v


def categorize(name):
    n = name.lower()
    if "_mhc_gemm" in n:
        return "fused GEMM"
    # before GEMM: flash / mem-efficient attention kernel names contain "cutlass" too
    if any(s in n for s in ("flash", "fmha", "attention", "sdpa", "efficient")):
        return "attention"
    if any(s in n for s in ("gemm", "cutlass", "cublas", "sm80_", "sm90_", "ampere_", "hopper", "nvjet",
                            "matmul", "_tn_", "_nt_")):
        return "GEMM"
    if any(s in n for s in ("mhc", "combine", "sinkhorn", "aggregate", "projection", "_mix", "_scale",
                            "coef")):
        return "mHC"
    return "other"


def profile_breakdown(name, fn, iters=20):
    """GPU time per category for one call of fn (eager), from the CUDA kernel trace."""
    from torch.profiler import ProfilerActivity, profile
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    cats, count = {}, 0
    for e in prof.key_averages():
        t = getattr(e, "device_time_total", None)
        if t is None:
            t = getattr(e, "cuda_time_total", 0)
        if not t:
            continue
        c = categorize(e.key)
        cats[c] = cats.get(c, 0.0) + t / iters
        count += e.count
    total = sum(cats.values())
    return dict(version=name, gpu_us=total, kernels=count / iters, **{k: v for k, v in cats.items()})


def run_case(mode, B, T, S, C, args, te, bm, rows, prof_rows):
    torch.manual_seed(0)
    base = bm.mHCDecoderLayer(C, N, C // args.head_dim, args.ffn_mult * C).cuda().bfloat16().eval()
    L = Layer(base, args.head_dim)
    M = B * T
    x = torch.randn(M, N * C, device="cuda", dtype=torch.bfloat16)
    x1 = torch.randn(M, C, device="cuda", dtype=torch.bfloat16)
    cache = None
    if mode == "decode":
        shape = (B, L.H, S, args.head_dim)
        cache = (torch.randn(shape, device="cuda", dtype=torch.bfloat16),
                 torch.randn(shape, device="cuda", dtype=torch.bfloat16))
    part = gm.exact_partials(x, L.pa[0])
    sm = dict(xs=pm.to_stream_major(x), part=part)
    sm["state"] = pm.coef(part, L.pa[1], L.pa[2], C, L.e1)  # what the previous layer's fused K1 leaves
    versions = make_versions(L, te, bm, B, T, cache, sm)
    calls = {k: ((lambda f=f: f(x1)) if k == "no_mhc" else (lambda f=f: f(x, part)))
             for k, f in versions.items() if k not in args.skip}
    stream_major = {k for k, f in versions.items() if getattr(f, "stream_major", False)}

    with torch.no_grad():
        ref = calls["te_ref"]().float()
        todo = list(calls.items()) + [(f"{k}_graph", ("graph", calls[k])) for k in args.graph if k in calls]
        for name, fn in todo:
            row = dict(mode=mode, B=B, T=T, S=S if cache else "", C=C, version=name)
            try:
                if isinstance(fn, tuple):
                    fn = cuda_graph(fn[1])
                out = fn()
                torch.cuda.synchronize()
                if name.split("_graph")[0] in stream_major:
                    out = pm.from_stream_major(out)
                if not name.startswith("no_mhc"):
                    row["max_err"] = (out.float() - ref).abs().max().item()
                row["us"] = 1e3 * triton.testing.do_bench(fn, warmup=args.warmup, rep=args.rep,
                                                          return_mode="median")
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
            rows.append(row)
            print(row, flush=True)
        if args.profile:
            for name in args.profile:
                if name in calls:
                    p = profile_breakdown(name, calls[name])
                    p.update(mode=mode, B=B, T=T, C=C)
                    prof_rows.append(p)
                    print("profile", p, flush=True)
    del base, L, versions, calls
    torch.cuda.empty_cache()


def summarize(rows, prof_rows):
    print("\n| mode | B | T | KV | C | version | us | vs te | vs te_graph | mHC overhead vs no_mhc | max_err |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        key = (r["mode"], r["B"], r["T"], r["C"])
        same = {q["version"]: q for q in rows if (q["mode"], q["B"], q["T"], q["C"]) == key and "us" in q}
        if "error" in r:
            print(f"| {r['mode']} | {r['B']} | {r['T']} | {r['S']} | {r['C']} | {r['version']} | ERROR {r['error']} |||||")
            continue
        te_t = same.get("te", {}).get("us")
        teg = same.get("te_graph", {}).get("us")
        floor = same.get("no_mhc_graph" if r["version"].endswith("_graph") else "no_mhc", {}).get("us")
        rel = f"{r['us'] / te_t:.2f}x" if te_t else ""
        relg = f"{r['us'] / teg:.2f}x" if teg else ""
        over = f"{100 * (r['us'] / floor - 1):+.0f}%" if floor and not r["version"].startswith("no_mhc") else ""
        err = f"{r['max_err']:.1e}" if "max_err" in r else ""
        print(f"| {r['mode']} | {r['B']} | {r['T']} | {r['S']} | {r['C']} | {r['version']} | {r['us']:.1f} "
              f"| {rel} | {relg} | {over} | {err} |")
    if prof_rows:
        cats = ["GEMM", "fused GEMM", "attention", "mHC", "other"]
        print("\n## GPU time breakdown per layer call (eager, us)\n")
        print("| mode | B | T | C | version | kernels | total | " + " | ".join(cats) + " |")
        print("|---|---|---|---|---|---|---|" + "---|" * len(cats))
        for p in prof_rows:
            print(f"| {p['mode']} | {p['B']} | {p['T']} | {p['C']} | {p['version']} | {p['kernels']:.0f} | "
                  f"{p['gpu_us']:.1f} | " + " | ".join(f"{p.get(c, 0):.1f}" for c in cats) + " |")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 2048])
    p.add_argument("--decode-batch", type=int, nargs="*", default=[1, 8, 32, 128])
    p.add_argument("--kv-len", type=int, default=1024)
    p.add_argument("--prefill", type=int, nargs="*", default=[128, 1024], help="T for prefill, B=4")
    p.add_argument("--prefill-batch", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--ffn-mult", type=int, default=4)
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--rep", type=int, default=100)
    p.add_argument("--graph", nargs="*", default=["no_mhc", "te", "L1", "L1sk", "L2", "L3", "L4", "L4f", "L5"])
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--profile", nargs="*", default=["no_mhc", "te", "L1", "L1sk", "L2", "L3", "L4", "L4f", "L5"])
    p.add_argument("--te-root", default=os.path.join(here, "TransformerEngine"))
    args = p.parse_args()

    print(f"# {torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__}")
    te = None
    try:
        te = load_te_mhc(args.te_root)
    except Exception as e:
        print(f"# TE import failed: {e}", file=sys.stderr)
    import benchmark as bm

    rows, prof_rows = [], []
    for C in args.hidden:
        for B in args.decode_batch:
            run_case("decode", B, 1, args.kv_len, C, args, te, bm, rows, prof_rows)
        for T in args.prefill:
            run_case("prefill", args.prefill_batch, T, 0, C, args, te, bm, rows, prof_rows)
    summarize(rows, prof_rows)


if __name__ == "__main__":
    main()
