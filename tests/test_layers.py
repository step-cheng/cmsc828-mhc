"""
Correctness of every mHC decoder layer: output and all gradients vs an fp32 reference.

TE-convention layers (nvidiaref, triton, triton_fused) are compared with nvidiaref in fp32.
TileKernels-convention layers (tilelangref, tilelang) and manual are compared with tilelangref in
fp32. (The two conventions differ only in small epsilons / the Sinkhorn sweep order.)

    python tests/test_layers.py [--impls ...] [--n 4] [--layers 1]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from layers import IMPLEMENTATIONS, LayerConfig, build_stack, from_layout, make_canonical_layer, to_layout  # noqa: E402
from layers.common import phi_from_te  # noqa: E402

REFERENCE = {"nvidiaref": "nvidiaref", "triton": "nvidiaref", "triton_fused": "nvidiaref", "triton_fused_v1": "nvidiaref",
             "tilelangref": "tilelangref", "tilelang": "tilelangref", "manual": "tilelangref"}


def canonical_grads(layer, n):
    """Gradients of one layer in canonical form (independent of the implementation's storage)."""
    out = {}
    for tag in ("attn", "mlp"):
        if hasattr(layer, f"proj_pre_{tag}"):  # manual
            g = lambda name: getattr(layer, f"{name}_{tag}").grad
            out[f"phi_{tag}"] = torch.cat([g("proj_pre").T, g("proj_post").T, g("proj_res").T])
            out[f"alpha_{tag}"] = torch.cat([g("alpha_pre"), g("alpha_post"), g("alpha_res")])
            out[f"beta_{tag}"] = torch.cat([g("b_pre"), g("b_post"), g("b_res")])
        elif hasattr(layer, f"fn_{tag}"):  # TileKernels naming
            out[f"phi_{tag}"] = getattr(layer, f"fn_{tag}").grad
            out[f"alpha_{tag}"] = getattr(layer, f"scale_{tag}").grad
            out[f"beta_{tag}"] = getattr(layer, f"base_{tag}").grad
        else:  # TE naming (TE layout for phi)
            phi_g = getattr(layer, f"phi_{tag}").grad
            out[f"phi_{tag}"] = phi_from_te(phi_g, n) if layer.layout == "BTCn" else phi_g
            out[f"alpha_{tag}"] = getattr(layer, f"alpha_{tag}").grad
            out[f"beta_{tag}"] = getattr(layer, f"beta_{tag}").grad.reshape(-1)
    for name in ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.qkv.weight",
                 "mlp.down.weight"):
        out[name] = layer.get_parameter(name).grad
    return {k: v.float() for k, v in out.items()}


def run(name, cfg, canons, x, gy, dtype):
    stack = build_stack(name, cfg, canons, dtype=dtype)
    xin = to_layout(x.to(dtype), stack.layout).detach().clone().requires_grad_(True)
    y = stack(xin)
    y.backward(to_layout(gy.to(dtype), stack.layout))
    grads = {"y": from_layout(y, stack.layout).float().detach(), "dx": from_layout(xin.grad, stack.layout).float()}
    for i, layer in enumerate(stack.layers):
        grads.update({f"L{i}.{k}": v for k, v in canonical_grads(layer, cfg.n_channels).items()})
    return grads


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impls", nargs="+", default=IMPLEMENTATIONS)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--tol", type=float, default=3e-2, help="max relative L2 error vs the fp32 reference")
    p.add_argument("--alpha-tol", type=float, default=5e-2, help="the same for the scalar alpha gradients")
    args = p.parse_args()

    cfg = LayerConfig(args.hidden, args.n, head_dim=64)
    canons = [make_canonical_layer(cfg, seed=i, realistic=False) for i in range(args.layers)]
    g = torch.Generator(device="cuda").manual_seed(1234)
    x = torch.randn(args.batch, args.seq, cfg.n_channels, cfg.hidden_dim, device="cuda", generator=g)
    gy = torch.randn(x.shape, device="cuda", generator=g)

    refs, failed = {}, []
    for name in args.impls:
        from layers import get_layer_class
        try:
            cls = get_layer_class(name)
        except Exception as e:  # backend not installed
            print(f"[skip] {name}: {type(e).__name__}: {e}")
            continue
        if cls.supports_n is not None and args.n not in cls.supports_n:
            print(f"[skip] {name}: n={args.n} not supported")
            continue
        ref_name = REFERENCE[name]
        if ref_name not in refs:
            refs[ref_name] = run(ref_name, cfg, canons, x, gy, torch.float32)
        got = run(name, cfg, canons, x, gy, torch.bfloat16)
        errs = {k: rel(got[k], refs[ref_name][k]) for k in refs[ref_name]}
        # alpha's gradient is one scalar summed over every token and mix: bf16 rounding of the
        # summands shows up more there (TE's own PyTorch reference reaches 3e-2 at C = 128)
        tol = {k: (args.alpha_tol if ".alpha_" in k else args.tol) for k in errs}
        worst = max(errs, key=lambda k: errs[k] / tol[k])
        ok = all(errs[k] < tol[k] for k in errs)
        failed += [] if ok else [name]
        print(f"[{'ok' if ok else 'FAIL'}] {name:13s} vs {ref_name}(fp32): y {errs['y']:.2e}  dx {errs['dx']:.2e}  "
              f"worst {worst} {errs[worst]:.2e}")
        if not ok:
            for k, v in sorted(errs.items(), key=lambda kv: -kv[1])[:8]:
                print(f"         {k:40s} {v:.2e}")
    if failed:
        sys.exit(f"FAILED: {failed}")


if __name__ == "__main__":
    main()
