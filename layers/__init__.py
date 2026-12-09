"""
mHC decoder layer implementations. Each class takes a LayerConfig, is loaded from canonical weights
with .load_canonical(make_canonical_layer(cfg)), and runs on the residual stream in its `layout`.

Imports are lazy so a missing backend (TransformerEngine / TileKernels) only disables its layers.
"""
import importlib

from .common import LayerConfig, MHCStack, NoMHCDecoderLayer, make_canonical_layer, to_layout, from_layout

_REGISTRY = {
    # name           (module,              class)                          role
    "manual":        ("manual",            "mHCDecoderLayerManual"),       # base, no kernels
    "nvidiaref":     ("nvidiaref",         "mHCDecoderLayerNvidiaRef"),    # base, no kernels
    "tilelangref":   ("tilelangref",       "mHCDecoderLayerTileLangRef"),  # base, no kernels
    "triton":        ("triton_mHClayer",   "mHCDecoderLayerTriton"),       # TE Triton kernels
    "tilelang":      ("tilelang_mHClayer", "mHCDecoderLayerTileLang"),     # TileKernels kernels
    "triton_fused":  ("triton_fused",      "mHCDecoderLayerTritonFused"),  # ours, fused
    "triton_fused_v1": ("triton_fused",    "mHCDecoderLayerTritonFusedV1"),  # ours, 3-kernel forward
}

IMPLEMENTATIONS = list(_REGISTRY)


def get_layer_class(name):
    if name == "no_mhc":
        return NoMHCDecoderLayer
    module, cls = _REGISTRY[name]
    return getattr(importlib.import_module(f".{module}", __name__), cls)


def build_layer(name, cfg, canon, device="cuda", dtype=None):
    import torch

    cls = get_layer_class(name)
    if name == "manual":
        layer = cls(cfg.hidden_dim, cfg.n_channels, cfg=cfg)
    else:
        layer = cls(cfg)
    layer = layer.to(device=device, dtype=dtype or torch.bfloat16)
    return layer.load_canonical(canon)


def build_stack(name, cfg, canons, device="cuda", dtype=None):
    layers = [build_layer(name, cfg, c, device, dtype) for c in canons]
    cls = get_layer_class(name)
    if hasattr(cls, "make_stack"):  # the fused layer links neighbouring layers
        return cls.make_stack(layers)
    return MHCStack(layers)


def mHCDecoderLayerManual(*args, **kwargs):  # backwards-compatible name used by benchmark.py
    from .manual import mHCDecoderLayerManual as cls

    return cls(*args, **kwargs)
