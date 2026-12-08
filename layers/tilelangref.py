"""
TileKernels' PyTorch mHC implementation inside the shared decoder layer (no custom kernels).

The mHC steps are TileKernels' own PyTorch reference operators (tile_kernels/torch/mhc.py):
  mhc_pre_norm_fn_ref      RMS-normalised projection  x . fn^T * rsqrt(mean(x^2) + eps)
  mhc_pre_split_mixes_ref  scale + bias, pre = sigmoid + pre_eps, post = sigmoid * 2, comb = res
  sinkhorn_normalize_ref   softmax + alternating row / column normalisation (with eps)
  mhc_pre_apply_mix_ref    aggregate the n streams with pre
  mhc_post_ref             post * f + comb^T x
The residual stream uses TileKernels' layout (B, T, n, C).
"""
import torch
import torch.nn as nn

from tile_kernels.torch.mhc import (
    mhc_post_ref,
    mhc_pre_apply_mix_ref,
    mhc_pre_norm_fn_ref,
    mhc_pre_split_mixes_ref,
    sinkhorn_normalize_ref,
)

from .common import LayerConfig, SharedSublayers, mhc_rows

# TileKernels conventions (the defaults of its tests / DeepSeek's recipe)
RMS_EPS = 1e-6
PRE_EPS = 1e-6
SINKHORN_EPS = 1e-6
POST_MULT = 2.0


class TileKernelsMHCParams:
    """Mixin: fp32 mHC parameters in TileKernels' naming (fn, scale, base) for both sublayers."""

    def _init_mhc_params(self, cfg):
        n, C = cfg.n_channels, cfg.hidden_dim
        N = mhc_rows(n)
        for tag in ("attn", "mlp"):
            self.register_parameter(f"fn_{tag}", nn.Parameter(torch.zeros(N, n * C)))
            self.register_parameter(f"scale_{tag}", nn.Parameter(torch.zeros(3)))
            self.register_parameter(f"base_{tag}", nn.Parameter(torch.zeros(N)))

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        for name, p in self.named_parameters():
            if name.startswith(("fn_", "scale_", "base_")) and p.dtype != torch.float32:
                p.data = p.data.float()
        return self

    @torch.no_grad()
    def load_canonical(self, canon):
        self.load_state_dict(canon["shared"], strict=False)
        for tag in ("attn", "mlp"):
            getattr(self, f"fn_{tag}").copy_(canon[tag]["phi"])
            getattr(self, f"scale_{tag}").copy_(canon[tag]["alpha"])
            getattr(self, f"base_{tag}").copy_(canon[tag]["beta"])
        return self


class mHCDecoderLayerTileLangRef(TileKernelsMHCParams, SharedSublayers):
    layout = "BTnC"
    supports_n = None

    def __init__(self, cfg: LayerConfig):
        super().__init__(cfg)
        self._init_mhc_params(cfg)

    def mhc_block(self, x, tag, norm, sublayer):
        n = x.shape[-2]
        fn, scale, base = (getattr(self, f"{p}_{tag}") for p in ("fn", "scale", "base"))
        mixes = mhc_pre_norm_fn_ref(x, fn, None, RMS_EPS)                       # (B, T, N) fp32
        pre, post, comb = mhc_pre_split_mixes_ref(mixes, scale, base, n, POST_MULT, PRE_EPS)
        comb = sinkhorn_normalize_ref(comb, self.cfg.sk_iterations, SINKHORN_EPS)
        h = mhc_pre_apply_mix_ref(x, pre)                                       # (B, T, C)
        f = sublayer(norm(h))
        return mhc_post_ref(f, x, post, comb)

    def forward(self, x):
        x = self.mhc_block(x, "attn", self.input_layernorm, self.self_attn)
        return self.mhc_block(x, "mlp", self.post_attention_layernorm, self.mlp)
