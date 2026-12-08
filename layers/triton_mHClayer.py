"""
TransformerEngine's Triton mHC kernels inside the shared decoder layer (kernels, not fused with the
layer).

Each mHC block follows TE's documented recipe:
    layer_input, H_post, H_res = mhc_generate_mix_and_aggregate(x, phi, alpha, beta)
        # = projection -> scale -> sinkhorn -> aggregate, 4 Triton kernels, 4 autograd nodes
    f = sublayer(norm(layer_input))
    x = mhc_fused_expand_combine(f, None, H_post, x, H_res, n)
The attention / MLP / norms are the shared modules. TE only supports n = 4. Residual layout is
TE's (B, T, C, n).
"""
import torch
import torch.nn as nn

from transformer_engine.pytorch.triton.mhc import (
    mhc_fused_expand_combine,
    mhc_generate_mix_and_aggregate,
)

from .common import LayerConfig, SharedSublayers, mhc_rows, phi_to_te


class mHCDecoderLayerTriton(SharedSublayers):
    layout = "BTCn"
    supports_n = (4,)

    def __init__(self, cfg: LayerConfig):
        super().__init__(cfg)
        assert cfg.n_channels == 4, "TransformerEngine's mHC kernels only support n = 4"
        assert cfg.sk_iterations == 20, "mhc_generate_mix_and_aggregate runs 20 Sinkhorn iterations"
        n, C = cfg.n_channels, cfg.hidden_dim
        N = mhc_rows(n)
        for tag in ("attn", "mlp"):
            self.register_parameter(f"phi_{tag}", nn.Parameter(torch.zeros(N, n * C)))
            self.register_parameter(f"alpha_{tag}", nn.Parameter(torch.zeros(3)))
            self.register_parameter(f"beta_{tag}", nn.Parameter(torch.zeros(1, N)))

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        for name, p in self.named_parameters():
            if name.startswith(("phi_", "alpha_", "beta_")) and p.dtype != torch.float32:
                p.data = p.data.float()
        return self

    @torch.no_grad()
    def load_canonical(self, canon):
        self.load_state_dict(canon["shared"], strict=False)
        n = self.cfg.n_channels
        for tag in ("attn", "mlp"):
            getattr(self, f"phi_{tag}").copy_(phi_to_te(canon[tag]["phi"], n))
            getattr(self, f"alpha_{tag}").copy_(canon[tag]["alpha"])
            getattr(self, f"beta_{tag}").copy_(canon[tag]["beta"].view(1, -1))
        return self

    def mhc_block(self, x, tag, norm, sublayer):
        n = x.shape[-1]
        phi, alpha, beta = (getattr(self, f"{p}_{tag}") for p in ("phi", "alpha", "beta"))
        h, H_post, H_res = mhc_generate_mix_and_aggregate(x, phi, alpha, beta)
        f = sublayer(norm(h))
        return mhc_fused_expand_combine(f, None, H_post, x, H_res, n)

    def forward(self, x):
        x = self.mhc_block(x, "attn", self.input_layernorm, self.self_attn)
        return self.mhc_block(x, "mlp", self.post_attention_layernorm, self.mlp)
