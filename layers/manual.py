"""
Stephen's manual PyTorch mHC decoder layer (no custom kernels).

Changes from the original version, for the layer-level benchmark:
  * attention / MLP / pre-norms come from layers/common.py (SDPA causal attention + SwiGLU), shared
    with the other non-fused layers, instead of nn.MultiheadAttention + a biased SwiGLU;
  * mHC parameters stay fp32 while activations are bf16, so the mHC RMSNorm / projections run on
    x.float() and the aggregated / combined results are cast back to the activation dtype;
  * load_canonical() copies the shared canonical weights in (see layers/common.py).
The mHC math itself (separate pre / post / res projections, softmax + alternating Sinkhorn) is
unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import LayerConfig, SharedSublayers


class mHCDecoderLayerManual(SharedSublayers):
    layout = "BTnC"
    supports_n = None  # any n

    def __init__(self, hidden_dim, n_channels, n_heads=None, ffn_dim=None, sk_iterations=20, cfg=None):
        if cfg is None:
            cfg = LayerConfig(hidden_dim, n_channels, sk_iterations=sk_iterations)
            if n_heads is not None:
                cfg.head_dim = hidden_dim // n_heads
            if ffn_dim is not None:
                cfg.ffn_mult = ffn_dim // hidden_dim
        super().__init__(cfg)
        self.hidden_dim = hidden_dim = cfg.hidden_dim
        self.n_channels = n_channels = cfg.n_channels
        self.sk_iterations = cfg.sk_iterations

        self.mhc_norm_attn = nn.RMSNorm(hidden_dim*n_channels, 1e-6, False)
        self.mhc_norm_mlp = nn.RMSNorm(hidden_dim*n_channels, 1e-6, False)

        self.proj_res_attn = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels*n_channels), True)
        self.alpha_res_attn = nn.Parameter(0.01*torch.ones(1), True)
        self.b_res_attn = nn.Parameter(torch.zeros(n_channels*n_channels), True)

        self.proj_pre_attn = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels), True)
        self.alpha_pre_attn = nn.Parameter(0.01*torch.ones(1), True)
        self.b_pre_attn = nn.Parameter(torch.zeros(n_channels), True)

        self.proj_post_attn = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels), True)
        self.alpha_post_attn = nn.Parameter(0.01*torch.ones(1), True)
        self.b_post_attn = nn.Parameter(torch.zeros(n_channels), True)

        self.proj_res_mlp = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels*n_channels), True)
        self.alpha_res_mlp = nn.Parameter(0.01*torch.ones(1), True)
        self.b_res_mlp = nn.Parameter(torch.zeros(n_channels*n_channels), True)

        self.proj_pre_mlp = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels), True)
        self.alpha_pre_mlp = nn.Parameter(0.01*torch.ones(1), True)
        self.b_pre_mlp = nn.Parameter(torch.zeros(n_channels), True)

        self.proj_post_mlp = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels), True)
        self.alpha_post_mlp = nn.Parameter(0.01*torch.ones(1), True)
        self.b_post_mlp = nn.Parameter(torch.zeros(n_channels), True)

    def _apply(self, fn, recurse=True):
        # keep the mHC parameters in fp32 when the module is cast to bf16
        super()._apply(fn, recurse)
        for name, p in self.named_parameters():
            if name.startswith(("proj_", "alpha_", "b_")) and p.dtype != torch.float32:
                p.data = p.data.float()
        return self

    @torch.no_grad()
    def load_canonical(self, canon):
        self.load_state_dict(canon["shared"], strict=False)
        n = self.n_channels
        for tag in ("attn", "mlp"):
            phi, alpha, beta = canon[tag]["phi"], canon[tag]["alpha"], canon[tag]["beta"]
            getattr(self, f"proj_pre_{tag}").copy_(phi[:n].T)
            getattr(self, f"proj_post_{tag}").copy_(phi[n:2 * n].T)
            getattr(self, f"proj_res_{tag}").copy_(phi[2 * n:].T)
            getattr(self, f"alpha_pre_{tag}").copy_(alpha[0:1])
            getattr(self, f"alpha_post_{tag}").copy_(alpha[1:2])
            getattr(self, f"alpha_res_{tag}").copy_(alpha[2:3])
            getattr(self, f"b_pre_{tag}").copy_(beta[:n])
            getattr(self, f"b_post_{tag}").copy_(beta[n:2 * n])
            getattr(self, f"b_res_{tag}").copy_(beta[2 * n:])
        return self

    def sinkhorn_knopp(self, mat: torch.Tensor):

        mat = F.softmax(mat, dim=-1) + 1e-6
        mat = mat / mat.sum(dim=-2, keepdim=True)
        for _ in range(self.sk_iterations-1):
            mat = mat / mat.sum(dim=-2, keepdim=True)    # column normalization
            mat = mat / mat.sum(dim=-1, keepdim=True)    # row normalization

        return mat

    def forward(self, hidden_state: torch.Tensor):
        residual = hidden_state
        B, T, N, D = hidden_state.shape
        dtype = hidden_state.dtype

        # handle attention
        hidden_state_flat = self.mhc_norm_attn(hidden_state.reshape(B,T,-1).float())
        H_pre_attn = nn.functional.sigmoid(hidden_state_flat @ self.proj_pre_attn * self.alpha_pre_attn + self.b_pre_attn)
        H_post_attn = 2* nn.functional.sigmoid(hidden_state_flat @ self.proj_post_attn * self.alpha_post_attn + self.b_post_attn)
        H_res_attn = (hidden_state_flat @ self.proj_res_attn * self.alpha_res_attn + self.b_res_attn).reshape(B, T, N, N)
        H_res_attn = self.sinkhorn_knopp(H_res_attn)

        hidden_state = self.input_layernorm((H_pre_attn.unsqueeze(-1) * hidden_state).sum(dim=-2).to(dtype))
        hidden_state = self.self_attn(hidden_state).unsqueeze(-2) * H_post_attn.unsqueeze(-1)

        hidden_state = residual = (H_res_attn.transpose(-1,-2) @ residual.float() + hidden_state).to(dtype)


        # handle mHC with MLP
        hidden_state_flat = self.mhc_norm_mlp(hidden_state.reshape(B,T,-1).float())
        H_pre_mlp = nn.functional.sigmoid(hidden_state_flat @ self.proj_pre_mlp * self.alpha_pre_mlp + self.b_pre_mlp)
        H_post_mlp = 2* nn.functional.sigmoid(hidden_state_flat @ self.proj_post_mlp * self.alpha_post_mlp + self.b_post_mlp)
        H_res_mlp = (hidden_state_flat @ self.proj_res_mlp * self.alpha_res_mlp + self.b_res_mlp).reshape(B, T, N, N)
        H_res_mlp = self.sinkhorn_knopp(H_res_mlp)

        hidden_state = self.post_attention_layernorm((H_pre_mlp.unsqueeze(-1) * hidden_state).sum(dim=-2).to(dtype))
        hidden_state = self.mlp(hidden_state).unsqueeze(-2) * H_post_mlp.unsqueeze(-1)

        hidden_state = (H_res_mlp.transpose(-1,-2) @ residual.float() + hidden_state).to(dtype)

        return hidden_state
