"""
Pieces shared by every mHC decoder layer in this package.

* The attention, MLP and RMSNorm modules below are used unchanged by all five non-fused layers
  (manual, nvidiaref, tilelangref, triton_mHClayer, tilelang_mHClayer), so their timings differ
  only in how mHC is computed.
* mHC parameters are kept in one canonical form so every implementation can be loaded with the
  same numbers and checked against the others:
      phi   (2n + n*n, n*C) fp32   rows [pre (n) | post (n) | res (n*n)],
                                    columns index the residual flattened stream-major: i*C + c
      alpha (3,)            fp32   scales for the pre / post / res rows
      beta  (2n + n*n,)     fp32   biases, same row order as phi
  The residual stream x is (B, T, n, C) in the canonical layout; TE-based layers use (B, T, C, n).
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LayerConfig:
    hidden_dim: int        # C: width of one residual stream and of attention / MLP
    n_channels: int = 4    # n: number of mHC residual streams
    head_dim: int = 128
    ffn_mult: int = 4
    sk_iterations: int = 20
    norm_eps: float = 1e-6

    @property
    def n_heads(self):
        return self.hidden_dim // self.head_dim

    @property
    def ffn_dim(self):
        return self.ffn_mult * self.hidden_dim


class CausalSelfAttention(nn.Module):
    """Fused-QKV causal attention on (B, T, C) using PyTorch SDPA (FlashAttention backend)."""

    def __init__(self, hidden_dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, hidden_dim, ffn_dim):
        super().__init__()
        self.gate_up = nn.Linear(hidden_dim, 2 * ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, hidden_dim, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class SharedSublayers(nn.Module):
    """Attention, MLP and their pre-norms. Every layer class inherits these attribute names."""

    def __init__(self, cfg: LayerConfig):
        super().__init__()
        self.cfg = cfg
        self.input_layernorm = nn.RMSNorm(cfg.hidden_dim, eps=cfg.norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_dim, eps=cfg.norm_eps)
        self.self_attn = CausalSelfAttention(cfg.hidden_dim, cfg.n_heads)
        self.mlp = SwiGLU(cfg.hidden_dim, cfg.ffn_dim)

    def shared_state_dict(self):
        prefixes = ("input_layernorm.", "post_attention_layernorm.", "self_attn.", "mlp.")
        return {k: v for k, v in self.state_dict().items() if k.startswith(prefixes)}


def mhc_rows(n):
    return 2 * n + n * n


def make_canonical_mhc(cfg: LayerConfig, generator=None, device="cpu", realistic=True):
    """Random canonical mHC parameters for one sublayer.

    realistic=True uses the usual small init (alpha ~ 0.01, beta = 0: H_res starts near uniform).
    realistic=False uses larger values so the correctness tests exercise non-trivial mixes.
    """
    n, C = cfg.n_channels, cfg.hidden_dim
    N = mhc_rows(n)
    rnd = lambda *s: torch.randn(*s, generator=generator, device=device, dtype=torch.float32)
    phi = 0.02 * rnd(N, n * C)
    if realistic:
        alpha = torch.full((3,), 0.01, device=device)
        beta = torch.zeros(N, device=device)
    else:
        alpha = 0.5 + 0.5 * torch.rand(3, generator=generator, device=device)
        beta = 0.5 * rnd(N)
    return {"phi": phi, "alpha": alpha, "beta": beta}


def make_canonical_layer(cfg: LayerConfig, seed=0, device="cuda", dtype=torch.bfloat16, realistic=True):
    """Canonical weights for one decoder layer: shared sublayers + mHC params for attn and mlp."""
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    shared = SharedSublayers(cfg).to(device=device, dtype=dtype)
    if not realistic:  # non-unit norm weights so their gradients and folding are tested
        with torch.no_grad():
            for norm in (shared.input_layernorm, shared.post_attention_layernorm):
                norm.weight.copy_(1 + 0.1 * torch.randn(cfg.hidden_dim, generator=g, device=device))
    return {
        "shared": shared.shared_state_dict(),
        "attn": make_canonical_mhc(cfg, g, device, realistic),
        "mlp": make_canonical_mhc(cfg, g, device, realistic),
    }


def phi_to_te(phi, n):
    """Canonical phi (columns i*C + c) -> TE phi (columns c*n + i, matching x of shape (..., C, n))."""
    N, K = phi.shape
    return phi.view(N, n, K // n).transpose(1, 2).reshape(N, K).contiguous()


def phi_from_te(phi_te, n):
    N, K = phi_te.shape
    return phi_te.view(N, K // n, n).transpose(1, 2).reshape(N, K).contiguous()


def to_layout(x, layout):
    """Canonical (B, T, n, C) -> a layer's native layout."""
    if layout == "BTnC":
        return x.contiguous()
    if layout == "BTCn":
        return x.transpose(-1, -2).contiguous()
    raise ValueError(layout)


def from_layout(x, layout):
    if layout == "BTnC":
        return x
    if layout == "BTCn":
        return x.transpose(-1, -2)
    raise ValueError(layout)


class MHCStack(nn.Module):
    """L decoder layers of one implementation applied in sequence to the residual stream."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.layout = layers[0].layout

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class NoMHCDecoderLayer(SharedSublayers):
    """Reference cost without mHC: the same attention + MLP with a plain pre-norm residual (B, T, C)."""

    layout = "BTC"
    supports_n = None  # any

    def __init__(self, cfg):
        super().__init__(cfg)

    def load_canonical(self, canon):
        self.load_state_dict(canon["shared"], strict=False)
        return self

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))
