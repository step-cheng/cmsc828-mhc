"""
mHC decoder layer with fused Triton kernels (layers/kernels/mhc_fused_triton.py).

Same math and conventions as TransformerEngine's mHC (n streams, Sinkhorn in log space with 20
iterations, H_post = 2 sigmoid), but the kernels are fused with the decoder layer:

forward, per mHC block (TE: 4 Triton kernels + 1 RMSNorm + 1 expand_combine, 6 autograd nodes)
  _PreFn   1 kernel: mix scaling + sigmoid + Sinkhorn + aggregate + the sublayer's pre-RMSNorm.
           The projection H = x phi^T was already computed by the previous block's _PostFn.
  sublayer (shared attention / MLP modules, unchanged)
  _PostFn  x' = post * f + R^T x, then the next block's projection on x' (also across decoder
           layers inside a stack), so the next _PreFn starts from a finished H.

backward, per mHC block
  _PostFn  nothing (g_f was produced by the next block's backward) or 1 small kernel (last block)
  _PreFn   2 kernels + 1 cuBLAS GEMM: all per-token reductions + per-token mix / Sinkhorn backward,
           then one pass writing grad_x once, d norm-weight and the previous block's g_f; d phi.

Forward v2 (default, from the ypeng12 branch): 2 kernels per block instead of 3. _PostFn's combine also
computes the next block's projection (as partial sums over slices of C) in the same pass
(K.mhc_post_proj), and _PreFn reduces them inside the mix / Sinkhorn / aggregate / norm kernel
(K.mhc_pre_part). It hands the backward the same tensors, so the backward is unchanged.
mHCDecoderLayerTritonFusedV1 keeps the 3-kernel forward (K.mhc_proj / mhc_pre_fwd / mhc_post_fwd).
The v2 layer also falls back to the 3-kernel forward where that was measured faster (K.V2_MAX_TOKENS:
n = 8 above 4096 tokens); both blocks of a hand-off see the same (n, tokens), so they agree.

Blocks hand intermediate results to each other through a `_Link` (one per mHC block). The hand-off
is checked by tensor pointer: if the tensor that arrives is not the one the producing kernel wrote
(e.g. the residual is modified or reused elsewhere) the consumer recomputes instead.
"""
import torch
import torch.nn as nn

from .common import LayerConfig, SharedSublayers, mhc_rows
from .kernels import mhc_fused_triton as K

EPS_RMS = torch.finfo(torch.float32).eps  # TE's mHC RMS epsilon


class _Link:
    """State shared by the two halves of one mHC block and its neighbours."""

    __slots__ = ("prev", "H", "sq", "part", "H_src", "post", "R", "f", "g_out", "g_f", "g_f_src")

    def __init__(self, prev=None):
        self.prev = prev        # link of the previous mHC block (for the fused g_f hand-off)
        self.H = self.sq = None  # this block's projection, precomputed by the previous _PostFn (v1)
        self.part = None        # the same as split-K partial sums (v2)
        self.H_src = None       # data_ptr of the residual H was computed from
        self.post = self.R = None
        self.f = None           # sublayer output, kept for the backward
        self.g_out = None       # grad of this block's output, stashed by _PostFn.backward
        self.g_f = None         # this block's g_f, precomputed by the next block's _PreFn.backward
        self.g_f_src = None


class _PreFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, phi, alpha, beta, w, link, iters, eps_norm, v2):
        B, T, n, C = x.shape
        x3 = x.view(B * T, n, C)
        fresh = link.H_src == x.data_ptr()
        v2 = v2 and K.use_v2(n, B * T)  # same choice as the _PostFn that produced link's hand-off
        if v2:
            part = link.part if (link.part is not None and fresh) else \
                K.mhc_post_proj(None, x3, None, None, K.phi_split(phi, n))[1]
            u, H, sq, pre, post, R, s = K.mhc_pre_part(x3, part, alpha, beta, w, iters, EPS_RMS, eps_norm)
        else:
            if link.H is not None and fresh:
                H, sq = link.H, link.sq
            else:
                H, sq = K.mhc_proj(x3, phi)
            u, pre, post, R, s = K.mhc_pre_fwd(x3, H, sq, alpha, beta, w, iters, EPS_RMS, eps_norm)
        link.H = link.sq = link.part = None
        link.post, link.R = post, R
        ctx.save_for_backward(x, phi, alpha, beta, w, H, sq, pre, R, s)
        ctx.link, ctx.iters = link, iters
        return u.view(B, T, C)

    @staticmethod
    def backward(ctx, g_u):
        x, phi, alpha, beta, w, H, sq, pre, R, s = ctx.saved_tensors
        link = ctx.link
        B, T, n, C = x.shape
        M = B * T
        g_out, f = link.g_out, link.f
        link.g_out = link.f = None
        prev = link.prev
        gx, dphi, dalpha, dbeta, dw, gf_prev = K.mhc_pre_bwd(
            x.view(M, n, C), g_out.view(M, n, C), f.reshape(M, C), g_u.contiguous().view(M, C), w, phi, alpha, beta,
            H, sq, pre, R, s, ctx.iters, EPS_RMS, prev.post if prev is not None else None)
        if prev is not None:
            prev.g_f, prev.g_f_src = gf_prev, gx.data_ptr()
        return gx.view_as(x), dphi, dalpha, dbeta.view_as(beta), dw.to(w.dtype), None, None, None, None


class _PostFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, f, x, link, next_link, phi_next, v2):
        B, T, n, C = x.shape
        M = B * T
        v2 = v2 and K.use_v2(n, M)  # per (n, tokens): see K.V2_MAX_TOKENS
        if v2:
            phis = K.phi_split(phi_next, n) if phi_next is not None else None
            out, part = K.mhc_post_proj(f.reshape(M, C), x.view(M, n, C), link.post, link.R, phis)
            if next_link is not None:
                next_link.part, next_link.H_src = part, out.data_ptr()
        else:
            out, H, sq = K.mhc_post_fwd(f.reshape(M, C), x.view(M, n, C), link.post, link.R, phi_next)
            if next_link is not None:
                next_link.H, next_link.sq, next_link.H_src = H, sq, out.data_ptr()
        # values only: f's graph runs back through _PreFn, whose ctx holds this link, so keeping the
        # graph here would form a reference cycle that frees a forward-only graph only at the next gc
        link.f = f.detach()
        ctx.link = link
        ctx.f_shape = f.shape
        return out.view(B, T, n, C)

    @staticmethod
    def backward(ctx, g_out):
        link = ctx.link
        g_out = g_out.contiguous()
        link.g_out = g_out
        if link.g_f is not None and link.g_f_src == g_out.data_ptr():
            g_f = link.g_f
        else:
            B, T, n, C = g_out.shape
            g_f = K.mhc_post_bwd_gf(g_out.view(B * T, n, C), link.post)
        link.g_f = None
        return g_f.view(ctx.f_shape), None, None, None, None, None


class mHCDecoderLayerTritonFused(SharedSublayers):
    layout = "BTnC"
    v2_forward = True  # 2-kernel forward (combine + next projection fused); False: the 3-kernel one
    supports_n = (2, 4, 8)  # n = 16: the 288-mix projection tile does not fit in shared memory

    def __init__(self, cfg: LayerConfig):
        super().__init__(cfg)
        n, C = cfg.n_channels, cfg.hidden_dim
        N = mhc_rows(n)
        for tag in ("attn", "mlp"):
            self.register_parameter(f"phi_{tag}", nn.Parameter(torch.zeros(N, n * C)))
            self.register_parameter(f"alpha_{tag}", nn.Parameter(torch.zeros(3)))
            self.register_parameter(f"beta_{tag}", nn.Parameter(torch.zeros(N)))

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        for name, p in self.named_parameters():
            if name.startswith(("phi_", "alpha_", "beta_")) and p.dtype != torch.float32:
                p.data = p.data.float()
        return self

    @torch.no_grad()
    def load_canonical(self, canon):
        self.load_state_dict(canon["shared"], strict=False)
        for tag in ("attn", "mlp"):
            getattr(self, f"phi_{tag}").copy_(canon[tag]["phi"])
            getattr(self, f"alpha_{tag}").copy_(canon[tag]["alpha"])
            getattr(self, f"beta_{tag}").copy_(canon[tag]["beta"])
        return self

    def _pre(self, x, tag, norm, link):
        return _PreFn.apply(x, getattr(self, f"phi_{tag}"), getattr(self, f"alpha_{tag}"),
                            getattr(self, f"beta_{tag}"), norm.weight, link, self.cfg.sk_iterations, norm.eps,
                            self.v2_forward)

    def forward_linked(self, x, link, next_phi=None):
        """Run both mHC blocks. `link` belongs to the attention block; returns the output and the link for
        the next layer's attention block (its projection precomputed when next_phi is given)."""
        u = self._pre(x, "attn", self.input_layernorm, link)
        mlp_link = _Link(prev=link)
        # v2 passes the Parameter itself (its bf16 hi/lo split is cached per tensor); _PostFn returns no
        # gradient for it. v1 keeps Stephen's .detach().
        phi_mlp = self.phi_mlp if self.v2_forward else self.phi_mlp.detach()
        x = _PostFn.apply(self.self_attn(u), x, link, mlp_link, phi_mlp, self.v2_forward)
        u = self._pre(x, "mlp", self.post_attention_layernorm, mlp_link)
        next_link = _Link(prev=mlp_link)
        x = _PostFn.apply(self.mlp(u), x, mlp_link, next_link if next_phi is not None else None, next_phi,
                          self.v2_forward)
        return x, next_link

    def forward(self, x):
        return self.forward_linked(x, _Link())[0]

    @staticmethod
    def make_stack(layers):
        return FusedMHCStack(layers)


class mHCDecoderLayerTritonFusedV1(mHCDecoderLayerTritonFused):
    """Stephen's 3-kernel forward (projection separate from the combine), same backward. For comparison."""
    v2_forward = False


class FusedMHCStack(nn.Module):
    """L fused layers; each layer's last combine also computes the next layer's first projection."""

    layout = "BTnC"

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        link = _Link()
        for i, layer in enumerate(self.layers):
            nxt = None
            if i + 1 < len(self.layers):
                nl = self.layers[i + 1]
                nxt = nl.phi_attn if nl.v2_forward else nl.phi_attn.detach()
            x, link = layer.forward_linked(x, link, nxt)
        return x
