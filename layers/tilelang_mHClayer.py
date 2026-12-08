"""
DeepSeek TileKernels' TileLang mHC kernels inside the shared decoder layer (kernels, not fused with
the layer).

TileKernels ships forward / backward kernels but no autograd wrappers, so each step below is one
torch.autograd.Function around TileKernels' own fwd and bwd kernels:

  _NormFn      prenorm projection. TileKernels expects the GEMM (x . fn^T and sum(x^2)) from
               DeepGEMM, which is not part of TileKernels; it is done here with cuBLAS
               (torch.mm, bf16 in / fp32 out) + one reduction, then TileKernels'
               mhc_reduce_partials_and_rmsnorm_{fwd,bwd} with n_splits = 1.
  _SplitMixes  mhc_pre_split_mixes_{fwd,bwd}
  _Sinkhorn    mhc_sinkhorn_{fwd,bwd}
  _ApplyMix    mhc_pre_apply_mix_{fwd,bwd}
  _Post        mhc_post_{fwd,bwd}
The attention / MLP / norms are the shared modules. Residual layout is (B, T, n, C).
TileKernels' post backward kernel is written for n = 4 only.
"""
import torch

from tile_kernels.mhc import (
    mhc_post_bwd,
    mhc_post_fwd,
    mhc_pre_apply_mix_bwd,
    mhc_pre_apply_mix_fwd,
    mhc_pre_split_mixes_bwd,
    mhc_pre_split_mixes_fwd,
    mhc_reduce_partials_and_rmsnorm_bwd,
    mhc_reduce_partials_and_rmsnorm_fwd,
    mhc_sinkhorn_bwd,
    mhc_sinkhorn_fwd,
)

from .common import LayerConfig, SharedSublayers
from .tilelangref import POST_MULT, PRE_EPS, RMS_EPS, SINKHORN_EPS, TileKernelsMHCParams


def mm_fp32_out(a, b):
    """a @ b for bf16 inputs with an fp32 result (cuBLAS accumulates in fp32 either way)."""
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except (TypeError, RuntimeError):
        return torch.mm(a.float(), b.float())


class _NormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_flat, fn):
        M, K = x_flat.shape
        N = fn.shape[0]
        out_mul_part = mm_fp32_out(x_flat, fn.to(x_flat.dtype).T).view(1, M, 1, N)
        sqrsum_part = torch.linalg.vector_norm(x_flat, dim=-1, dtype=torch.float32).square_().view(1, M, 1)
        out_mul = torch.empty(M, 1, N, device=x_flat.device, dtype=torch.float32)
        sqrsum = torch.empty(M, 1, device=x_flat.device, dtype=torch.float32)
        out = torch.empty(M, N, device=x_flat.device, dtype=torch.float32)
        mhc_reduce_partials_and_rmsnorm_fwd(out_mul_part, sqrsum_part, out_mul, sqrsum, out, K, RMS_EPS, 1)
        ctx.save_for_backward(x_flat, fn, out_mul, sqrsum)
        return out

    @staticmethod
    def backward(ctx, out_grad):
        x_flat, fn, out_mul, sqrsum = ctx.saved_tensors
        M, K = x_flat.shape
        out_mul_grad = torch.empty_like(out_mul)
        sqrsum_grad = torch.empty_like(sqrsum)
        mhc_reduce_partials_and_rmsnorm_bwd(out_grad.contiguous(), out_mul, sqrsum, out_mul_grad, sqrsum_grad,
                                            K, RMS_EPS)
        g = out_mul_grad.view(M, -1).to(x_flat.dtype)
        # d/dx [x . fn^T] + d/dx [sum x^2], kept in the activation dtype (cuBLAS accumulates in fp32)
        grad_x = torch.addcmul(g @ fn.to(x_flat.dtype), x_flat, (2 * sqrsum_grad).to(x_flat.dtype))
        grad_fn = mm_fp32_out(g.T.contiguous(), x_flat)
        return grad_x, grad_fn


class _SplitMixes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mixes, scale, base, n):
        M = mixes.shape[0]
        pre = torch.empty(M, n, device=mixes.device, dtype=torch.float32)
        post = torch.empty_like(pre)
        comb = torch.empty(M, n * n, device=mixes.device, dtype=torch.float32)
        mhc_pre_split_mixes_fwd(mixes, scale, base, pre, post, comb, POST_MULT, PRE_EPS)
        ctx.save_for_backward(mixes, post, scale, base)
        return pre, post, comb

    @staticmethod
    def backward(ctx, pre_grad, post_grad, comb_grad):
        mixes, post, scale, base = ctx.saved_tensors
        z = lambda g, ref: torch.zeros_like(ref) if g is None else g.contiguous()
        mixes_grad = torch.empty_like(mixes)
        scale_grad = torch.empty_like(scale)
        base_grad = torch.empty_like(base)
        mhc_pre_split_mixes_bwd(z(pre_grad, post), z(post_grad, post), z(comb_grad, mixes[:, 2 * post.shape[1]:]),
                                mixes, post, scale, base, mixes_grad, scale_grad, base_grad, POST_MULT)
        return mixes_grad, scale_grad, base_grad, None


class _Sinkhorn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, comb, repeat):
        out = torch.empty_like(comb)
        mhc_sinkhorn_fwd(comb, out, repeat, SINKHORN_EPS)
        ctx.save_for_backward(comb)
        ctx.repeat = repeat
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (comb,) = ctx.saved_tensors
        grad_in = torch.empty_like(comb)
        mhc_sinkhorn_bwd(grad_out.contiguous(), comb, grad_in, ctx.repeat, SINKHORN_EPS)
        return grad_in, None


class _ApplyMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mix):
        o = torch.empty(x.shape[0], x.shape[2], device=x.device, dtype=x.dtype)
        mhc_pre_apply_mix_fwd(x, mix, o)
        ctx.save_for_backward(x, mix)
        return o

    @staticmethod
    def backward(ctx, o_grad):
        x, mix = ctx.saved_tensors
        x_grad = torch.zeros_like(x)  # the kernel accumulates into x_grad
        mix_grad = mhc_pre_apply_mix_bwd(o_grad.contiguous(), x, mix, x_grad)
        return x_grad, mix_grad


class _Post(torch.autograd.Function):
    @staticmethod
    def forward(ctx, f, residual, post, comb):
        out = mhc_post_fwd(f, residual, post, comb)
        ctx.save_for_backward(f, residual, post, comb)
        return out

    @staticmethod
    def backward(ctx, d_o):
        f, residual, post, comb = ctx.saved_tensors
        return mhc_post_bwd(f, residual, post, comb, d_o)


class mHCDecoderLayerTileLang(TileKernelsMHCParams, SharedSublayers):
    layout = "BTnC"
    supports_n = (4,)  # forward works for any n; mhc_post_bwd is written for n = 4

    def __init__(self, cfg: LayerConfig):
        super().__init__(cfg)
        self._init_mhc_params(cfg)

    def mhc_block(self, x, tag, norm, sublayer):
        B, T, n, C = x.shape
        M = B * T
        fn, scale, base = (getattr(self, f"{p}_{tag}") for p in ("fn", "scale", "base"))
        mixes = _NormFn.apply(x.view(M, n * C), fn)
        pre, post, comb = _SplitMixes.apply(mixes, scale, base, n)
        comb = _Sinkhorn.apply(comb.view(M, n, n), self.cfg.sk_iterations)
        h = _ApplyMix.apply(x.view(M, n, C), pre)
        f = sublayer(norm(h.view(B, T, C)))
        return _Post.apply(f, x, post.view(B, T, n, 1), comb.view(B, T, n, n))

    def forward(self, x):
        x = self.mhc_block(x, "attn", self.input_layernorm, self.self_attn)
        return self.mhc_block(x, "mlp", self.post_attention_layernorm, self.mlp)
