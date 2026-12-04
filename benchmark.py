"""
Plan A:
Create a single layer transformer model with mHC, and benchmark the speed of:
- triton
- tilelang
- provided pytorch
- naive pytorch implementation that you write

Then, make a detailed report as to which kernel is the fastest.

"""

#At the smallest size (T = 1024, C = 1024), mHC takes about 65% of layer time. 
# The likely cause is launch overhead rather than the GPU work itself: each mHC call launches about 10 small kernels plus Python calls, 
# so the GPU probably waits on the CPU to issue work. This is not verified yet; a profiler trace (e.g. torch.profiler) would confirm it. 
# If it holds, fusing several kernels into one, or using CUDA Graphs, would help at small sizes.
#  That matches the optimization direction we chose.

# Task 12/02/2026: Stephen finish the naive pytorch implementation
# Yuliang understand/test tilelang and triton speed

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_engine.pytorch.triton.mhc import (
    ENFORCE_DETERMINISTIC,
    mhc_fused_sinkhorn,
    mhc_fused_scale,
    mhc_fused_aggregate,
    mhc_fused_expand_combine,
    mhc_fused_projection,
    mhc_generate_mix_and_aggregate,
)
import time

def mhc_projection_ref(x, phi, norm_weight):
    """
    Reference operator for mHC's projection building operation.

    x: (M, nC) where M = s * b
    phi: (2n + n^2, nC), which consists of the following matrices
        - phi_pre: (n, nC)
        - phi_post: (n, nC)
        - phi_res: (n^2, nC)
    norm_weight: (nC,) or None, if not None, apply element-wise multiplication to phi before projection
    n: number of Hyper Connection streams
    C: hidden dimension per stream
    """

    x_fp64 = x.to(torch.float64)
    ms = (x_fp64 * x_fp64).mean(dim=1)

    phi_fp64 = phi.to(torch.float64)
    if norm_weight is not None:
        phi_fp64 = phi_fp64 * norm_weight.to(torch.float64)[None, :]
    Hs = x_fp64 @ phi_fp64.T  # (M, 2n + n^2)

    return Hs, ms


def mhc_scale_ref(H, alpha, beta, ms, n):
    """
    Reference operator for mHC's H matrices scaling operation

    :param: H: (M, 2n + n^2), the unprocessed H matrices where M = s * b
    :param: alpha: (3,), three scalar parameters
    :param: beta: (1, 2n + n^2), bias term
    :param: r: (M,), the denominator for RMSNorm
    :param: n: int, the width of Hyper-Connection

    :return Hs: (M, 2n + n^2), the processed H matrices
    """

    input_dtype = H.dtype
    H = H.to(torch.float32)
    alpha = alpha.to(torch.float32)
    beta = beta.to(torch.float32)
    eps = torch.finfo(torch.float32).eps
    rms = torch.sqrt(ms + eps)  # (M,)
    rms = rms.to(torch.float32)

    H_pre = H[:, :n]  # (M, n)
    H_post = H[:, n : 2 * n]  # (M, n)
    H_res = H[:, 2 * n :]  # (M, n^2)

    beta_pre = beta[0, :n]
    beta_post = beta[0, n : 2 * n]
    beta_res = beta[0, 2 * n : 2 * n + n * n]

    alpha_pre, alpha_post, alpha_res = alpha[0], alpha[1], alpha[2]

    H_pre = H_pre * alpha_pre
    H_post = H_post * alpha_post
    H_res = H_res * alpha_res

    H_pre = H_pre / rms[:, None]
    H_post = H_post / rms[:, None]
    H_res = H_res / rms[:, None]

    H_pre = H_pre + beta_pre
    H_post = H_post + beta_post
    H_res = H_res + beta_res

    H_pre = F.sigmoid(H_pre)
    H_post = 2 * F.sigmoid(H_post)

    return H_pre.to(input_dtype), H_post.to(input_dtype), H_res.to(input_dtype)


def mhc_sinkhorn_ref(H_res, n=4, iterations=20):
    """
    Reference operator for mHC's Sinkhorn-Knopp algorithm to convert a matrix into a doubly stochastic matrix.
    Calculated in log space for numerical stability.

    :param H_res: a tensor of shape (s, b, n, n)
    :return: a tensor of shape (s, b, n, n)
    """
    s, b = H_res.shape[:2]
    device = H_res.device
    dtype = H_res.dtype

    H_res_f = H_res.to(
        torch.float32
    ).clone()  # Use float32 for better numerical stability during Sinkhorn iterations

    log_mu = torch.zeros(s, b, n, device=device, dtype=torch.float32)
    log_nu = torch.zeros(s, b, n, device=device, dtype=torch.float32)

    f = torch.zeros(s, b, n, device=device, dtype=torch.float32)
    g = torch.zeros(s, b, n, device=device, dtype=torch.float32)

    for _ in range(iterations):
        # Update f: logsumexp over the column dimension (3)
        f = log_mu - torch.logsumexp(H_res_f + g.unsqueeze(2), dim=3)
        # Update g: logsumexp over the row dimension (2)
        g = log_nu - torch.logsumexp(H_res_f + f.unsqueeze(3), dim=2)

    log_P = f.unsqueeze(3) + H_res_f + g.unsqueeze(2)
    H_res_out = torch.exp(log_P).to(dtype)  # Convert back to original dtype

    return H_res_out


def mhc_aggregate_ref(x, H_pre, n):
    """
    Reference operator for applying mHC's aggregation transformation

    x: (s, b, C, n)
    H_pre: (s, b, n)
    """
    H_pre = H_pre.contiguous()

    s, b, C, n = x.shape
    H_pre = H_pre.view(s, b, n, 1)

    out = (x.to(H_pre.dtype) @ H_pre).view(s, b, C)

    return out.to(x.dtype)


def mhc_expand_combine_ref(f, bias, H_post, x, H_res, n):
    """
    Reference operator for applying mHC's expansion and combination transformation

    f: (s, b, C)
    bias: (C,) or None
    H_post: (s, b, n)
    x: (s, b, C, n)
    H_res: (s, b, n, n)
    """

    s, b, C, n = x.shape

    # My triton kernels use FMA and MMA instructions with fp32 accumulator for bf16 test cases
    # which has better numerical stability than this pytorch implementation
    # To match the kernel's accuracy we need to cast to fp32 here to match kernels' result
    input_dtype = f.dtype
    f = f.to(torch.float32)
    bias = bias.to(torch.float32) if bias is not None else None
    H_post = H_post.to(torch.float32)
    x = x.to(torch.float32)
    H_res = H_res.to(torch.float32)

    if bias is not None:
        f = f + bias[None, None, :]

    f = f.view(s, b, C, 1)
    H_post = H_post.view(s, b, 1, n)

    out = f @ H_post + x @ H_res  # (s, b, C, n)

    return out.to(input_dtype)

class SwiGluMLP(nn.Module):
    def __init__(self, hidden_dim, ffn_dim):
        super().__init__()
        self.upact = nn.Linear(hidden_dim, ffn_dim)
        self.upgate = nn.Linear(hidden_dim, ffn_dim)
        self.down = nn.Linear(ffn_dim, hidden_dim)

    def forward(self, x):
        x_act = self.upact(x)
        x_gate = nn.functional.silu(self.upgate(x))
        x = x_act * x_gate
        x = self.down(x)
        return x

class mHCDecoderLayer(nn.Module):
    def __init__(self, hidden_dim, n_channels, n_heads, ffn_dim, sk_iterations=20):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_channels = n_channels
        self.sk_iterations = sk_iterations

        self.input_layernorm = nn.RMSNorm(hidden_dim, eps=1e-7)
        self.post_attention_layernorm = nn.RMSNorm(hidden_dim, eps=1e-7)

        self.mhsa = nn.MultiheadAttention(hidden_dim, n_heads, bias=False, batch_first=True)
        self.mlp = SwiGluMLP(hidden_dim, ffn_dim)

        self.mhc_norm_attn = nn.RMSNorm(hidden_dim*n_channels, 1e-7, False)
        self.mhc_norm_mlp = nn.RMSNorm(hidden_dim*n_channels, 1e-7, False)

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

    def sinkhorn_knopp(self, mat: torch.Tensor):
        mat = torch.exp(mat)

        mat = F.softmax(mat) + 1e-6
        mat = mat / mat.sum(dim=-2, keepdim=True)
        for _ in range(self.sk_iterations-1):
            mat = mat / mat.sum(dim=-2, keepdim=True)    # column normalization
            mat = mat / mat.sum(dim=-1, keepdim=True)    # row normalization

        return mat

    def forward(self, hidden_state: torch.Tensor):
        residual = hidden_state
        B, T, N, D = hidden_state.shape

        # handle attention
        hidden_state_flat = self.mhc_norm_attn(hidden_state.reshape(B,T,-1))
        H_pre_attn = nn.functional.sigmoid(hidden_state_flat @ self.proj_pre_attn * self.alpha_pre_attn + self.b_pre_attn)
        H_post_attn = 2* nn.functional.sigmoid(hidden_state_flat @ self.proj_post_attn * self.alpha_post_attn + self.b_post_attn)
        H_res_attn = (hidden_state_flat @ self.proj_res_attn * self.alpha_res_attn + self.b_res_attn).reshape(B, T, N, N)
        H_res_attn = self.sinkhorn_knopp(H_res_attn)

        hidden_state = self.input_layernorm((H_pre_attn.unsqueeze(-1) * hidden_state).sum(dim=-2))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=hidden_state.device)
        hidden_state = self.mhsa(hidden_state, hidden_state, hidden_state, need_weights=False, is_causal=True, attn_mask=mask)[0].unsqueeze(-2) * H_post_attn.unsqueeze(-1)

        hidden_state = residual = H_res_attn.transpose(-1,-2) @ residual + hidden_state


        # handle mHC with MLP
        hidden_state_flat = self.mhc_norm_mlp(hidden_state.reshape(B,T,-1))
        H_pre_mlp = nn.functional.sigmoid(hidden_state_flat @ self.proj_pre_mlp * self.alpha_pre_mlp + self.b_pre_mlp)
        H_post_mlp = 2* nn.functional.sigmoid(hidden_state_flat @ self.proj_post_mlp * self.alpha_post_mlp + self.b_post_mlp)
        H_res_mlp = (hidden_state_flat @ self.proj_res_mlp * self.alpha_res_mlp + self.b_res_mlp).reshape(B, T, N, N)
        H_res_mlp = self.sinkhorn_knopp(H_res_mlp)

        hidden_state = self.post_attention_layernorm((H_pre_mlp.unsqueeze(-1) * hidden_state).sum(dim=-2))
        hidden_state = self.mlp(hidden_state).unsqueeze(-2) * H_post_mlp.unsqueeze(-1)

        hidden_state = H_res_mlp.transpose(-1,-2) @ residual + hidden_state

        return hidden_state
        

def test():
    hidden_dim = 64
    n_channels = 4
    input = torch.randn(4, 128, n_channels, 64)

    # naive implementation
    layer = mHCDecoderLayer(hidden_dim, n_channels, 4, 4*hidden_dim)
    tic = time.perf_counter()
    output = layer(input)
    toc = time.perf_counter()

    print(f'code ran in {(toc - tic)*1000} ms!')

if __name__ == '__main__':
    test()