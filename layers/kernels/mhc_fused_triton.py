"""
Fused Triton kernels for an mHC decoder layer (TransformerEngine's mHC conventions, n = 4 streams, the
same as TE's and TileKernels' mHC kernels; n is kept as a compile-time parameter in the kernel code, but
only n = 4 is supported and tested). Residual stream x: (M, n, C) bf16, M = B*T tokens, K = n*C,
N = 2n + n*n mixes.

Per mHC block   x -> u = RMSNorm(sum_i pre_i x_i) -> f = sublayer(u) -> x' = post*f + R^T x
the forward needs 3 kernels instead of TE's 6 (projection, scale, sinkhorn, aggregate, RMSNorm,
expand_combine):

  _proj      H = x phi^T and sum(x^2), bf16 MMAs on a hi/lo split of phi (more precise than tf32).
  _pre_fwd   mix scaling + sigmoid + Sinkhorn + aggregate + the sublayer's RMSNorm, per token block.
  _post_fwd  expand/combine x' = post * f + R^T x. It can also compute the next block's projection
             as an epilogue (FUSE_PROJ=True), which saves re-reading x', but the projection forces
             small tiles on the combine: at M=8192, n=4, C=1024 that is 150 us against
             55 us combine + 45 us separate _proj, so the default keeps them apart.

and the backward needs 2 kernels + 1 cuBLAS GEMM instead of ~10 kernels plus autograd adds:

  _pre_bwd_reduce  one pass over (x, g_out, f, g_u) per token computing every reduction over C the
                   backward needs (<x_i, w g_u>, Gram <x_i, x_k>, <x_i, g_out_j>, <f, g_out_j>), then,
                   per token in registers: RMSNorm bwd, sigmoid bwd, Sinkhorn bwd (O(T) memory: the
                   iterates are rebuilt from stored row / column sums), scale bwd
                   -> g_H, g_sumsq; alpha / beta partial sums.
  _pre_bwd_dx      one pass writing grad_x once:  R g_out + pre * g_agg + phi^T g_H + 2 x g_sumsq,
                   d norm-weight as deterministic per-token-block partials, and the *previous*
                   block's g_f = sum_j post_j g_x_j, which removes that block's combine backward.
  d phi = g_H^T x  cuBLAS (bf16 in, fp32 out); faster than accumulating it inside _pre_bwd_dx.
  _post_bwd_gf     g_f = sum_j post_j g_out_j, only for the last block (no next block to fuse into).
"""
import json
import os
import weakref

import torch
import triton
import triton.language as tl

from . import mhc_post_proj_gen as _gen


def mix_count(n):
    return 2 * n + n * n


def padded_mix_count(n):
    return max(16, triton.next_power_of_2(mix_count(n)))


_NUM_SMS = {}


def num_sms(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _NUM_SMS:
        _NUM_SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _NUM_SMS[idx]


# ----------------------------------------------------------------------------------------------
# per-token helpers
# ----------------------------------------------------------------------------------------------
@triton.jit
def _row_col_step(A):
    A = A / tl.sum(A, axis=2)[:, :, None]
    return A / tl.sum(A, axis=1)[:, None, :]


@triton.jit
def _sinkhorn_fwd(h, ITERS: tl.constexpr):
    """TE's log-space Sinkhorn on exp(h), written in linear space: ITERS x (row, column) normalisation."""
    A = tl.exp(h - tl.max(h, axis=2)[:, :, None])
    for _ in range(ITERS):
        A = _row_col_step(A)
    return A


@triton.jit
def _sinkhorn_bwd(h, g, hist_ptr, offs_m, mask_m, n: tl.constexpr, ITERS: tl.constexpr):
    """d out / d h for _sinkhorn_fwd. One forward recompute stores every step's row / column sums
    (2n floats per step and token, in hist); the backward then walks the steps in reverse,
    reconstructing each iterate exactly from the next one and those sums."""
    ar_n = tl.arange(0, n)
    m2 = mask_m[:, None]
    base = hist_ptr + offs_m[:, None] * (ITERS * 2 * n) + ar_n[None, :]
    A0 = tl.exp(h - tl.max(h, axis=2)[:, :, None])
    A = A0
    for t in range(ITERS):
        rs = tl.sum(A, axis=2)
        A = A / rs[:, :, None]
        cs = tl.sum(A, axis=1)
        A = A / cs[:, None, :]
        tl.store(base + (2 * t) * n, rs, mask=m2)
        tl.store(base + (2 * t + 1) * n, cs, mask=m2)
    tl.debug_barrier()
    for tt in range(ITERS):
        t = ITERS - 1 - tt
        rs = tl.load(base + (2 * t) * n, mask=m2, other=1.0)
        cs = tl.load(base + (2 * t + 1) * n, mask=m2, other=1.0)
        Y = A                       # A_{t+1} = B_t / cs_t
        B = Y * cs[:, None, :]      # B_t = A_t / rs_t
        gB = (g - tl.sum(g * Y, axis=1)[:, None, :]) / cs[:, None, :]
        g = (gB - tl.sum(gB * B, axis=2)[:, :, None]) / rs[:, :, None]
        A = B * rs[:, :, None]      # A_t
    # the row max subtracted before exp cancels in the first row normalisation
    return g * A0


@triton.jit
def _load_mix_inputs(H_ptr, sq_ptr, alpha_ptr, beta_ptr, offs_m, mask_m, K, eps_rms,
                     n: tl.constexpr, NP: tl.constexpr):
    """Raw projections H_pre (BM, n), H_post (BM, n), H_res (BM, n, n), 1/rms and the scaled logits."""
    ar_n = tl.arange(0, n)
    rr = ar_n[:, None] * n + ar_n[None, :]
    sq = tl.load(sq_ptr + offs_m, mask=mask_m, other=1.0)
    r = tl.rsqrt(sq / K + eps_rms)
    a0 = tl.load(alpha_ptr)
    a1 = tl.load(alpha_ptr + 1)
    a2 = tl.load(alpha_ptr + 2)
    row = H_ptr + offs_m[:, None] * NP
    Hpre = tl.load(row + ar_n[None, :], mask=mask_m[:, None], other=0.0)
    Hpost = tl.load(row + n + ar_n[None, :], mask=mask_m[:, None], other=0.0)
    Hres = tl.load(H_ptr + offs_m[:, None, None] * NP + 2 * n + rr[None, :, :],
                   mask=mask_m[:, None, None], other=0.0)
    h_pre = Hpre * (a0 * r)[:, None] + tl.load(beta_ptr + ar_n)[None, :]
    h_post = Hpost * (a1 * r)[:, None] + tl.load(beta_ptr + n + ar_n)[None, :]
    h_res = Hres * (a2 * r)[:, None, None] + tl.load(beta_ptr + 2 * n + rr)[None, :, :]
    return Hpre, Hpost, Hres, r, h_pre, h_post, h_res


# ----------------------------------------------------------------------------------------------
# forward kernels
# ----------------------------------------------------------------------------------------------
@triton.jit
def _proj_dot(Xb, phi_ptr, offs, mask, acc, BF16X2: tl.constexpr):
    """acc += Xb @ phi_tile^T for a bf16 activation tile Xb and an fp32 phi tile.
    BF16X2: split phi in registers into bf16 hi + lo (hi + lo == phi to ~2^-16 relative) and do two bf16
    MMAs with fp32 accumulation. Both more precise than a single tf32 MMA (rel. error vs fp64 9.6e-6
    vs 4.2e-4 at n=4, C=1024) and faster (bf16 operands, no fp32 copy of the activation tile).
    Otherwise one tf32 MMA, TE's choice."""
    P = tl.load(phi_ptr + offs, mask=mask, other=0.0)
    if BF16X2:
        hi = P.to(tl.bfloat16)
        lo = (P - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(Xb, tl.trans(hi), acc)
        acc = tl.dot(Xb, tl.trans(lo), acc)
    else:
        acc = tl.dot(Xb.to(tl.float32), tl.trans(P), acc, input_precision="tf32")
    return acc


@triton.jit
def _proj_kernel(x_ptr, phi_ptr, H_ptr, sq_ptr, M, K, N,
                 NP: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, BF16X2: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    ar_k = tl.arange(0, BK)
    ar_np = tl.arange(0, NP)
    acc = tl.zeros([BM, NP], dtype=tl.float32)
    sq = tl.zeros([BM], dtype=tl.float32)
    for k0 in range(0, K, BK):
        Xb = tl.load(x_ptr + offs_m[:, None] * K + k0 + ar_k[None, :], mask=mask_m[:, None], other=0.0)
        acc = _proj_dot(Xb, phi_ptr, ar_np[:, None] * K + k0 + ar_k[None, :], (ar_np < N)[:, None], acc,
                        BF16X2)
        X = Xb.to(tl.float32)
        sq += tl.sum(X * X, axis=1)
    tl.store(H_ptr + offs_m[:, None] * NP + ar_np[None, :], acc, mask=mask_m[:, None])
    tl.store(sq_ptr + offs_m, sq, mask=mask_m)


@triton.jit
def _pre_fwd_kernel(x_ptr, H_ptr, sq_ptr, alpha_ptr, beta_ptr, w_ptr,
                    u_ptr, pre_ptr, post_ptr, R_ptr, s_ptr,
                    M, C, K, eps_rms, eps_norm,
                    n: tl.constexpr, NP: tl.constexpr, ITERS: tl.constexpr,
                    BM: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    ar_n = tl.arange(0, n)
    ar_c = tl.arange(0, BC)
    rr = ar_n[:, None] * n + ar_n[None, :]

    _, _, _, _, h_pre, h_post, h_res = _load_mix_inputs(H_ptr, sq_ptr, alpha_ptr, beta_ptr, offs_m, mask_m, K,
                                                        eps_rms, n, NP)
    pre = tl.sigmoid(h_pre)
    post = 2.0 * tl.sigmoid(h_post)
    R = _sinkhorn_fwd(h_res, ITERS)
    tl.store(pre_ptr + offs_m[:, None] * n + ar_n[None, :], pre, mask=mask_m[:, None])
    tl.store(post_ptr + offs_m[:, None] * n + ar_n[None, :], post, mask=mask_m[:, None])
    tl.store(R_ptr + offs_m[:, None, None] * (n * n) + rr[None, :, :], R, mask=mask_m[:, None, None])

    # aggregate the streams; write the unnormalised result into u and collect its sum of squares
    ssq = tl.zeros([BM], dtype=tl.float32)
    for c0 in range(0, C, BC):
        X = tl.load(x_ptr + offs_m[:, None, None] * K + ar_n[None, :, None] * C + c0 + ar_c[None, None, :],
                    mask=mask_m[:, None, None], other=0.0).to(tl.float32)
        agg = tl.sum(X * pre[:, :, None], axis=1).to(u_ptr.dtype.element_ty)
        tl.store(u_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], agg, mask=mask_m[:, None])
        a = agg.to(tl.float32)
        ssq += tl.sum(a * a, axis=1)
    s = tl.rsqrt(ssq / C + eps_norm)
    tl.store(s_ptr + offs_m, s, mask=mask_m)
    tl.debug_barrier()
    # RMSNorm in place (same rounding as torch's rms_norm: normalise, round, then scale by weight)
    for c0 in range(0, C, BC):
        p = u_ptr + offs_m[:, None] * C + c0 + ar_c[None, :]
        a = tl.load(p, mask=mask_m[:, None], other=0.0).to(tl.float32)
        w = tl.load(w_ptr + c0 + ar_c).to(tl.float32)
        y = (a * s[:, None]).to(u_ptr.dtype.element_ty).to(tl.float32) * w[None, :]
        tl.store(p, y.to(u_ptr.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _post_fwd_kernel(f_ptr, x_ptr, post_ptr, R_ptr, out_ptr, phi_ptr, H_ptr, sq_ptr,
                     M, C, K, N,
                     n: tl.constexpr, NP: tl.constexpr, HAS_NEXT: tl.constexpr, BF16X2: tl.constexpr,
                     BM: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    ar_n = tl.arange(0, n)
    ar_c = tl.arange(0, BC)
    ar_np = tl.arange(0, NP)
    ar_kk = tl.arange(0, n * BC)
    kk_col = (ar_kk // BC) * C + (ar_kk % BC)     # column of x' for flat index (stream, c)
    rr = ar_n[:, None] * n + ar_n[None, :]
    m3 = mask_m[:, None, None]

    post = tl.load(post_ptr + offs_m[:, None] * n + ar_n[None, :], mask=mask_m[:, None], other=0.0)
    R = tl.load(R_ptr + offs_m[:, None, None] * (n * n) + rr[None, :, :], mask=m3, other=0.0)
    acc = tl.zeros([BM, NP], dtype=tl.float32)
    sq = tl.zeros([BM], dtype=tl.float32)
    for c0 in range(0, C, BC):
        F = tl.load(f_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        O = post[:, :, None] * F[:, None, :]
        for i in tl.static_range(n):
            Xi = tl.load(x_ptr + offs_m[:, None] * K + i * C + c0 + ar_c[None, :],
                         mask=mask_m[:, None], other=0.0).to(tl.float32)
            Ri = tl.sum(tl.where((ar_n == i)[None, :, None], R, 0.0), axis=1)   # R[:, i, :]
            O += Ri[:, :, None] * Xi[:, None, :]
        Ob = O.to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs_m[:, None, None] * K + ar_n[None, :, None] * C + c0 + ar_c[None, None, :], Ob, mask=m3)
        if HAS_NEXT:
            O2b = tl.reshape(Ob, (BM, n * BC))
            acc = _proj_dot(O2b, phi_ptr, ar_np[:, None] * K + c0 + kk_col[None, :], (ar_np < N)[:, None],
                            acc, BF16X2)
            O2 = O2b.to(tl.float32)
            sq += tl.sum(O2 * O2, axis=1)
    if HAS_NEXT:
        tl.store(H_ptr + offs_m[:, None] * NP + ar_np[None, :], acc, mask=mask_m[:, None])
        tl.store(sq_ptr + offs_m, sq, mask=mask_m)


# ----------------------------------------------------------------------------------------------
# backward kernels
# ----------------------------------------------------------------------------------------------
@triton.jit
def _post_bwd_gf_kernel(go_ptr, post_ptr, gf_ptr, M, C, K,
                        n: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    pid_m = tl.program_id(0)
    c0 = tl.program_id(1) * BC
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    ar_n = tl.arange(0, n)
    ar_c = tl.arange(0, BC)
    post = tl.load(post_ptr + offs_m[:, None] * n + ar_n[None, :], mask=mask_m[:, None], other=0.0)
    GO = tl.load(go_ptr + offs_m[:, None, None] * K + ar_n[None, :, None] * C + c0 + ar_c[None, None, :],
                 mask=mask_m[:, None, None], other=0.0).to(tl.float32)
    gf = tl.sum(GO * post[:, :, None], axis=1)
    tl.store(gf_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], gf.to(gf_ptr.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _pre_bwd_reduce_kernel(x_ptr, go_ptr, f_ptr, gu_ptr, w_ptr, H_ptr, sq_ptr, s_ptr, alpha_ptr, beta_ptr,
                           gH_ptr, gsq_ptr, cagg_ptr, part_ptr, hist_ptr,
                           M, C, K, eps_rms,
                           n: tl.constexpr, NP: tl.constexpr, NPART: tl.constexpr, ITERS: tl.constexpr,
                           BM: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    ar_n = tl.arange(0, n)
    ar_c = tl.arange(0, BC)
    rr = ar_n[:, None] * n + ar_n[None, :]
    m2 = mask_m[:, None]
    m3 = mask_m[:, None, None]

    xv = tl.zeros([BM, n], dtype=tl.float32)        # <x_i, w * g_u>
    fg = tl.zeros([BM, n], dtype=tl.float32)        # <f, g_out_j>
    G = tl.zeros([BM, n, n], dtype=tl.float32)      # <x_i, x_k>
    XG = tl.zeros([BM, n, n], dtype=tl.float32)     # <x_i, g_out_j>
    for c0 in range(0, C, BC):
        off3 = offs_m[:, None, None] * K + ar_n[None, :, None] * C + c0 + ar_c[None, None, :]
        X3 = tl.load(x_ptr + off3, mask=m3, other=0.0).to(tl.float32)
        GO3 = tl.load(go_ptr + off3, mask=m3, other=0.0).to(tl.float32)
        F = tl.load(f_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], mask=m2, other=0.0).to(tl.float32)
        V = tl.load(gu_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], mask=m2, other=0.0).to(tl.float32) \
            * tl.load(w_ptr + c0 + ar_c).to(tl.float32)[None, :]
        xv += tl.sum(X3 * V[:, None, :], axis=2)
        fg += tl.sum(GO3 * F[:, None, :], axis=2)
        for i in tl.static_range(n):
            Xi = tl.load(x_ptr + offs_m[:, None] * K + i * C + c0 + ar_c[None, :], mask=m2, other=0.0).to(tl.float32)
            sel = (ar_n == i)[None, :, None]
            G += tl.where(sel, tl.sum(Xi[:, None, :] * X3, axis=2)[:, None, :], 0.0)
            XG += tl.where(sel, tl.sum(Xi[:, None, :] * GO3, axis=2)[:, None, :], 0.0)

    Hpre, Hpost, Hres, r, h_pre, h_post, h_res = _load_mix_inputs(H_ptr, sq_ptr, alpha_ptr, beta_ptr, offs_m, mask_m,
                                                                  K, eps_rms, n, NP)
    a0 = tl.load(alpha_ptr)
    a1 = tl.load(alpha_ptr + 1)
    a2 = tl.load(alpha_ptr + 2)
    pre = tl.sigmoid(h_pre)
    post = 2.0 * tl.sigmoid(h_post)
    s = tl.load(s_ptr + offs_m, mask=mask_m, other=0.0)

    # RMSNorm backward folded into the aggregate: g_agg = s * w g_u - cagg * agg
    cagg = s * s * s * tl.sum(pre * xv, axis=1) / C
    g_pre = s[:, None] * xv - cagg[:, None] * tl.sum(G * pre[:, None, :], axis=2)
    g_hpre = g_pre * pre * (1.0 - pre)
    g_hpost = fg * post * (1.0 - 0.5 * post)
    g_hres = _sinkhorn_bwd(h_res, XG, hist_ptr, offs_m, mask_m, n, ITERS)

    # h = H * alpha * r + beta,   r = rsqrt(sum(x^2) / K + eps)
    tl.store(gH_ptr + offs_m[:, None] * NP + ar_n[None, :], g_hpre * (a0 * r)[:, None], mask=m2)
    tl.store(gH_ptr + offs_m[:, None] * NP + n + ar_n[None, :], g_hpost * (a1 * r)[:, None], mask=m2)
    tl.store(gH_ptr + offs_m[:, None, None] * NP + 2 * n + rr[None, :, :], g_hres * (a2 * r)[:, None, None], mask=m3)
    dpre = tl.sum(g_hpre * Hpre, axis=1)
    dpost = tl.sum(g_hpost * Hpost, axis=1)
    dres = tl.sum(tl.sum(g_hres * Hres, axis=2), axis=1)
    g_r = a0 * dpre + a1 * dpost + a2 * dres
    tl.store(gsq_ptr + offs_m, -0.5 * g_r * r * r * r / K, mask=mask_m)
    tl.store(cagg_ptr + offs_m, cagg, mask=mask_m)

    # per-program partial sums of d alpha (3) and d beta (N); summed on the host side
    part = part_ptr + pid * NPART
    tl.store(part + 0, tl.sum(dpre * r, axis=0))
    tl.store(part + 1, tl.sum(dpost * r, axis=0))
    tl.store(part + 2, tl.sum(dres * r, axis=0))
    tl.store(part + 3 + ar_n, tl.sum(g_hpre, axis=0))
    tl.store(part + 3 + n + ar_n, tl.sum(g_hpost, axis=0))
    tl.store(part + 3 + 2 * n + rr, tl.sum(g_hres, axis=0))


@triton.jit
def _pre_bwd_dx_kernel(x_ptr, go_ptr, gu_ptr, w_ptr, pre_ptr, R_ptr, s_ptr, cagg_ptr, gsq_ptr, gH_ptr, phi_ptr,
                       postprev_ptr, gx_ptr, gfprev_ptr, gw_part_ptr,
                       M, C, K, N,
                       n: tl.constexpr, NP: tl.constexpr, HAS_PREV: tl.constexpr,
                       BM: tl.constexpr, BC: tl.constexpr):
    """One (token block, column block) tile of grad_x, all n streams. d phi = g_H^T x is left to
    cuBLAS (faster than accumulating it here); d norm-weight is written as per-token-block partials."""
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    c0 = pid_c * BC
    ar_n = tl.arange(0, n)
    ar_c = tl.arange(0, BC)
    ar_np = tl.arange(0, NP)
    ar_kk = tl.arange(0, n * BC)
    col = (ar_kk // BC) * C + c0 + (ar_kk % BC)    # flat (stream, c) -> column in K
    rr = ar_n[:, None] * n + ar_n[None, :]
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    m2 = mask_m[:, None]

    w = tl.load(w_ptr + c0 + ar_c).to(tl.float32)
    X2 = tl.load(x_ptr + offs_m[:, None] * K + col[None, :], mask=m2, other=0.0).to(tl.float32)
    X3 = tl.reshape(X2, (BM, n, BC))
    GU = tl.load(gu_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], mask=m2, other=0.0).to(tl.float32)
    pre = tl.load(pre_ptr + offs_m[:, None] * n + ar_n[None, :], mask=m2, other=0.0)
    R = tl.load(R_ptr + offs_m[:, None, None] * (n * n) + rr[None, :, :], mask=mask_m[:, None, None], other=0.0)
    s = tl.load(s_ptr + offs_m, mask=mask_m, other=0.0)
    cagg = tl.load(cagg_ptr + offs_m, mask=mask_m, other=0.0)
    gsq = tl.load(gsq_ptr + offs_m, mask=mask_m, other=0.0)
    gH = tl.load(gH_ptr + offs_m[:, None] * NP + ar_np[None, :], mask=m2, other=0.0)
    phiC = tl.load(phi_ptr + ar_np[:, None] * K + col[None, :], mask=(ar_np < N)[:, None], other=0.0)  # (NP, n*BC)

    agg = tl.sum(X3 * pre[:, :, None], axis=1).to(gx_ptr.dtype.element_ty).to(tl.float32)
    g_agg = s[:, None] * GU * w[None, :] - cagg[:, None] * agg
    GX3 = pre[:, :, None] * g_agg[:, None, :] + 2.0 * X3 * gsq[:, None, None]
    for j in tl.static_range(n):
        GOj = tl.load(go_ptr + offs_m[:, None] * K + j * C + c0 + ar_c[None, :], mask=m2, other=0.0).to(tl.float32)
        Rj = tl.sum(tl.where((ar_n == j)[None, None, :], R, 0.0), axis=2)   # R[:, :, j]
        GX3 += Rj[:, :, None] * GOj[:, None, :]
    GX2 = tl.reshape(GX3, (BM, n * BC)) + tl.dot(gH, phiC, input_precision="tf32")
    GXb = GX2.to(gx_ptr.dtype.element_ty)
    tl.store(gx_ptr + offs_m[:, None] * K + col[None, :], GXb, mask=m2)
    if HAS_PREV:
        postp = tl.load(postprev_ptr + offs_m[:, None] * n + ar_n[None, :], mask=m2, other=0.0)
        gf = tl.sum(tl.reshape(GXb.to(tl.float32), (BM, n, BC)) * postp[:, :, None], axis=1)
        tl.store(gfprev_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], gf.to(gfprev_ptr.dtype.element_ty), mask=m2)
    gw = tl.sum(GU * (agg * s[:, None]).to(gx_ptr.dtype.element_ty).to(tl.float32), axis=0)
    tl.store(gw_part_ptr + pid_m * C + c0 + ar_c, gw)


# ----------------------------------------------------------------------------------------------
# launchers. Every launcher takes an optional cfg dict overriding its block sizes / warps
# (used by scripts/tune_fused_kernels.py).
# ----------------------------------------------------------------------------------------------
def _block_c(C, n, elems):
    bc = max(8, min(triton.next_power_of_2(C), elems // n))
    assert C % bc == 0, f"hidden size {C} must be a multiple of {bc}"
    return bc


# Block sizes found by scripts/tune_fused_kernels.py on an H200 (M = 8192, n = 4, C = 1024);
# BC is expressed as elements per token-row (n * BC) so the same tile size carries over to other n.
DEFAULTS = {
    # n >= 8: 2n + n^2 = 80 mixes pad to 128 rows, so a BK=256 phi tile no longer fits in shared memory
    "proj": lambda n, C: dict(BM=64, BK=_block_c(n * C, 1, 256 if n <= 4 else 64), num_warps=4, BF16X2=True),
    "pre_fwd": lambda n, C: dict(BM=4, BC=_block_c(C, n, 2048), num_warps=2),
    # FUSE_PROJ=False: combine only (BM=4, n*BC=1024); with the projection epilogue the best tile is
    # BM=32, n*BC=64 and the kernel is ~2x slower than combine + a separate projection
    "post_fwd": lambda n, C: dict(BM=4, BC=_block_c(C, n, 1024), num_warps=2, FUSE_PROJ=False, BF16X2=True),
    "post_bwd_gf": lambda n, C: dict(BM=8, BC=_block_c(C, n, 256), num_warps=4),
    "pre_bwd_reduce": lambda n, C: dict(BM=4, BC=_block_c(C, n, 128), num_warps=2),
    "pre_bwd_dx": lambda n, C: dict(BM=32, BC=_block_c(C, n, 128), num_warps=4 if n <= 4 else 8),
}


def _load_tuned():
    """Optional per-GPU overrides of DEFAULTS: MHC_TUNED_CONFIGS=<json written by
    scripts/tune_fused_kernels.py --json>. Only entries with use_best=true override; their column tile
    is stored as elements per token row ("elems" = n * BC) and re-derived for each C with _block_c."""
    path = os.environ.get("MHC_TUNED_CONFIGS")
    if not path:
        return {}
    with open(path) as f:
        kernels = json.load(f)["kernels"]
    return {k: v["config"] for k, v in kernels.items() if v.get("use_best")}


TUNED = _load_tuned()


def _cfg(name, n, C, cfg):
    out = DEFAULTS[name](n, C)
    t = TUNED.get(name)
    if t is not None:
        t = dict(t)
        if "elems" in t:
            t["BC"] = _block_c(C, n, t.pop("elems"))
        out.update(t)
    out.update(cfg or {})
    return out


def mhc_proj(x3, phi, cfg=None):
    """H = x phi^T (M, NP) and sum(x^2) (M,). phi fp32; cfg BF16X2 picks the bf16x2 (default) or tf32 MMA."""
    M, n, C = x3.shape
    K, N, NP = n * C, mix_count(n), padded_mix_count(n)
    c = _cfg("proj", n, C, cfg)
    H = torch.empty(M, NP, device=x3.device, dtype=torch.float32)
    sq = torch.empty(M, device=x3.device, dtype=torch.float32)
    assert K % c["BK"] == 0
    _proj_kernel[(triton.cdiv(M, c["BM"]),)](x3, phi, H, sq, M, K, N, NP=NP, BM=c["BM"], BK=c["BK"],
                                             BF16X2=c["BF16X2"], num_warps=c["num_warps"])
    return H, sq


def mhc_pre_fwd(x3, H, sq, alpha, beta, w, iters, eps_rms, eps_norm, cfg=None):
    M, n, C = x3.shape
    c = _cfg("pre_fwd", n, C, cfg)
    u = torch.empty(M, C, device=x3.device, dtype=x3.dtype)
    pre = torch.empty(M, n, device=x3.device, dtype=torch.float32)
    post = torch.empty_like(pre)
    R = torch.empty(M, n, n, device=x3.device, dtype=torch.float32)
    s = torch.empty(M, device=x3.device, dtype=torch.float32)
    _pre_fwd_kernel[(triton.cdiv(M, c["BM"]),)](x3, H, sq, alpha, beta, w, u, pre, post, R, s, M, C, n * C,
                                                eps_rms, eps_norm, n=n, NP=padded_mix_count(n), ITERS=iters,
                                                BM=c["BM"], BC=c["BC"], num_warps=c["num_warps"])
    return u, pre, post, R, s


def mhc_post_fwd(f2, x3, post, R, phi_next, cfg=None, cfg_proj=None):
    """out = post * f + R^T x and, if phi_next is given, the next block's projection H / sum(out^2).
    By default the projection is a separate mhc_proj on `out` (cheaper: the combine kernel alone runs
    near bandwidth, while a projection epilogue forces small tiles); FUSE_PROJ=True folds it in."""
    M, n, C = x3.shape
    c = _cfg("post_fwd", n, C, cfg)
    out = torch.empty_like(x3)
    has_next = phi_next is not None
    fuse = has_next and c["FUSE_PROJ"]
    NP = padded_mix_count(n)
    H = torch.empty(M, NP, device=x3.device, dtype=torch.float32) if fuse else None
    sq = torch.empty(M, device=x3.device, dtype=torch.float32) if fuse else None
    _post_fwd_kernel[(triton.cdiv(M, c["BM"]),)](f2, x3, post, R, out, phi_next if fuse else x3,
                                                 H if fuse else out, sq if fuse else out,
                                                 M, C, n * C, mix_count(n), n=n, NP=NP, HAS_NEXT=fuse,
                                                 BF16X2=c["BF16X2"], BM=c["BM"], BC=c["BC"], num_warps=c["num_warps"])
    if has_next and not fuse:
        H, sq = mhc_proj(out, phi_next, cfg_proj)
    return out, H, sq


def mhc_post_bwd_gf(go3, post, cfg=None):
    M, n, C = go3.shape
    c = _cfg("post_bwd_gf", n, C, cfg)
    gf = torch.empty(M, C, device=go3.device, dtype=go3.dtype)
    _post_bwd_gf_kernel[(triton.cdiv(M, c["BM"]), C // c["BC"])](go3, post, gf, M, C, n * C, n=n, BM=c["BM"],
                                                                 BC=c["BC"], num_warps=c["num_warps"])
    return gf


def mhc_pre_bwd(x3, go3, f2, gu2, w, phi, alpha, beta, H, sq, pre, R, s, iters, eps_rms, post_prev,
                cfg_reduce=None, cfg_dx=None):
    """Returns grad_x (M, n, C), d phi (N, K), d alpha, d beta, d w, and g_f of the previous block (or None)."""
    M, n, C = x3.shape
    K, N, NP = n * C, mix_count(n), padded_mix_count(n)
    dev = x3.device

    c1 = _cfg("pre_bwd_reduce", n, C, cfg_reduce)
    gH = torch.zeros(M, NP, device=dev, dtype=torch.float32)
    gsq = torch.empty(M, device=dev, dtype=torch.float32)
    cagg = torch.empty(M, device=dev, dtype=torch.float32)
    hist = torch.empty(M, iters, 2, n, device=dev, dtype=torch.float32)
    grid1 = triton.cdiv(M, c1["BM"])
    NPART = triton.next_power_of_2(3 + N)
    part = torch.empty(grid1, NPART, device=dev, dtype=torch.float32)
    _pre_bwd_reduce_kernel[(grid1,)](x3, go3, f2, gu2, w, H, sq, s, alpha, beta, gH, gsq, cagg, part, hist,
                                     M, C, K, eps_rms, n=n, NP=NP, NPART=NPART, ITERS=iters,
                                     BM=c1["BM"], BC=c1["BC"], num_warps=c1["num_warps"])

    c2 = _cfg("pre_bwd_dx", n, C, cfg_dx)
    grid_m = triton.cdiv(M, c2["BM"])
    gx = torch.empty_like(x3)
    has_prev = post_prev is not None
    gf_prev = torch.empty(M, C, device=dev, dtype=x3.dtype) if has_prev else None
    gw_part = torch.empty(grid_m, C, device=dev, dtype=torch.float32)
    _pre_bwd_dx_kernel[(grid_m, C // c2["BC"])](x3, go3, gu2, w, pre, R, s, cagg, gsq, gH, phi,
                                                post_prev if has_prev else pre, gx, gf_prev if has_prev else gx,
                                                gw_part, M, C, K, N, n=n, NP=NP, HAS_PREV=has_prev,
                                                BM=c2["BM"], BC=c2["BC"], num_warps=c2["num_warps"])
    psum = part.sum(0)
    dalpha = psum[:3]
    dbeta = psum[3:3 + N]
    # d phi = g_H^T x on cuBLAS: bf16 inputs, fp32 accumulation and output
    dphi = torch.mm(gH[:, :N].T.to(x3.dtype), x3.view(M, K), out_dtype=torch.float32)
    dw = gw_part.sum(0)
    return gx, dphi, dalpha, dbeta, dw, gf_prev


# ----------------------------------------------------------------------------------------------
# forward v2 (from the ypeng12 branch, in this layer's (M, n, C) layout): 2 kernels per mHC block
#
#   _post_proj  (generated with the n = 4 streams unrolled into 2-D tiles:
#               layers/kernels/mhc_post_proj_gen.py, scripts/gen_post_proj.py)
#               x' = post * f + R^T x  AND  the next block's projection partials (x' phi^T, sum x'^2)
#               in the same pass, while x' is still in registers. phi is split into bf16 hi + lo ONCE
#               per weight version (phi_split, cached), laid out (2, K, NP) with stream-interleaved
#               rows, so a step is one (rows, n*BC) x (n*BC, cols) MMA; no per-tile split, no fp32 copy. Writes partial sums over a
#               slice of C: with few tokens C is split across programs (SPLIT > 1) to fill the GPU.
#               Without a combine (first block) it is the projection alone.
#   _pre_part   reduces the partials, writes H / sum x^2 (for the backward), then mix scaling +
#               sigmoid + Sinkhorn + aggregate + the sublayer RMSNorm. One program per token, the
#               whole row in registers, so u is written once (no second normalisation pass).
#
# Same math and rounding as _proj + _pre_fwd + _post_fwd (TE conventions), and the same tensors are
# handed to the backward (H, sq, pre, post, R, s), so the backward kernels above are unchanged.
# ----------------------------------------------------------------------------------------------
_PHI_SPLIT = {}  # id(phi) -> (weakref to phi, (version, dtype), split); see phi_split


def phi_split(phi, n, dtype=torch.bfloat16):
    """phi (N, K = n*C) fp32 -> (2, K, NP) [hi, lo] in dtype, hi + lo == phi to ~2^-16 relative, columns
    padded to NP (zeros). Rows are stream-interleaved: row c*n + j holds phi[:, j*C + c], the column
    order of the (rows, n*BC) MMA tile the post_proj kernels build, so a step's rows are contiguous. Cached per weight tensor (pass the Parameter itself, not a fresh .detach()): an
    optimizer step updates phi in place, bumps its version and triggers one recompute; the entry is
    dropped when the tensor is freed. Keyed by id + weakref identity check, not by address (a freed
    weight's address is reused by the next allocation)."""
    key = id(phi)
    hit = _PHI_SPLIT.get(key)
    if hit is not None and hit[0]() is phi and hit[1] == (phi._version, dtype):
        return hit[2]
    N, K = phi.shape
    NP = padded_mix_count(n)
    with torch.no_grad():
        p = torch.zeros(K, NP, device=phi.device, dtype=torch.float32)
        p[:, :N] = phi.float().view(N, n, K // n).permute(2, 1, 0).reshape(K, N)
        hi = p.to(dtype)
        lo = (p - hi.float()).to(dtype)
        out = torch.stack([hi, lo]).contiguous()
    _PHI_SPLIT[key] = (weakref.ref(phi, lambda _, k=key: _PHI_SPLIT.pop(k, None)), (phi._version, dtype), out)
    return out


@triton.jit
def _pre_part_kernel(x_ptr, Hp_ptr, sqp_ptr, alpha_ptr, beta_ptr, w_ptr,
                     u_ptr, H_ptr, sq_ptr, pre_ptr, post_ptr, R_ptr, s_ptr,
                     M, C, K, SPLIT, eps_rms, eps_norm,
                     n: tl.constexpr, NP: tl.constexpr, ITERS: tl.constexpr,
                     BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ar_n = tl.arange(0, n)
    rr = ar_n[:, None] * n + ar_n[None, :]
    offs_s = tl.arange(0, BLOCK_S)
    ms = offs_s < SPLIT
    srow = offs_s.to(tl.int64) * M + row

    # reduce the projection partials (all splits in one load each) and keep H / sum x^2 for the backward
    Hpre = tl.sum(tl.load(Hp_ptr + srow[:, None] * NP + ar_n[None, :], mask=ms[:, None], other=0.0), axis=0)
    Hpost = tl.sum(tl.load(Hp_ptr + srow[:, None] * NP + n + ar_n[None, :], mask=ms[:, None], other=0.0), axis=0)
    Hres = tl.sum(tl.load(Hp_ptr + srow[:, None, None] * NP + 2 * n + rr[None, :, :], mask=ms[:, None, None],
                          other=0.0), axis=0)
    sq = tl.sum(tl.load(sqp_ptr + srow, mask=ms, other=0.0), axis=0)
    tl.store(H_ptr + row * NP + ar_n, Hpre)
    tl.store(H_ptr + row * NP + n + ar_n, Hpost)
    tl.store(H_ptr + row * NP + 2 * n + rr, Hres)
    tl.store(sq_ptr + row, sq)

    # mix scaling (as _load_mix_inputs), sigmoid, Sinkhorn (as _sinkhorn_fwd)
    r = tl.rsqrt(sq / K + eps_rms)
    a0 = tl.load(alpha_ptr)
    a1 = tl.load(alpha_ptr + 1)
    a2 = tl.load(alpha_ptr + 2)
    pre = tl.sigmoid(Hpre * (a0 * r) + tl.load(beta_ptr + ar_n))
    post = 2.0 * tl.sigmoid(Hpost * (a1 * r) + tl.load(beta_ptr + n + ar_n))
    h_res = Hres * (a2 * r) + tl.load(beta_ptr + 2 * n + rr)
    A = tl.exp(h_res - tl.max(h_res, axis=1)[:, None])
    for _ in range(ITERS):
        A = A / tl.sum(A, axis=1)[:, None]
        A = A / tl.sum(A, axis=0)[None, :]
    tl.store(pre_ptr + row * n + ar_n, pre)
    tl.store(post_ptr + row * n + ar_n, post)
    tl.store(R_ptr + row * (n * n) + rr, A)

    # aggregate + RMSNorm on the whole row (same rounding as _pre_fwd / torch's rms_norm)
    offs_c = tl.arange(0, BLOCK_C)
    mc = offs_c < C
    X = tl.load(x_ptr + row * K + ar_n[:, None] * C + offs_c[None, :], mask=mc[None, :], other=0.0).to(tl.float32)
    agg = tl.sum(X * pre[:, None], axis=0).to(u_ptr.dtype.element_ty).to(tl.float32)
    s = tl.rsqrt(tl.sum(agg * agg, axis=0) / C + eps_norm)
    tl.store(s_ptr + row, s)
    w = tl.load(w_ptr + offs_c, mask=mc, other=0.0).to(tl.float32)
    y = (agg * s).to(u_ptr.dtype.element_ty).to(tl.float32) * w
    tl.store(u_ptr + row * C + offs_c, y.to(u_ptr.dtype.element_ty), mask=mc)


# Smallest slice of C per _post_proj program. With few tokens a program per (token block, slice)
# keeps the GPU busy and each program runs only 1-2 loop steps (ypeng12: at M = 1 a 256-channel
# slice cost ~4 us of serial phi loads; 64 channels removes most of it).
MIN_C_PER_SPLIT = 64
SPLIT_ROWS = 32

def _split_for(M, C, device):
    want = triton.cdiv(2 * num_sms(device), triton.cdiv(M, SPLIT_ROWS))
    split = max(1, min(want, C // MIN_C_PER_SPLIT))
    c_per = triton.cdiv(triton.cdiv(C, split), 64) * 64
    return triton.cdiv(C, c_per), c_per


def mhc_post_proj(f2, x3, post, R, phis):
    """forward v2, first half. f2 (M, C) sublayer output or None (no combine: projection of x3 only),
    x3 (M, n, C), post (M, n), R (M, n, n), phis = phi_split(phi_next) or None (no projection).
    Returns x' (M, n, C) (x3 itself without combine) and the partials (H_part (S, M, NP), sq_part (S, M))
    or None."""
    M, n, C = x3.shape
    K, NP = n * C, padded_mix_count(n)
    has_combine, has_proj = f2 is not None, phis is not None
    assert has_combine or has_proj
    split, c_per = _split_for(M, C, x3.device) if has_proj else (1, C)
    out = torch.empty_like(x3) if has_combine else x3
    Hp = torch.empty(split, M, NP, device=x3.device, dtype=torch.float32) if has_proj else None
    sqp = torch.empty(split, M, device=x3.device, dtype=torch.float32) if has_proj else None
    d = x3
    grid = lambda m: (triton.cdiv(M, m["BM"]), split)
    _gen.KERNELS[n][grid](f2 if has_combine else d, x3, post if has_combine else d, R if has_combine else d,
                          out, phis if has_proj else d, Hp if has_proj else d, sqp if has_proj else d,
                          M, C, K, c_per, split, NP=NP, HAS_COMBINE=has_combine, HAS_PROJ=has_proj)
    return out, ((Hp, sqp) if has_proj else None)


def mhc_pre_part(x3, part, alpha, beta, w, iters, eps_rms, eps_norm):
    """forward v2, second half: partials -> u (M, C) and the tensors the backward needs:
    H (M, NP), sq (M,), pre (M, n), post (M, n), R (M, n, n), s (M,)."""
    M, n, C = x3.shape
    NP = padded_mix_count(n)
    Hp, sqp = part
    dev = x3.device
    u = torch.empty(M, C, device=dev, dtype=x3.dtype)
    H = torch.empty(M, NP, device=dev, dtype=torch.float32)
    sq = torch.empty(M, device=dev, dtype=torch.float32)
    pre = torch.empty(M, n, device=dev, dtype=torch.float32)
    post = torch.empty_like(pre)
    R = torch.empty(M, n, n, device=dev, dtype=torch.float32)
    s = torch.empty(M, device=dev, dtype=torch.float32)
    BLOCK_C = triton.next_power_of_2(C)
    assert n * BLOCK_C <= 32768, "row does not fit in one program"
    _pre_part_kernel[(M,)](x3, Hp, sqp, alpha, beta, w, u, H, sq, pre, post, R, s,
                           M, C, n * C, Hp.shape[0], eps_rms, eps_norm, n=n, NP=NP, ITERS=iters,
                           BLOCK_S=max(2, triton.next_power_of_2(Hp.shape[0])), BLOCK_C=BLOCK_C,
                           num_warps=min(16, max(4, n * BLOCK_C // 1024)))
    return u, H, sq, pre, post, R, s
