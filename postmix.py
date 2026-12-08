"""
Level 4 ("post-mix"): move mHC's stream aggregation and RMSNorm past the next GEMM, so that GEMM is
a plain cuBLAS call with no prologue.

The sub-layer input is h = RMSNorm(sum_i pre_i x_i) * w = rstd * sum_i pre_i (x_i * w), with rstd and
pre_i per-token scalars. The GEMM is linear, so

    h @ W^T = sum_i coef_i * (x_i @ W'^T),     coef_i = pre_i * rstd,   W' = W diag(w)  (folded once)

With the residual stored stream-major, x (M, 4, C), the four x_i @ W'^T are one GEMM over 4M rows,
(4M, C) @ W'^T -> (M, 4, N), and a small kernel mixes the 4 rows of each token with coef (fused with
the bias and, for the MLP, with SwiGLU). rstd comes from the stream Gram matrix G = x x^T (4 x 4 per
token): ||h||^2 = pre^T G pre, so nothing has to read x again.

Cost model: 4x the GEMM FLOPs, same weight bytes. Decode GEMMs are bound by reading W, so 4M rows
cost about what M rows do until 4M reaches the GEMM's compute/bandwidth crossover; prefill GEMMs
are compute bound, so this is a decode-only path (gemm_scaling.py measures the crossover).

Kernels here:
  combine_project_sm : K1 for the stream-major layout: x_new = y H_post + x H_res, projection
                       partials, sum of squares, Gram partials; optionally (FUSE_COEF) the last
                       program of each row block reduces the partials and runs scale + Sinkhorn +
                       coef, so no separate kernel sits between the previous GEMM and the next one
  mix / mix_swiglu   : out = sum_i coef_i Y_i + bias   (and a * silu(g) for the MLP)
"""
import torch
import triton
import triton.language as tl

import fused_mhc as fm
from fused_mhc import sinkhorn

N = 4


def _configs():
    return [
        triton.Config({"BLOCK_M": bm, "STEP_C": sc}, num_warps=w, num_stages=st)
        for bm in (16, 32, 64)
        for sc in (32, 64, 128)
        for w in (4, 8)
        for st in (2, 3)
    ]


def _prune(configs, named_args, **kwargs):
    cap = max(16, triton.next_power_of_2(named_args["M"]))
    return [c for c in configs if c.kwargs["BLOCK_M"] <= cap] or configs[:1]


@triton.jit
def _row_coef(hpart_ptr, sspart_ptr, gpart_ptr, alpha_ptr, beta_ptr, coef_ptr, hpost_ptr, hres_ptr,
              offs_m, mask_m, M, C, S, ms_eps, norm_eps, sk_eps, ITERS: tl.constexpr, BLOCK_M: tl.constexpr):
    """For the rows offs_m: reduce S partials, scale + sigmoid + Sinkhorn, coef = pre * rstd.
    Same arithmetic as fused_mhc K2 / gemm_mhc._mhc_coef_kernel, vectorised over BLOCK_M rows."""
    j4 = tl.arange(0, 4)
    j16 = tl.arange(0, 16)
    mm = mask_m[:, None]
    h_pre = tl.zeros((BLOCK_M, 4), dtype=tl.float32)
    h_post = tl.zeros((BLOCK_M, 4), dtype=tl.float32)
    h_res = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    g = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for s in range(S):
        b = (s * M + offs_m).to(tl.int64)
        hp = hpart_ptr + b[:, None] * 32
        # .cg: read from L2, partials were written by other programs of this launch
        h_pre += tl.load(hp + j4[None, :], mask=mm, other=0.0, cache_modifier=".cg")
        h_post += tl.load(hp + 4 + j4[None, :], mask=mm, other=0.0, cache_modifier=".cg")
        h_res += tl.load(hp + 8 + j16[None, :], mask=mm, other=0.0, cache_modifier=".cg")
        g += tl.load(gpart_ptr + b[:, None] * 16 + j16[None, :], mask=mm, other=0.0, cache_modifier=".cg")
        ss += tl.load(sspart_ptr + b, mask=mask_m, other=0.0, cache_modifier=".cg")

    inv_rms = (1.0 / tl.sqrt(ss / (4 * C) + ms_eps))[:, None]
    a0 = tl.load(alpha_ptr)
    a1 = tl.load(alpha_ptr + 1)
    a2 = tl.load(alpha_ptr + 2)
    pre = tl.sigmoid(tl.fma(h_pre * a0, inv_rms, tl.load(beta_ptr + j4)[None, :]))
    post = 2 * tl.sigmoid(tl.fma(h_post * a1, inv_rms, tl.load(beta_ptr + 4 + j4)[None, :]))
    res = tl.reshape(tl.fma(h_res * a2, inv_rms, tl.load(beta_ptr + 8 + j16)[None, :]), (BLOCK_M, 4, 4))
    # Sinkhorn on BLOCK_M matrices at once (fused_mhc.sinkhorn, with a leading row axis)
    P = tl.exp(res - tl.max(res, axis=2)[:, :, None])
    P = P / tl.sum(P, axis=2)[:, :, None] + sk_eps
    P = P / (tl.sum(P, axis=1)[:, None, :] + sk_eps)
    for _ in range(ITERS - 1):
        P = P / (tl.sum(P, axis=2)[:, :, None] + sk_eps)
        P = P / (tl.sum(P, axis=1)[:, None, :] + sk_eps)
    om = offs_m.to(tl.int64)[:, None]
    tl.store(hres_ptr + om * 16 + j16[None, :], tl.reshape(P, (BLOCK_M, 16)), mask=mm)
    tl.store(hpost_ptr + om * 4 + j4[None, :], post, mask=mm)

    G = tl.reshape(g, (BLOCK_M, 4, 4))
    hh = tl.sum(tl.sum(pre[:, :, None] * G * pre[:, None, :], axis=2), axis=1)
    rstd = tl.rsqrt(hh / C + norm_eps)
    tl.store(coef_ptr + om * 4 + j4[None, :], pre * rstd[:, None], mask=mm)


@triton.autotune(configs=_configs(), key=["M", "C", "SPLIT", "HAS_COMBINE", "FUSE_COEF"],
                 prune_configs_by={"early_config_prune": _prune},
                 reset_to_zero=["cnt_ptr"])
@triton.jit
def _combine_project_sm_kernel(
    f_ptr,  # (M, C) sub-layer output y
    hpost_ptr,  # (M, 4) fp32
    x_ptr,  # (M, 4, C) residual, stream-major
    hres_ptr,  # (M, 4, 4) fp32
    phi4_ptr,  # (4, C, 32) fp32 (fused_mhc.prep_phi; same for both layouts)
    xout_ptr,  # (M, 4, C)
    hpart_ptr,  # (SPLIT, M, 32)
    sspart_ptr,  # (SPLIT, M)
    gpart_ptr,  # (SPLIT, M, 16)
    cnt_ptr,  # (row blocks,) int32 arrival counters, zero between launches (FUSE_COEF)
    alpha_ptr, beta_ptr,  # next sub-layer's mHC scale / bias (FUSE_COEF)
    coef_ptr, hpost_out_ptr, hres_out_ptr,  # (M, 4), (M, 4), (M, 16) outputs (FUSE_COEF)
    M, C, C_PER_SPLIT, SPLIT, ms_eps, norm_eps, sk_eps,
    HAS_COMBINE: tl.constexpr,
    FUSE_COEF: tl.constexpr,
    ITERS: tl.constexpr,
    PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    STEP_C: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    rowx = offs_m.to(tl.int64)[:, None] * (4 * C)
    rowc = offs_m.to(tl.int64)[:, None] * C
    offs_n = tl.arange(0, 32)

    if HAS_COMBINE:
        hp = hpost_ptr + offs_m * 4
        hp0 = tl.load(hp + 0, mask=mask_m, other=0.0)[:, None]
        hp1 = tl.load(hp + 1, mask=mask_m, other=0.0)[:, None]
        hp2 = tl.load(hp + 2, mask=mask_m, other=0.0)[:, None]
        hp3 = tl.load(hp + 3, mask=mask_m, other=0.0)[:, None]
        hr = hres_ptr + offs_m * 16
        r00 = tl.load(hr + 0, mask=mask_m, other=0.0)[:, None]
        r01 = tl.load(hr + 1, mask=mask_m, other=0.0)[:, None]
        r02 = tl.load(hr + 2, mask=mask_m, other=0.0)[:, None]
        r03 = tl.load(hr + 3, mask=mask_m, other=0.0)[:, None]
        r10 = tl.load(hr + 4, mask=mask_m, other=0.0)[:, None]
        r11 = tl.load(hr + 5, mask=mask_m, other=0.0)[:, None]
        r12 = tl.load(hr + 6, mask=mask_m, other=0.0)[:, None]
        r13 = tl.load(hr + 7, mask=mask_m, other=0.0)[:, None]
        r20 = tl.load(hr + 8, mask=mask_m, other=0.0)[:, None]
        r21 = tl.load(hr + 9, mask=mask_m, other=0.0)[:, None]
        r22 = tl.load(hr + 10, mask=mask_m, other=0.0)[:, None]
        r23 = tl.load(hr + 11, mask=mask_m, other=0.0)[:, None]
        r30 = tl.load(hr + 12, mask=mask_m, other=0.0)[:, None]
        r31 = tl.load(hr + 13, mask=mask_m, other=0.0)[:, None]
        r32 = tl.load(hr + 14, mask=mask_m, other=0.0)[:, None]
        r33 = tl.load(hr + 15, mask=mask_m, other=0.0)[:, None]

    acc = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
    g00 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    g01 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    g02 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    g03 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    g11 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    g12 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    g13 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    g22 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    g23 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    g33 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    c_begin = pid_s * C_PER_SPLIT
    c_end = tl.minimum(c_begin + C_PER_SPLIT, C)
    for c0 in range(c_begin, c_end, STEP_C):
        offs_c = c0 + tl.arange(0, STEP_C)
        mask_c = offs_c < c_end
        mk = mask_m[:, None] & mask_c[None, :]
        xp = x_ptr + rowx + offs_c[None, :]  # stream i at + i * C: four contiguous rows
        x0 = tl.load(xp, mask=mk, other=0.0).to(tl.float32)
        x1 = tl.load(xp + C, mask=mk, other=0.0).to(tl.float32)
        x2 = tl.load(xp + 2 * C, mask=mk, other=0.0).to(tl.float32)
        x3 = tl.load(xp + 3 * C, mask=mk, other=0.0).to(tl.float32)
        if HAS_COMBINE:
            f = tl.load(f_ptr + rowc + offs_c[None, :], mask=mk, other=0.0).to(tl.float32)
            o0 = f * hp0 + x0 * r00 + x1 * r10 + x2 * r20 + x3 * r30
            o1 = f * hp1 + x0 * r01 + x1 * r11 + x2 * r21 + x3 * r31
            o2 = f * hp2 + x0 * r02 + x1 * r12 + x2 * r22 + x3 * r32
            o3 = f * hp3 + x0 * r03 + x1 * r13 + x2 * r23 + x3 * r33
            dt = xout_ptr.dtype.element_ty
            b0 = o0.to(dt)
            b1 = o1.to(dt)
            b2 = o2.to(dt)
            b3 = o3.to(dt)
            op = xout_ptr + rowx + offs_c[None, :]
            tl.store(op, b0, mask=mk)
            tl.store(op + C, b1, mask=mk)
            tl.store(op + 2 * C, b2, mask=mk)
            tl.store(op + 3 * C, b3, mask=mk)
            x0 = b0.to(tl.float32)
            x1 = b1.to(tl.float32)
            x2 = b2.to(tl.float32)
            x3 = b3.to(tl.float32)
        g00 += tl.sum(x0 * x0, axis=1)
        g01 += tl.sum(x0 * x1, axis=1)
        g02 += tl.sum(x0 * x2, axis=1)
        g03 += tl.sum(x0 * x3, axis=1)
        g11 += tl.sum(x1 * x1, axis=1)
        g12 += tl.sum(x1 * x2, axis=1)
        g13 += tl.sum(x1 * x3, axis=1)
        g22 += tl.sum(x2 * x2, axis=1)
        g23 += tl.sum(x2 * x3, axis=1)
        g33 += tl.sum(x3 * x3, axis=1)
        pp = phi4_ptr + offs_c[:, None] * 32 + offs_n[None, :]
        pm = mask_c[:, None]
        acc = tl.dot(x0, tl.load(pp + 0 * C * 32, mask=pm, other=0.0), acc, input_precision=PRECISION)
        acc = tl.dot(x1, tl.load(pp + 1 * C * 32, mask=pm, other=0.0), acc, input_precision=PRECISION)
        acc = tl.dot(x2, tl.load(pp + 2 * C * 32, mask=pm, other=0.0), acc, input_precision=PRECISION)
        acc = tl.dot(x3, tl.load(pp + 3 * C * 32, mask=pm, other=0.0), acc, input_precision=PRECISION)

    base = pid_s.to(tl.int64) * M + offs_m
    tl.store(hpart_ptr + base[:, None] * 32 + offs_n[None, :], acc, mask=mask_m[:, None])
    tl.store(sspart_ptr + base, g00 + g11 + g22 + g33, mask=mask_m)
    gp = gpart_ptr + base * 16
    tl.store(gp + 0, g00, mask=mask_m)
    tl.store(gp + 1, g01, mask=mask_m)
    tl.store(gp + 2, g02, mask=mask_m)
    tl.store(gp + 3, g03, mask=mask_m)
    tl.store(gp + 4, g01, mask=mask_m)
    tl.store(gp + 5, g11, mask=mask_m)
    tl.store(gp + 6, g12, mask=mask_m)
    tl.store(gp + 7, g13, mask=mask_m)
    tl.store(gp + 8, g02, mask=mask_m)
    tl.store(gp + 9, g12, mask=mask_m)
    tl.store(gp + 10, g22, mask=mask_m)
    tl.store(gp + 11, g23, mask=mask_m)
    tl.store(gp + 12, g03, mask=mask_m)
    tl.store(gp + 13, g13, mask=mask_m)
    tl.store(gp + 14, g23, mask=mask_m)
    tl.store(gp + 15, g33, mask=mask_m)

    if FUSE_COEF:
        # Split-K "last block reduces" (the CUTLASS semaphore pattern): every program of this row
        # block publishes its partials, then bumps the counter with acq_rel semantics; the program
        # that arrives last sees all partials and finishes the row block, then re-arms the counter.
        tl.debug_barrier()
        arrived = tl.atomic_add(cnt_ptr + pid_m, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT - 1:
            tl.debug_barrier()
            _row_coef(hpart_ptr, sspart_ptr, gpart_ptr, alpha_ptr, beta_ptr, coef_ptr, hpost_out_ptr,
                      hres_out_ptr, offs_m, mask_m, M, C, SPLIT, ms_eps, norm_eps, sk_eps, ITERS, BLOCK_M)
            tl.atomic_xchg(cnt_ptr + pid_m, 0, sem="relaxed", scope="gpu")


@triton.jit
def _coef_kernel(hpart_ptr, sspart_ptr, gpart_ptr, alpha_ptr, beta_ptr, coef_ptr, hpost_ptr, hres_ptr,
                 M, C, S, ms_eps, norm_eps, sk_eps, ITERS: tl.constexpr, BLOCK_M: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    _row_coef(hpart_ptr, sspart_ptr, gpart_ptr, alpha_ptr, beta_ptr, coef_ptr, hpost_ptr, hres_ptr,
              offs_m, offs_m < M, M, C, S, ms_eps, norm_eps, sk_eps, ITERS, BLOCK_M)


@triton.jit
def _mix_kernel(y_ptr, coef_ptr, bias_ptr, out_ptr, M, NOUT, YSTRIDE,
                HAS_BIAS: tl.constexpr, SWIGLU: tl.constexpr, BLOCK_N: tl.constexpr):
    """out[m, n] = sum_i coef[m, i] Y[m, i, n] (+ bias[n]); Y rows are YSTRIDE apart.
    SWIGLU: Y holds [up | gate] (YSTRIDE = 2 NOUT), out = (up + b_up) * silu(gate + b_gate)."""
    m = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < NOUT
    c0 = tl.load(coef_ptr + m * 4)
    c1 = tl.load(coef_ptr + m * 4 + 1)
    c2 = tl.load(coef_ptr + m * 4 + 2)
    c3 = tl.load(coef_ptr + m * 4 + 3)
    yp = y_ptr + m * 4 * YSTRIDE + offs
    a = (c0 * tl.load(yp, mask=mask, other=0.0).to(tl.float32)
         + c1 * tl.load(yp + YSTRIDE, mask=mask, other=0.0).to(tl.float32)
         + c2 * tl.load(yp + 2 * YSTRIDE, mask=mask, other=0.0).to(tl.float32)
         + c3 * tl.load(yp + 3 * YSTRIDE, mask=mask, other=0.0).to(tl.float32))
    if HAS_BIAS:
        a += tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if SWIGLU:
        gq = yp + NOUT
        g = (c0 * tl.load(gq, mask=mask, other=0.0).to(tl.float32)
             + c1 * tl.load(gq + YSTRIDE, mask=mask, other=0.0).to(tl.float32)
             + c2 * tl.load(gq + 2 * YSTRIDE, mask=mask, other=0.0).to(tl.float32)
             + c3 * tl.load(gq + 3 * YSTRIDE, mask=mask, other=0.0).to(tl.float32))
        if HAS_BIAS:
            g += tl.load(bias_ptr + NOUT + offs, mask=mask, other=0.0).to(tl.float32)
        a = a * (g * tl.sigmoid(g))
    tl.store(out_ptr + m * NOUT + offs, a.to(out_ptr.dtype.element_ty), mask=mask)


# ----------------------------------------------------------------------------------------- wrappers
_COUNTERS = {}


def _counter(n, device):
    key = (n, device)
    if key not in _COUNTERS:  # zeroed once; the kernel re-arms it, so CUDA-graph replays are safe
        _COUNTERS[key] = torch.zeros(n, device=device, dtype=torch.int32)
    return _COUNTERS[key]


def combine_project_sm(y, H_post, x, H_res, phi4, coef_params=None, sinkhorn_eps=0.0, iters=20):
    """x: (M, 4, C) stream-major. y None -> projection only (x_new is x).
    coef_params = (alpha, beta, norm_eps) of the next sub-layer -> also returns (coef, H_post, H_res)
    computed in the same launch. Returns x_new, partials (H, ss, G), and the coef triple or None."""
    M, _, C = x.shape
    split, c_per = fm._split_for(M, C, x.device)
    dev = x.device
    H_part = torch.empty(split, M, 32, device=dev, dtype=torch.float32)
    ss_part = torch.empty(split, M, device=dev, dtype=torch.float32)
    G_part = torch.empty(split, M, 16, device=dev, dtype=torch.float32)
    has_combine = y is not None
    x_new = torch.empty_like(x) if has_combine else x
    fuse = coef_params is not None
    if fuse:
        alpha, beta, norm_eps = coef_params
        coef = torch.empty(M, 4, device=dev, dtype=torch.float32)
        hpost = torch.empty(M, 4, device=dev, dtype=torch.float32)
        hres = torch.empty(M, 4, 4, device=dev, dtype=torch.float32)
        cnt = _counter(triton.cdiv(M, 16), dev)
    else:
        alpha = beta = coef = hpost = hres = ss_part
        norm_eps = 0.0
        cnt = _counter(1, dev)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), split)
    d = ss_part
    _combine_project_sm_kernel[grid](
        y if has_combine else x, H_post if has_combine else d, x, H_res if has_combine else d, phi4, x_new,
        H_part, ss_part, G_part, cnt, alpha, beta, coef, hpost, hres,
        M, C, c_per, split, fm.MS_EPS, norm_eps, sinkhorn_eps,
        HAS_COMBINE=has_combine, FUSE_COEF=fuse, ITERS=iters, PRECISION="tf32")
    out = (coef, hpost, hres) if fuse else None
    return x_new, (H_part, ss_part, G_part), out


def coef(part, alpha, beta, C, norm_eps, sinkhorn_eps=0.0, iters=20, block_m=16):
    """Separate-kernel version of the FUSE_COEF tail: partials -> (coef, H_post, H_res)."""
    H_part, ss_part, G_part = part
    S, M, _ = H_part.shape
    dev = H_part.device
    c = torch.empty(M, 4, device=dev, dtype=torch.float32)
    hpost = torch.empty(M, 4, device=dev, dtype=torch.float32)
    hres = torch.empty(M, 4, 4, device=dev, dtype=torch.float32)
    _coef_kernel[(triton.cdiv(M, block_m),)](H_part, ss_part, G_part, alpha, beta, c, hpost, hres,
                                             M, C, S, fm.MS_EPS, norm_eps, sinkhorn_eps, ITERS=iters,
                                             BLOCK_M=block_m, num_warps=4)
    return c, hpost, hres


def fold_norm(w, norm_w):
    """W' = W diag(norm_w), rounded once to W's dtype (done once per weight, like phi4)."""
    return (w.float() * norm_w.float()[None, :]).to(w.dtype).contiguous()


def gemm4(x, w):
    """(M, 4, C) @ w^T -> (M, 4, N): the four streams as 4M rows of one cuBLAS GEMM."""
    M, _, C = x.shape
    return torch.mm(x.view(4 * M, C), w.t()).view(M, 4, -1)


def mix(Y, c, bias=None, swiglu=False, block_n=1024):
    """Y (M, 4, YN) from gemm4. Plain: out (M, YN) = sum_i c_i Y_i + bias.
    swiglu: Y = [up | gate] (YN = 2F), out (M, F) = (up + b_up) * silu(gate + b_gate), bias = [b_up | b_gate]."""
    M, _, YN = Y.shape
    nout = YN // 2 if swiglu else YN
    out = torch.empty(M, nout, device=Y.device, dtype=Y.dtype)
    grid = (M, triton.cdiv(nout, block_n))
    _mix_kernel[grid](Y, c, bias if bias is not None else c, out, M, nout, YN,
                      HAS_BIAS=bias is not None, SWIGLU=swiglu, BLOCK_N=block_n, num_warps=4)
    return out


def to_stream_major(x):
    """(M, 4C) TE layout (C, 4) per row -> (M, 4, C)."""
    M, K = x.shape
    return x.view(M, K // N, N).transpose(1, 2).contiguous()


def from_stream_major(x):
    M, _, C = x.shape
    return x.transpose(1, 2).reshape(M, N * C)
