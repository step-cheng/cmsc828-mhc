"""
mHC fused into the decoder layer's GEMMs (Triton), n = 4 streams, forward / inference only.

One mHC boundary between two sub-layers, e.g. attention -> MLP:

  TE        : [o_proj GEMM] -> combine -> projection -> scale -> sinkhorn -> aggregate -> RMSNorm -> [up GEMM]
  level 1   : [o_proj GEMM] -> K1 (combine + projection) -> K2 (sinkhorn + aggregate + norm) -> [up GEMM]
  level 2   : [o_proj GEMM + combine + projection]  -> K2 -> [up GEMM]                    (epilogue fusion)
  level 3   : [o_proj GEMM + combine + projection + Gram] -> coef -> [aggregate + norm + up GEMM]
                                                                          (epilogue + prologue fusion)

Level 3 needs the RMSNorm of h = sum_i pre_i x_i before any GEMM tile can use h, but a GEMM tile only
sees a few columns of the residual. The squared norm of h follows from the 4x4 Gram matrix of the
streams:  ||h||^2 = sum_ij pre_i pre_j G_ij,  G_ij = sum_c x_i[c] x_j[c].  The epilogue that writes
x_new adds up G's partial sums next to the projection's, so the small `coef` kernel in between only
reads ~50 floats per token (never the residual) and hands each GEMM 4 coefficients per token:
coef_i = pre_i / rms(h). The prologue then forms h = (sum_i coef_i x_i) * w_norm tile by tile.

Layout follows TE / fused_mhc.py: residual x is (M, C, 4) flattened to (M, 4C), streams last.
GEMMs compute out = A @ W^T (+ bias) with W in nn.Linear layout (N, K).
"""
import os

import torch
import triton
import triton.language as tl

import fused_mhc as fm
from fused_mhc import load_streams, sinkhorn, store_streams

N_STREAMS = 4
VEC = os.environ.get("MHC_VEC", "1") == "1"  # MHC_VEC=0: old stride-4 stream loads (for comparison)


# ----------------------------------------------------------------------------------------- configs
def _tuned_configs():
    shapes = [  # BM, BN, BK, warps, stages
        (16, 32, 128, 4, 4), (16, 64, 128, 4, 4), (16, 64, 256, 4, 3), (16, 128, 128, 4, 3),
        (32, 64, 128, 4, 4), (32, 128, 64, 4, 4),
        (64, 64, 64, 4, 4), (64, 128, 64, 4, 4), (128, 64, 64, 4, 4),
        (128, 128, 64, 8, 3), (128, 128, 32, 8, 4), (128, 256, 64, 8, 3),
    ]
    return [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
            for bm, bn, bk, w, s in shapes]


def _epilogue_configs():
    """Epilogue mode. BLOCK_N also sets how many partial sums there are (one per column tile); the
    wrapper allocates for the smallest BLOCK_N and reads back which one the autotuner picked."""
    return [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=4 if bm <= 32 else 8,
                          num_stages=s)
            for bm in (16, 32, 64, 128) for bn in (16, 32, 64, 128) for bk in (64, 128) for s in (3, 4)]


EPI_MIN_BN = 16


def _prune(configs, named_args, **kwargs):
    M = named_args["M"]
    cap = max(16, triton.next_power_of_2(M))
    kept = [c for c in configs if c.kwargs["BLOCK_M"] <= cap]
    return kept or configs[:1]



# ------------------------------------------------------------------------------------------ kernel
@triton.jit
def _mhc_gemm_kernel(
    a_ptr,  # (M, K) plain A                                  (unused if PROLOGUE)
    w_ptr,  # (N, K) weight, nn.Linear layout
    bias_ptr,  # (N,)                                         (unused if not HAS_BIAS)
    out_ptr,  # (M, N) output                                 (unused if EPILOGUE)
    xin_ptr,  # (M, 4K) residual read by the prologue          (PROLOGUE)
    coef_ptr,  # (M, 4) fp32: pre_i / rms(h)                    (PROLOGUE)
    nw_ptr,  # (K,) RMSNorm weight                              (PROLOGUE)
    xres_ptr,  # (M, 4N) residual combined in the epilogue      (EPILOGUE)
    hpost_ptr,  # (M, 4) fp32                                   (EPILOGUE)
    hres_ptr,  # (M, 16) fp32, H_res[i, j] at 4 i + j           (EPILOGUE)
    phi4_ptr,  # (4, N, 32) fp32 = fused_mhc.prep_phi(phi)      (EPILOGUE)
    xnew_ptr,  # (M, 4N) new residual                           (EPILOGUE)
    hpart_ptr,  # (S, M, 32) fp32 partial projection            (EPILOGUE)
    sspart_ptr,  # (S, M) fp32 partial sum of squares           (EPILOGUE)
    gpart_ptr,  # (S, M, 16) fp32 partial Gram matrix           (EPILOGUE)
    M,
    N,
    K,
    HAS_BIAS: tl.constexpr,
    PROLOGUE: tl.constexpr,
    EPILOGUE: tl.constexpr,
    VEC: tl.constexpr,  # contiguous stream loads (load_streams) instead of stride-4 loads
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr = 8,
    PRECISION: tl.constexpr = "tf32",  # epilogue projection: "tf32" or "bf16x2" (phi4_ptr = phi split)
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * num_n
    first_m = (pid // width) * GROUP_M
    gsize = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % width) % gsize
    pid_n = (pid % width) // gsize

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    rows = offs_m.to(tl.int64)
    cols = offs_n.to(tl.int64)

    if PROLOGUE:
        cp = coef_ptr + offs_m * 4
        c0 = tl.load(cp + 0, mask=mask_m, other=0.0)[:, None]
        c1 = tl.load(cp + 1, mask=mask_m, other=0.0)[:, None]
        c2 = tl.load(cp + 2, mask=mask_m, other=0.0)[:, None]
        c3 = tl.load(cp + 3, mask=mask_m, other=0.0)[:, None]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        mak = mask_m[:, None] & mask_k[None, :]
        if PROLOGUE:
            # h[m, k] = (sum_i coef_i x_i[m, k]) * w_norm[k], formed in registers, never stored
            if VEC:
                x0, x1, x2, x3 = load_streams(xin_ptr, rows[:, None] * (4 * K), k0, K, mask_m,
                                              BLOCK_M, BLOCK_K)
                a = c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3
            else:
                xp = xin_ptr + rows[:, None] * (4 * K) + 4 * offs_k[None, :]
                a = c0 * tl.load(xp + 0, mask=mak, other=0.0).to(tl.float32)
                a += c1 * tl.load(xp + 1, mask=mak, other=0.0).to(tl.float32)
                a += c2 * tl.load(xp + 2, mask=mak, other=0.0).to(tl.float32)
                a += c3 * tl.load(xp + 3, mask=mak, other=0.0).to(tl.float32)
            nw = tl.load(nw_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            a = (a * nw[None, :]).to(w_ptr.dtype.element_ty)
        else:
            a = tl.load(a_ptr + rows[:, None] * K + offs_k[None, :], mask=mak, other=0.0)
        wt = tl.load(w_ptr + cols[None, :] * K + offs_k[:, None],
                     mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc = tl.dot(a, wt, acc)

    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]

    mo = mask_m[:, None] & mask_n[None, :]
    if EPILOGUE:
        dt = xnew_ptr.dtype.element_ty
        y = acc.to(dt).to(tl.float32)  # the sub-layer output is bf16 in every other version too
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

        row4 = rows[:, None] * (4 * N)
        if VEC:
            x0, x1, x2, x3 = load_streams(xres_ptr, row4, pid_n * BLOCK_N, N, mask_m, BLOCK_M, BLOCK_N)
        else:
            xp = xres_ptr + row4 + 4 * offs_n[None, :]
            x0 = tl.load(xp + 0, mask=mo, other=0.0).to(tl.float32)
            x1 = tl.load(xp + 1, mask=mo, other=0.0).to(tl.float32)
            x2 = tl.load(xp + 2, mask=mo, other=0.0).to(tl.float32)
            x3 = tl.load(xp + 3, mask=mo, other=0.0).to(tl.float32)
        b0 = (y * hp0 + x0 * r00 + x1 * r10 + x2 * r20 + x3 * r30).to(dt)
        b1 = (y * hp1 + x0 * r01 + x1 * r11 + x2 * r21 + x3 * r31).to(dt)
        b2 = (y * hp2 + x0 * r02 + x1 * r12 + x2 * r22 + x3 * r32).to(dt)
        b3 = (y * hp3 + x0 * r03 + x1 * r13 + x2 * r23 + x3 * r33).to(dt)
        if VEC:
            store_streams(xnew_ptr, row4, pid_n * BLOCK_N, N, mask_m, b0, b1, b2, b3, BLOCK_M, BLOCK_N)
        else:
            op = xnew_ptr + row4 + 4 * offs_n[None, :]
            tl.store(op + 0, b0, mask=mo)
            tl.store(op + 1, b1, mask=mo)
            tl.store(op + 2, b2, mask=mo)
            tl.store(op + 3, b3, mask=mo)
        o0 = b0.to(tl.float32)  # the next projection sees the stored (rounded) residual, as in TE
        o1 = b1.to(tl.float32)
        o2 = b2.to(tl.float32)
        o3 = b3.to(tl.float32)

        # next sub-layer's projection H += x_new_j @ phi4[j, cols, :], one partial per N tile
        offs_p = tl.arange(0, 32)
        hacc = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        if PRECISION == "bf16x2" and VEC:
            # same as fused_mhc K1: x_new is exactly bf16, phi = hi + lo bf16 halves, one dot each over
            # the interleaved (BLOCK_M, 4 * BLOCK_N) tile
            xt = tl.reshape(tl.join(tl.join(b0, b2), tl.join(b1, b3)), (BLOCK_M, 4 * BLOCK_N))
            o4 = pid_n * BLOCK_N * 4 + tl.arange(0, 4 * BLOCK_N)
            pm4 = (o4 < 4 * N)[:, None]
            ph = phi4_ptr + o4[:, None] * 32 + offs_p[None, :]  # (2, 4N, 32): [hi, lo]
            hacc = tl.dot(xt, tl.load(ph, mask=pm4, other=0.0), hacc)
            hacc = tl.dot(xt, tl.load(ph + 4 * N * 32, mask=pm4, other=0.0), hacc)
        else:
            pp = phi4_ptr + cols[:, None] * 32 + offs_p[None, :]
            pm = mask_n[:, None]
            hacc = tl.dot(o0, tl.load(pp + 0 * N * 32, mask=pm, other=0.0), hacc, input_precision="tf32")
            hacc = tl.dot(o1, tl.load(pp + 1 * N * 32, mask=pm, other=0.0), hacc, input_precision="tf32")
            hacc = tl.dot(o2, tl.load(pp + 2 * N * 32, mask=pm, other=0.0), hacc, input_precision="tf32")
            hacc = tl.dot(o3, tl.load(pp + 3 * N * 32, mask=pm, other=0.0), hacc, input_precision="tf32")

        # Gram matrix of the 4 streams over this tile's channels (its trace is the sum of squares)
        g00 = tl.sum(o0 * o0, axis=1)
        g11 = tl.sum(o1 * o1, axis=1)
        g22 = tl.sum(o2 * o2, axis=1)
        g33 = tl.sum(o3 * o3, axis=1)
        g01 = tl.sum(o0 * o1, axis=1)
        g02 = tl.sum(o0 * o2, axis=1)
        g03 = tl.sum(o0 * o3, axis=1)
        g12 = tl.sum(o1 * o2, axis=1)
        g13 = tl.sum(o1 * o3, axis=1)
        g23 = tl.sum(o2 * o3, axis=1)

        base = pid_n.to(tl.int64) * M + rows
        tl.store(hpart_ptr + base[:, None] * 32 + offs_p[None, :], hacc, mask=mask_m[:, None])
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
    else:
        tl.store(out_ptr + rows[:, None] * N + cols[None, :], acc.to(out_ptr.dtype.element_ty), mask=mo)


_gemm_tuned = triton.autotune(configs=_tuned_configs(), key=["M", "N", "K", "PROLOGUE", "HAS_BIAS"],
                              prune_configs_by={"early_config_prune": _prune})(_mhc_gemm_kernel)
_gemm_epi = triton.autotune(configs=_epilogue_configs(), key=["M", "N", "K", "HAS_BIAS", "PRECISION"],
                            prune_configs_by={"early_config_prune": _prune})(_mhc_gemm_kernel)


@triton.jit
def _mhc_coef_kernel(
    hpart_ptr,  # (S, M, 32)
    sspart_ptr,  # (S, M)
    gpart_ptr,  # (S, M, 16)
    alpha_ptr,  # (3,)
    beta_ptr,  # (24,)
    coef_ptr,  # (M, 4) out: pre_i / rms(h)
    hpost_ptr,  # (M, 4) out
    hres_ptr,  # (M, 16) out
    M,
    C,
    S,
    ms_eps,
    norm_eps,
    ITERS: tl.constexpr,
):
    """Everything between two GEMMs that needs a whole row: reads only the partial sums."""
    row = tl.program_id(0).to(tl.int64)
    j4 = tl.arange(0, 4)
    j16 = tl.arange(0, 16)
    h_pre = tl.zeros((4,), dtype=tl.float32)
    h_post = tl.zeros((4,), dtype=tl.float32)
    h_res = tl.zeros((16,), dtype=tl.float32)
    g = tl.zeros((16,), dtype=tl.float32)
    ss = 0.0
    for s in range(S):
        b = s * M + row
        h_pre += tl.load(hpart_ptr + b * 32 + j4)
        h_post += tl.load(hpart_ptr + b * 32 + 4 + j4)
        h_res += tl.load(hpart_ptr + b * 32 + 8 + j16)
        g += tl.load(gpart_ptr + b * 16 + j16)
        ss += tl.load(sspart_ptr + b)

    # identical to K2 (fused_mhc._mix_aggregate_norm_kernel)
    inv_rms = 1.0 / tl.sqrt(ss / (4 * C) + ms_eps)
    a0 = tl.load(alpha_ptr)
    a1 = tl.load(alpha_ptr + 1)
    a2 = tl.load(alpha_ptr + 2)
    pre = tl.sigmoid(tl.fma(h_pre * a0, inv_rms, tl.load(beta_ptr + j4)))
    post = 2 * tl.sigmoid(tl.fma(h_post * a1, inv_rms, tl.load(beta_ptr + 4 + j4)))
    res = tl.reshape(tl.fma(h_res * a2, inv_rms, tl.load(beta_ptr + 8 + j16)), (4, 4))
    P = sinkhorn(res, 0.0, ITERS)
    tl.store(hres_ptr + row * 16 + j16, tl.reshape(P, (16,)))
    tl.store(hpost_ptr + row * 4 + j4, post)

    # RMSNorm of h = sum_i pre_i x_i without reading x: ||h||^2 = pre^T G pre
    G = tl.reshape(g, (4, 4))
    hh = tl.sum(tl.sum(pre[:, None] * G * pre[None, :], axis=1), axis=0)
    rstd = tl.rsqrt(hh / C + norm_eps)
    tl.store(coef_ptr + row * 4 + j4, pre * rstd)


# ----------------------------------------------------------------------------------------- wrappers
def _dummy(t):
    return t


def linear(a, w, bias=None):
    """Plain Triton GEMM, out = a @ w^T + bias. Same kernel as the fused ones with both fusions off,
    so (fused - plain) isolates the fusion and (plain - cuBLAS) isolates our GEMM's quality."""
    M, K = a.shape
    N = w.shape[0]
    out = torch.empty(M, N, device=a.device, dtype=a.dtype)
    grid = lambda m: (triton.cdiv(M, m["BLOCK_M"]) * triton.cdiv(N, m["BLOCK_N"]),)
    d = a
    _gemm_tuned[grid](a, w, bias if bias is not None else w, out, d, d, d, d, d, d, d, d, d, d, d,
                      M, N, K, HAS_BIAS=bias is not None, PROLOGUE=False, EPILOGUE=False, VEC=VEC)
    return out


def gemm_prologue(x, coef, norm_w, w, bias=None):
    """Level 3: out = RMSNorm(sum_i pre_i x_i) @ w^T + bias, with the aggregate and the norm done
    while loading A. x (M, 4K) residual, coef (M, 4) from mhc_coef, norm_w (K,)."""
    M, K4 = x.shape
    K = K4 // N_STREAMS
    N = w.shape[0]
    out = torch.empty(M, N, device=x.device, dtype=x.dtype)
    grid = lambda m: (triton.cdiv(M, m["BLOCK_M"]) * triton.cdiv(N, m["BLOCK_N"]),)
    d = x
    _gemm_tuned[grid](d, w, bias if bias is not None else w, out, x, coef, norm_w, d, d, d, d, d, d, d, d,
                      M, N, K, HAS_BIAS=bias is not None, PROLOGUE=True, EPILOGUE=False, VEC=VEC)
    return out


def gemm_combine_project(a, w, bias, H_post, x, H_res, phi4, precision=None):
    """Level 2 / 3: y = a @ w^T + bias is combined into the residual inside the GEMM epilogue:
    x_new = y * H_post + x @ H_res, and the next sub-layer's projection (x_new @ phi^T), sum of
    squares and stream Gram matrix are accumulated there too. y is never written.
    Returns x_new (M, 4N) and partials (H_part (S, M, 32), ss_part (S, M), G_part (S, M, 16)),
    S = number of column tiles of the chosen config."""
    M, K = a.shape
    N = w.shape[0]
    S_max = triton.cdiv(N, EPI_MIN_BN)
    x_new = torch.empty_like(x)
    H_part = torch.empty(S_max, M, 32, device=a.device, dtype=torch.float32)
    ss_part = torch.empty(S_max, M, device=a.device, dtype=torch.float32)
    G_part = torch.empty(S_max, M, 16, device=a.device, dtype=torch.float32)
    precision = precision or fm.K1_PRECISION
    if precision == "bf16x2" and not VEC:
        precision = "tf32"
    phi_arg = fm.phi_bf16x2(phi4, x.dtype) if precision == "bf16x2" else phi4
    grid = lambda m: (triton.cdiv(M, m["BLOCK_M"]) * triton.cdiv(N, m["BLOCK_N"]),)
    _gemm_epi[grid](a, w, bias if bias is not None else w, a, a, a, a, x, H_post, H_res, phi_arg, x_new,
                    H_part, ss_part, G_part, M, N, K, HAS_BIAS=bias is not None, PROLOGUE=False,
                    EPILOGUE=True, VEC=VEC, PRECISION=precision)
    S = triton.cdiv(N, _gemm_epi.best_config.kwargs["BLOCK_N"])  # tiles actually written
    return x_new, (H_part[:S], ss_part[:S], G_part[:S])


def mhc_coef(part, alpha, beta, C, norm_eps, iters=20):
    """Level 3 middle kernel: partials -> coef (M, 4) = pre / rms(h), H_post (M, 4), H_res (M, 4, 4)."""
    H_part, ss_part, G_part = part
    S, M, _ = H_part.shape
    dev = H_part.device
    coef = torch.empty(M, 4, device=dev, dtype=torch.float32)
    H_post = torch.empty(M, 4, device=dev, dtype=torch.float32)
    H_res = torch.empty(M, 4, 4, device=dev, dtype=torch.float32)
    _mhc_coef_kernel[(M,)](H_part, ss_part, G_part, alpha, beta, coef, H_post, H_res, M, C, S,
                           fm.MS_EPS, norm_eps, ITERS=iters, num_warps=1)
    return coef, H_post, H_res


def exact_partials(x, phi):
    """Setup helper (torch, fp32): the partials a previous layer's epilogue would have produced for x."""
    M, K = x.shape
    C = K // N_STREAMS
    xf = x.float()
    H = torch.zeros(1, M, 32, device=x.device)
    H[0, :, :phi.shape[0]] = xf @ phi.float().T
    xs = xf.view(M, C, N_STREAMS)
    G = torch.einsum("mci,mcj->mij", xs, xs).reshape(1, M, 16).contiguous()
    ss = xf.square().sum(-1).view(1, M).contiguous()
    return H, ss, G


# ------------------------------------------------------------------- split-K GEMM, reduced in K1
# Decode GEMMs (few rows) are bound by reading the weight; cuBLAS splits K over more programs to read
# it with enough of the GPU, and then runs a separate splitKreduce kernel (H100, C=1024 down_proj:
# 2.0 us + launch). Here the GEMM stops at the fp32 partial sums and fused_mhc K1, which reads the
# GEMM's output anyway, adds them up (+ bias) while loading it: one kernel fewer per boundary.
def _splitk_configs():
    return [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=st)
            for bn in (32, 64, 128) for bk in (64, 128, 256) for w in (4, 8) for st in (3, 4)]


@triton.autotune(configs=_splitk_configs(), key=["M", "N", "K", "SPLIT", "BLOCK_M"])
@triton.jit
def _splitk_kernel(a_ptr, w_ptr, part_ptr, M, N, K, K_PER, SPLIT,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = (offs_m < M)[:, None]
    mn = (offs_n < N)[:, None]
    k0 = pid_s * K_PER
    k_end = tl.minimum(k0 + K_PER, K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(k0, k_end, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mk = (offs_k < k_end)[None, :]
        a = tl.load(a_ptr + offs_m.to(tl.int64)[:, None] * K + offs_k[None, :], mask=mm & mk, other=0.0)
        w = tl.load(w_ptr + offs_n.to(tl.int64)[:, None] * K + offs_k[None, :], mask=mn & mk, other=0.0)
        acc = tl.dot(a, tl.trans(w), acc)
    rows = (pid_s * M + offs_m).to(tl.int64)
    tl.store(part_ptr + rows[:, None] * N + offs_n[None, :], acc, mask=mm & (offs_n < N)[None, :])


SPLITK_MAX_M = 64  # decode only: with more rows the GEMM is not weight-bound and cuBLAS needs no split


def splitk_partials(a, w):
    """(S, M, N) fp32 partial sums of a @ w^T over S slices of K (no bias, no reduction): feed them to
    fused_mhc.combine_project(y=partials, y_bias=bias). Splits K so that ~2 programs per SM read W."""
    M, K = a.shape
    N = w.shape[0]
    block_m = 16 if M <= 16 else (32 if M <= 32 else 64)
    sm = fm._sm_count(a.device)
    tiles = triton.cdiv(N, 64) * triton.cdiv(M, block_m)
    split = max(1, min(triton.cdiv(2 * sm, tiles), K // 256))
    k_per = triton.cdiv(triton.cdiv(K, split), 256) * 256
    split = triton.cdiv(K, k_per)
    part = torch.empty(split, M, N, device=a.device, dtype=torch.float32)
    grid = lambda m: (triton.cdiv(N, m["BLOCK_N"]), split, triton.cdiv(M, block_m))
    _splitk_kernel[grid](a, w, part, M, N, K, k_per, split, BLOCK_M=block_m)
    return part


# ------------------------------------------------- K2 fused into the next GEMM's prologue (level 5)
# Decode only. Level 1 runs, at every sub-layer boundary,  K1 -> K2 -> [qkv | up, gate GEMM].  K2 is
# latency bound (one small program per row, ~5 us at M=1) and does two separate jobs:
#   (a) H_pre and the RMSNorm of h = sum_i pre_i x_i  -> needed by the GEMM right away
#   (b) Sinkhorn -> H_res, and H_post                 -> needed only by the next K1, a whole
#                                                        attention / MLP later
# Here the GEMM does both and K2 is gone:
#   (a) every GEMM program reduces K1's partials for its rows (a few hundred floats), computes pre,
#       then sweeps its rows of the residual once for ||h||^2 (h rounded to bf16 first, as K2 does),
#       and forms its A tiles as  bf16(bf16(sum_i pre_i x_i) * rstd * w_norm)  while loading them:
#       K2's formula element by element;
#   (b) M extra programs (one per row) run K2's Sinkhorn and write H_post / H_res; they run next to
#       the GEMM programs instead of before them.
# The level 3 attempt kept a separate coef kernel (no launch saved) and used a GEMM slower than
# cuBLAS at decode; this one saves the launch and is built like _splitk_kernel's weight-streaming
# loop (step 0 gate, gate_gemm.py: on par with cuBLAS at C = 1024 and 4096, behind at 2048).
PROLOGUE_MAX_M = 32  # rows; above it each program's row sweep stops being cheap


def _prologue_configs():
    return [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=st)
            for bn in (16, 32, 64, 128) for bk in (64, 128) for w in (4, 8) for st in (2, 3, 4)]


@triton.autotune(configs=_prologue_configs(), key=["M", "N", "K", "SPLIT", "BLOCK_M", "HAS_BIAS", "COEFS"])
@triton.jit
def _mhc_prologue_gemm_kernel(
    x_ptr,  # (M, 4K) residual, (K, 4) per row
    hpart_ptr,  # (SPLIT, M, 32) K1 partial projection
    sspart_ptr,  # (SPLIT, M) K1 partial sum of squares
    alpha_ptr,  # (3,)
    beta_ptr,  # (24,)
    nw_ptr,  # (K,) RMSNorm weight
    w_ptr,  # (N, K)
    b_ptr,  # (N,)               (HAS_BIAS)
    out_ptr,  # (M, N)
    hpost_ptr,  # (M, 4) out       (COEFS)
    hres_ptr,  # (M, 16) out      (COEFS)
    M, N, K, SPLIT,
    ms_eps, norm_eps, sk_eps,
    ITERS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_S: tl.constexpr,
    PRE_C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    COEFS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n_tiles = tl.cdiv(N, BLOCK_N)
    j4 = tl.arange(0, 4)
    offs_s = tl.arange(0, BLOCK_S)
    a0 = tl.load(alpha_ptr)

    if pid_n >= n_tiles:
        # (b) one row's H_post and H_res: K2's code (fused_mhc._mix_aggregate_norm_kernel)
        row = (pid_n - n_tiles).to(tl.int64)
        if (pid_m == 0) & (row < M):
            j16 = tl.arange(0, 16)
            ms = (offs_s < SPLIT)[:, None]
            hrow = hpart_ptr + (offs_s.to(tl.int64)[:, None] * M + row) * 32
            h_post = tl.sum(tl.load(hrow + 4 + j4[None, :], mask=ms, other=0.0), axis=0)
            h_res = tl.sum(tl.load(hrow + 8 + j16[None, :], mask=ms, other=0.0), axis=0)
            ss = tl.sum(tl.load(sspart_ptr + offs_s.to(tl.int64) * M + row, mask=offs_s < SPLIT,
                                other=0.0), axis=0)
            inv_rms = 1.0 / tl.sqrt(ss / (4 * K) + ms_eps)
            a1 = tl.load(alpha_ptr + 1)
            a2 = tl.load(alpha_ptr + 2)
            post = 2 * tl.sigmoid(tl.fma(h_post * a1, inv_rms, tl.load(beta_ptr + 4 + j4)))
            res = tl.reshape(tl.fma(h_res * a2, inv_rms, tl.load(beta_ptr + 8 + j16)), (4, 4))
            P = sinkhorn(res, sk_eps, ITERS)
            tl.store(hres_ptr + row * 16 + j16, tl.reshape(P, (16,)))
            tl.store(hpost_ptr + row * 4 + j4, post)
    else:
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        rows = offs_m.to(tl.int64)
        row4 = rows[:, None] * (4 * K)

        # (a) H_pre of this program's rows from K1's partials (same op order as K2)
        ms3 = (offs_s < SPLIT)[:, None, None] & mask_m[None, :, None]
        hp = tl.load(hpart_ptr + (offs_s.to(tl.int64)[:, None, None] * M + rows[None, :, None]) * 32
                     + j4[None, None, :], mask=ms3, other=0.0)
        h_pre = tl.sum(hp, axis=0)  # (BLOCK_M, 4)
        ss = tl.sum(tl.load(sspart_ptr + offs_s.to(tl.int64)[:, None] * M + rows[None, :],
                            mask=(offs_s < SPLIT)[:, None] & mask_m[None, :], other=0.0), axis=0)
        inv_rms = 1.0 / tl.sqrt(ss / (4 * K) + ms_eps)
        pre = tl.sigmoid(tl.fma(h_pre * a0, inv_rms[:, None], tl.load(beta_ptr + j4)[None, :]))
        p0 = tl.sum(tl.where(j4[None, :] == 0, pre, 0.0), axis=1)[:, None]
        p1 = tl.sum(tl.where(j4[None, :] == 1, pre, 0.0), axis=1)[:, None]
        p2 = tl.sum(tl.where(j4[None, :] == 2, pre, 0.0), axis=1)[:, None]
        p3 = tl.sum(tl.where(j4[None, :] == 3, pre, 0.0), axis=1)[:, None]

        # ||h||^2 of the bf16-rounded aggregate, over the whole row (K2's RMSNorm)
        bt = out_ptr.dtype.element_ty
        ssh = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for c0 in range(0, K, PRE_C):
            x0, x1, x2, x3 = load_streams(x_ptr, row4, c0, K, mask_m, BLOCK_M, PRE_C)
            hb = ((x0 * p0 + x1 * p1) + (x2 * p2 + x3 * p3)).to(bt).to(tl.float32)
            ssh += tl.sum(hb * hb, axis=1)
        rstd = tl.rsqrt(ssh / K + norm_eps)[:, None]

        # the GEMM, with A = RMSNorm(h) formed tile by tile
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = (offs_n < N)[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            mk = offs_k < K
            x0, x1, x2, x3 = load_streams(x_ptr, row4, k, K, mask_m, BLOCK_M, BLOCK_K)
            hb = ((x0 * p0 + x1 * p1) + (x2 * p2 + x3 * p3)).to(bt).to(tl.float32)
            nw = tl.load(nw_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)[None, :]
            a = (hb * rstd * nw).to(bt)
            w = tl.load(w_ptr + offs_n.to(tl.int64)[:, None] * K + offs_k[None, :], mask=mn & mk[None, :],
                        other=0.0)
            acc = tl.dot(a, tl.trans(w), acc)
        if HAS_BIAS:
            acc += tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)[None, :]
        tl.store(out_ptr + rows[:, None] * N + offs_n[None, :], acc.to(bt),
                 mask=mask_m[:, None] & (offs_n < N)[None, :])


def prologue_linear(x, part, alpha, beta, norm_w, norm_eps, w, bias=None, coefs=True, iters=20,
                    sinkhorn_eps=0.0):
    """Level 5: F.linear(K2's h, w, bias) without K2. x (M, 4K) residual, part = K1's (H_part, ss_part)
    for x, norm_w (K,). With coefs, also returns K2's (H_post (M, 4), H_res (M, 4, 4)); a second GEMM
    reading the same h (MLP gate) passes coefs=False. Decode only: M <= PROLOGUE_MAX_M."""
    H_part, ss_part = part[0], part[1]
    M, K4 = x.shape
    K = K4 // N_STREAMS
    N = w.shape[0]
    assert M <= PROLOGUE_MAX_M, M
    block_m = 16 if M <= 16 else 32
    out = torch.empty(M, N, device=x.device, dtype=x.dtype)
    H_post = torch.empty(M, 4, device=x.device, dtype=torch.float32) if coefs else out
    H_res = torch.empty(M, 4, 4, device=x.device, dtype=torch.float32) if coefs else out
    split = H_part.shape[0]
    extra = M if coefs else 0
    grid = lambda m: (triton.cdiv(N, m["BLOCK_N"]) + extra, triton.cdiv(M, block_m))
    _mhc_prologue_gemm_kernel[grid](
        x, H_part, ss_part, alpha, beta, norm_w, w, bias if bias is not None else w, out, H_post, H_res,
        M, N, K, split, fm.MS_EPS, norm_eps, sinkhorn_eps,
        ITERS=iters, BLOCK_M=block_m, BLOCK_S=max(2, triton.next_power_of_2(split)),
        PRE_C=min(2048 // block_m, triton.next_power_of_2(K)), HAS_BIAS=bias is not None, COEFS=coefs)
    return (out, (H_post, H_res)) if coefs else out
