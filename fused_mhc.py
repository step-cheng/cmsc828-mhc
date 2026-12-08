"""
Fused mHC kernels (Triton) that cross the sub-layer boundary of a decoder layer, n = 4 streams.

TransformerEngine runs, around every attention / MLP sub-layer:
    expand_combine -> [next sub-layer] projection -> scale -> sinkhorn -> aggregate -> RMSNorm
as 5-6 kernels, and the residual x (M, C, 4) is written once and read twice in between.

Here the same math is done in two kernels:
  K1 combine_project : x_new = y * H_post + x @ H_res  (stored, bf16)
                       H = x_new @ phi^T, ms = mean(x_new^2)   <- the next projection, while x_new
                                                                  is still in registers
  K2 mix_aggregate_norm : scale + sigmoid, sinkhorn (20 iters), h = x_new @ H_pre, RMSNorm(h) * w

K1 with y=None is a plain projection (used for the first sub-layer of the model).
K1 splits the channel dimension over several programs when there are few tokens, and writes
partial sums; K2 adds them up (the same split as DeepSeek's prenorm GEMM + pre_big_fuse).
Layout follows TE: x is (M, C, n) flattened to (M, 4C), streams last; phi is (24, 4C), passed to
K1 as prep_phi(phi) (4, C, 32) so every stream's slice of phi is a contiguous tile.
"""
import os
import weakref

import torch
import triton
import triton.language as tl

N = 4
MS_EPS = torch.finfo(torch.float32).eps  # same eps TE uses for sqrt(ms + eps)
SPLIT_ROWS = int(os.environ.get("MHC_SPLIT_ROWS", "32"))
VEC = os.environ.get("MHC_VEC", "1") == "1"  # MHC_VEC=0: old stride-4 stream loads (for comparison)
# diagnostic only: MHC_K1_NOPROJ=1 skips K1's projection dots (wrong H!) to measure what they cost
K1_PROJ = os.environ.get("MHC_K1_NOPROJ", "0") != "1"
# K1 projection precision: "bf16x2" (default: one bf16 dot over the interleaved tile against phi split
# into bf16 hi + lo, ~16 mantissa bits; H100: K1 at ~78% of copy bandwidth, H ~100x more accurate than
# tf32) or "tf32" (4 per-stream fp32 -> tf32 dots, the earlier path). Override with MHC_PROJ=tf32.
K1_PRECISION = os.environ.get("MHC_PROJ", "bf16x2")
# K2's Sinkhorn on 16 per-thread scalars (1) or on a (4, 4) tile with tl.sum reductions (0, default).
# Measured slower on H100 (M=1: 19 extra iterations cost 4.3 us scalar vs 2.2 us tile; at large M every
# thread repeats the 640 IEEE divisions and K2 drops from ~2300 to ~600 GB/s), so it is off; kept for
# the ablation.
SCALAR_SINKHORN = os.environ.get("MHC_SCALAR_SK", "0") == "1"

# --------------------------------------------------------------------------- stream (de)interleave
# The residual row is (C, 4): stream i of channel c sits at 4c + i. Loading one stream with a stride
# of 4 elements issues 2-byte loads and leaves most of the bandwidth unused (K1 reached ~1/3 of H100
# HBM bandwidth that way). Instead load the contiguous (BM, 4*BC) tile and split it in registers.
@triton.jit
def load_streams(ptr, row_off, c_start, c_lim, mask_m, BM: tl.constexpr, BC: tl.constexpr):
    o4 = c_start * 4 + tl.arange(0, 4 * BC)
    m = mask_m[:, None] & (o4 < 4 * c_lim)[None, :]
    v = tl.load(ptr + row_off + o4[None, :], mask=m, other=0.0).to(tl.float32)
    v = tl.reshape(v, (BM, BC, 2, 2))  # [m, c, a, b] = stream 2a + b
    even, odd = tl.split(v)  # b = 0: streams 0, 2 ; b = 1: streams 1, 3
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    return x0, x1, x2, x3


@triton.jit
def store_streams(ptr, row_off, c_start, c_lim, mask_m, b0, b1, b2, b3, BM: tl.constexpr, BC: tl.constexpr):
    v = tl.join(tl.join(b0, b2), tl.join(b1, b3))  # [m, c, a, b] = stream 2a + b
    v = tl.reshape(v, (BM, 4 * BC))
    o4 = c_start * 4 + tl.arange(0, 4 * BC)
    m = mask_m[:, None] & (o4 < 4 * c_lim)[None, :]
    tl.store(ptr + row_off + o4[None, :], v, mask=m)




@triton.jit
def sinkhorn(res, eps, ITERS: tl.constexpr):
    """(4, 4) logits -> ITERS row / column normalisations of exp(res), first row then column.
    eps = 0 is TE's definition; DeepSeek's TileKernels add eps (1e-6) after the first row
    normalisation and to every denominator. The two differ only where 20 iterations have not
    converged (sharp logits)."""
    P = tl.exp(res - tl.max(res, axis=1)[:, None])
    P = P / tl.sum(P, axis=1)[:, None] + eps
    P = P / (tl.sum(P, axis=0)[None, :] + eps)
    for _ in range(ITERS - 1):
        P = P / (tl.sum(P, axis=1)[:, None] + eps)
        P = P / (tl.sum(P, axis=0)[None, :] + eps)
    return P


@triton.jit
def _unpack4(v):
    """(4,) -> its 4 elements as scalars (register moves, no cross-thread reduction)."""
    e, o = tl.split(tl.reshape(v, (2, 2)))  # e = (v0, v2), o = (v1, v3)
    v0, v2 = tl.split(e)
    v1, v3 = tl.split(o)
    return v0, v1, v2, v3


@triton.jit
def _norm4(a, b, c, d, eps):
    """a..d / (a + b + c + d + eps), summed in the order tl.sum uses for 4 elements: (a + b) + (c + d)."""
    t = (a + b) + (c + d) + eps
    return a / t, b / t, c / t, d / t


@triton.jit
def sinkhorn16_store(res, eps, out_ptr, ITERS: tl.constexpr):
    """sinkhorn() on one (16,) row-major 4x4 logit vector, done on 16 scalars per thread, stored at
    out_ptr[0..15]. The tensor version's row / column sums of a (4, 4) tile are cross-thread reductions
    (shuffles, shared memory and barriers when the tile spans warps), 40 of them for 20 iterations; with
    scalars every thread does the whole 4x4 in registers. Same operations: exp(x - row max), then
    alternating row / column normalisation."""
    r = tl.reshape(res, (4, 2, 2))  # [i, a, b] = 4i + 2a + b
    ev, od = tl.split(r)  # b = 0 / 1: (4, 2)
    c0, c2 = tl.split(ev)  # columns 0, 2 as (4,) over rows
    c1, c3 = tl.split(od)
    p00, p10, p20, p30 = _unpack4(c0)
    p01, p11, p21, p31 = _unpack4(c1)
    p02, p12, p22, p32 = _unpack4(c2)
    p03, p13, p23, p33 = _unpack4(c3)
    m0 = tl.maximum(tl.maximum(p00, p01), tl.maximum(p02, p03))
    m1 = tl.maximum(tl.maximum(p10, p11), tl.maximum(p12, p13))
    m2 = tl.maximum(tl.maximum(p20, p21), tl.maximum(p22, p23))
    m3 = tl.maximum(tl.maximum(p30, p31), tl.maximum(p32, p33))
    p00, p01, p02, p03 = tl.exp(p00 - m0), tl.exp(p01 - m0), tl.exp(p02 - m0), tl.exp(p03 - m0)
    p10, p11, p12, p13 = tl.exp(p10 - m1), tl.exp(p11 - m1), tl.exp(p12 - m1), tl.exp(p13 - m1)
    p20, p21, p22, p23 = tl.exp(p20 - m2), tl.exp(p21 - m2), tl.exp(p22 - m2), tl.exp(p23 - m2)
    p30, p31, p32, p33 = tl.exp(p30 - m3), tl.exp(p31 - m3), tl.exp(p32 - m3), tl.exp(p33 - m3)
    # first row normalisation: P / rowsum + eps (eps added after, as in sinkhorn())
    p00, p01, p02, p03 = _norm4(p00, p01, p02, p03, 0.0)
    p10, p11, p12, p13 = _norm4(p10, p11, p12, p13, 0.0)
    p20, p21, p22, p23 = _norm4(p20, p21, p22, p23, 0.0)
    p30, p31, p32, p33 = _norm4(p30, p31, p32, p33, 0.0)
    p00, p01, p02, p03 = p00 + eps, p01 + eps, p02 + eps, p03 + eps
    p10, p11, p12, p13 = p10 + eps, p11 + eps, p12 + eps, p13 + eps
    p20, p21, p22, p23 = p20 + eps, p21 + eps, p22 + eps, p23 + eps
    p30, p31, p32, p33 = p30 + eps, p31 + eps, p32 + eps, p33 + eps
    p00, p10, p20, p30 = _norm4(p00, p10, p20, p30, eps)
    p01, p11, p21, p31 = _norm4(p01, p11, p21, p31, eps)
    p02, p12, p22, p32 = _norm4(p02, p12, p22, p32, eps)
    p03, p13, p23, p33 = _norm4(p03, p13, p23, p33, eps)
    for _ in tl.static_range(ITERS - 1):
        p00, p01, p02, p03 = _norm4(p00, p01, p02, p03, eps)
        p10, p11, p12, p13 = _norm4(p10, p11, p12, p13, eps)
        p20, p21, p22, p23 = _norm4(p20, p21, p22, p23, eps)
        p30, p31, p32, p33 = _norm4(p30, p31, p32, p33, eps)
        p00, p10, p20, p30 = _norm4(p00, p10, p20, p30, eps)
        p01, p11, p21, p31 = _norm4(p01, p11, p21, p31, eps)
        p02, p12, p22, p32 = _norm4(p02, p12, p22, p32, eps)
        p03, p13, p23, p33 = _norm4(p03, p13, p23, p33, eps)
    tl.store(out_ptr + 0, p00)
    tl.store(out_ptr + 1, p01)
    tl.store(out_ptr + 2, p02)
    tl.store(out_ptr + 3, p03)
    tl.store(out_ptr + 4, p10)
    tl.store(out_ptr + 5, p11)
    tl.store(out_ptr + 6, p12)
    tl.store(out_ptr + 7, p13)
    tl.store(out_ptr + 8, p20)
    tl.store(out_ptr + 9, p21)
    tl.store(out_ptr + 10, p22)
    tl.store(out_ptr + 11, p23)
    tl.store(out_ptr + 12, p30)
    tl.store(out_ptr + 13, p31)
    tl.store(out_ptr + 14, p32)
    tl.store(out_ptr + 15, p33)


def _k1_configs():
    if os.environ.get("FUSED_MHC_FAST_TUNE") == "1":  # few configs, for short GPU sessions (demo)
        return [triton.Config({"BLOCK_M": 32, "STEP_C": 64}, num_warps=4, num_stages=2),
                triton.Config({"BLOCK_M": 64, "STEP_C": 32}, num_warps=8, num_stages=2)]
    small = [
        triton.Config({"BLOCK_M": bm, "STEP_C": sc}, num_warps=w, num_stages=st)
        for bm in (16, 32, 64)
        for sc in (32, 64)
        for w in (4, 8)
        for st in (2, 3)
    ]
    # Bigger row blocks: every program reads its split's slice of phi4 (fp32, 4 * C * 32) from L2,
    # so with many tokens phi traffic rivals the residual's; more rows per program amortise it.
    # Narrower STEP_C keeps the 4 + 4 stream tiles in registers.
    big = [
        triton.Config({"BLOCK_M": bm, "STEP_C": sc}, num_warps=w, num_stages=st)
        for bm, sc in ((128, 16), (128, 32), (128, 64), (256, 16), (256, 32))
        for w in (8, 16)
        for st in (2, 3)
    ]
    return small + big


def _k1_prune(configs, named_args, **kwargs):
    """Drop row blocks much taller than the token count (they only waste autotuning time)."""
    cap = max(16, triton.next_power_of_2(named_args["M"]))
    return [c for c in configs if c.kwargs["BLOCK_M"] <= cap] or configs[:1]


@triton.autotune(configs=_k1_configs(), key=["M", "C", "SPLIT", "HAS_COMBINE", "PRECISION", "F_SPLITS"],
                 prune_configs_by={"early_config_prune": _k1_prune})
@triton.jit
def _combine_project_kernel(
    f_ptr,  # (M, C)        sub-layer output y          (unused if not HAS_COMBINE)
    hpost_ptr,  # (M, 4)    fp32                        (unused if not HAS_COMBINE)
    x_ptr,  # (M, 4C)       residual streams, (C, 4) per row
    hres_ptr,  # (M, 4, 4)  fp32                        (unused if not HAS_COMBINE)
    phi4_ptr,  # (4, C, 32) fp32, phi4[j, c, n] = phi[n, 4c + j], n >= 24 zero
    xout_ptr,  # (M, 4C)    new residual                (unused if not HAS_COMBINE)
    hpart_ptr,  # (SPLIT, M, 32) fp32 partial H
    sspart_ptr,  # (SPLIT, M)    fp32 partial sum of squares
    fbias_ptr,  # (C,) bias of the GEMM that produced y      (F_SPLITS > 0 and HAS_FBIAS)
    M,
    C,
    C_PER_SPLIT,
    SPLIT,
    HAS_COMBINE: tl.constexpr,
    F_SPLITS: tl.constexpr,  # 0: y is the (M, C) bf16 sub-layer output; > 0: y is (F_SPLITS, M, C) fp32
    #                          split-K partial sums of that GEMM, added up here (+ bias, rounded to bf16)
    HAS_FBIAS: tl.constexpr,
    PRECISION: tl.constexpr,
    VEC: tl.constexpr,
    PROJ: tl.constexpr,
    BLOCK_M: tl.constexpr,
    STEP_C: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    row4 = offs_m.to(tl.int64)[:, None] * (4 * C)
    rowc = offs_m.to(tl.int64)[:, None] * C
    offs_n = tl.arange(0, 32)

    if HAS_COMBINE:
        hp = hpost_ptr + offs_m * 4
        hp0 = tl.load(hp + 0, mask=mask_m, other=0.0)[:, None]
        hp1 = tl.load(hp + 1, mask=mask_m, other=0.0)[:, None]
        hp2 = tl.load(hp + 2, mask=mask_m, other=0.0)[:, None]
        hp3 = tl.load(hp + 3, mask=mask_m, other=0.0)[:, None]
        hr = hres_ptr + offs_m * 16  # H_res[i, j] at hr + 4 i + j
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
    ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
    c_begin = pid_s * C_PER_SPLIT
    c_end = tl.minimum(c_begin + C_PER_SPLIT, C)
    for c0 in range(c_begin, c_end, STEP_C):
        offs_c = c0 + tl.arange(0, STEP_C)
        mask_c = offs_c < c_end
        mk = mask_m[:, None] & mask_c[None, :]
        # the 4 streams of channels offs_c, each (BLOCK_M, STEP_C): no reshape / split needed
        if VEC:
            x0, x1, x2, x3 = load_streams(x_ptr, row4, c0, c_end, mask_m, BLOCK_M, STEP_C)
        else:
            xp = x_ptr + row4 + 4 * offs_c[None, :]
            x0 = tl.load(xp + 0, mask=mk, other=0.0).to(tl.float32)
            x1 = tl.load(xp + 1, mask=mk, other=0.0).to(tl.float32)
            x2 = tl.load(xp + 2, mask=mk, other=0.0).to(tl.float32)
            x3 = tl.load(xp + 3, mask=mk, other=0.0).to(tl.float32)

        if HAS_COMBINE:
            # x_new[:, c, j] = y * H_post[j] + sum_i x_i * H_res[i, j], rounded to bf16 like TE's output
            if F_SPLITS == 0:
                f = tl.load(f_ptr + rowc + offs_c[None, :], mask=mk, other=0.0).to(tl.float32)
            else:
                # the GEMM's split-K reduction (and bias), which cuBLAS runs as a separate kernel
                f = tl.zeros((BLOCK_M, STEP_C), dtype=tl.float32)
                for s in tl.static_range(F_SPLITS):
                    f += tl.load(f_ptr + s * M * C + rowc + offs_c[None, :], mask=mk, other=0.0)
                if HAS_FBIAS:
                    f += tl.load(fbias_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)[None, :]
                f = f.to(xout_ptr.dtype.element_ty).to(tl.float32)  # y is bf16 in every other path
            o0 = f * hp0 + x0 * r00 + x1 * r10 + x2 * r20 + x3 * r30
            o1 = f * hp1 + x0 * r01 + x1 * r11 + x2 * r21 + x3 * r31
            o2 = f * hp2 + x0 * r02 + x1 * r12 + x2 * r22 + x3 * r32
            o3 = f * hp3 + x0 * r03 + x1 * r13 + x2 * r23 + x3 * r33
            dt = xout_ptr.dtype.element_ty
            b0 = o0.to(dt)
            b1 = o1.to(dt)
            b2 = o2.to(dt)
            b3 = o3.to(dt)
            if VEC:
                store_streams(xout_ptr, row4, c0, c_end, mask_m, b0, b1, b2, b3, BLOCK_M, STEP_C)
            else:
                op = xout_ptr + row4 + 4 * offs_c[None, :]
                tl.store(op + 0, b0, mask=mk)
                tl.store(op + 1, b1, mask=mk)
                tl.store(op + 2, b2, mask=mk)
                tl.store(op + 3, b3, mask=mk)
            x0 = b0.to(tl.float32)
            x1 = b1.to(tl.float32)
            x2 = b2.to(tl.float32)
            x3 = b3.to(tl.float32)

        ss += tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=1)
        # H += x_j @ phi4[j, offs_c, :]  for each stream j
        if PROJ and PRECISION == "bf16x2":
            # x is exactly bf16 (the stored residual), so it feeds a bf16 MMA as is; phi = hi + lo
            # (two bf16 halves, ~16 mantissa bits, more than tf32's 10). One dot over the interleaved
            # (BLOCK_M, 4 * STEP_C) tile instead of four per-stream fp32 -> tf32 dots.
            bt = x_ptr.dtype.element_ty
            xt = tl.reshape(tl.join(tl.join(x0.to(bt), x2.to(bt)), tl.join(x1.to(bt), x3.to(bt))),
                            (BLOCK_M, 4 * STEP_C))
            o4 = c0 * 4 + tl.arange(0, 4 * STEP_C)
            pm4 = (o4 < 4 * c_end)[:, None]
            ph = phi4_ptr + o4[:, None] * 32 + offs_n[None, :]  # (2, 4C, 32): [hi, lo]
            acc = tl.dot(xt, tl.load(ph, mask=pm4, other=0.0), acc)
            acc = tl.dot(xt, tl.load(ph + 4 * C * 32, mask=pm4, other=0.0), acc)
        elif PROJ:
            pp = phi4_ptr + offs_c[:, None] * 32 + offs_n[None, :]
            pm = mask_c[:, None]
            acc = tl.dot(x0, tl.load(pp + 0 * C * 32, mask=pm, other=0.0), acc, input_precision=PRECISION)
            acc = tl.dot(x1, tl.load(pp + 1 * C * 32, mask=pm, other=0.0), acc, input_precision=PRECISION)
            acc = tl.dot(x2, tl.load(pp + 2 * C * 32, mask=pm, other=0.0), acc, input_precision=PRECISION)
            acc = tl.dot(x3, tl.load(pp + 3 * C * 32, mask=pm, other=0.0), acc, input_precision=PRECISION)

    base = pid_s.to(tl.int64) * M
    tl.store(hpart_ptr + (base + offs_m[:, None]) * 32 + offs_n[None, :], acc, mask=mask_m[:, None])
    tl.store(sspart_ptr + base + offs_m, ss, mask=mask_m)


@triton.jit
def _mix_aggregate_norm_kernel(
    hpart_ptr,  # (SPLIT, M, 32) fp32 partial H from K1
    sspart_ptr,  # (SPLIT, M) partial sum of squares
    alpha_ptr,  # (3,)
    beta_ptr,  # (24,)
    x_ptr,  # (M, 4C)
    w_ptr,  # (C,) RMSNorm weight              (unused if not FUSE_NORM)
    out_ptr,  # (M, C)  sub-layer input
    hpost_ptr,  # (M, 4) fp32
    hres_ptr,  # (M, 16) fp32
    M,
    C,
    SPLIT,
    ms_eps,
    norm_eps,
    sk_eps,
    ITERS: tl.constexpr,
    FUSE_NORM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
    SCALAR_SK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    j4 = tl.arange(0, 4)
    j16 = tl.arange(0, 16)

    # reduce K1's split partials: all splits in one (BLOCK_S, n) load each (a loop over splits would
    # wait for one load per split, and K1 uses up to C / 64 splits at decode)
    offs_s = tl.arange(0, BLOCK_S)
    ms = (offs_s < SPLIT)[:, None]
    hrow = hpart_ptr + (offs_s.to(tl.int64)[:, None] * M + row) * 32
    h_pre = tl.sum(tl.load(hrow + j4[None, :], mask=ms, other=0.0), axis=0)
    h_post = tl.sum(tl.load(hrow + 4 + j4[None, :], mask=ms, other=0.0), axis=0)
    h_res = tl.sum(tl.load(hrow + 8 + j16[None, :], mask=ms, other=0.0), axis=0)
    ss = tl.sum(tl.load(sspart_ptr + offs_s.to(tl.int64) * M + row, mask=offs_s < SPLIT, other=0.0), axis=0)

    # scale: H * alpha / rms + beta (same op order as TE's scale kernel)
    inv_rms = 1.0 / tl.sqrt(ss / (4 * C) + ms_eps)
    a0 = tl.load(alpha_ptr)
    a1 = tl.load(alpha_ptr + 1)
    a2 = tl.load(alpha_ptr + 2)
    pre = tl.sigmoid(tl.fma(h_pre * a0, inv_rms, tl.load(beta_ptr + j4)))
    post = 2 * tl.sigmoid(tl.fma(h_post * a1, inv_rms, tl.load(beta_ptr + 4 + j4)))
    res = tl.fma(h_res * a2, inv_rms, tl.load(beta_ptr + 8 + j16))

    # sinkhorn: exp, then alternate row / column normalisation. Same result as TE's log-space
    # version (f, g potentials starting at 0, row update first) without 2 exp + 1 log per entry per iter.
    if SCALAR_SK:
        sinkhorn16_store(res, sk_eps, hres_ptr + row * 16, ITERS)
    else:
        res = tl.reshape(res, (4, 4))
        P = sinkhorn(res, sk_eps, ITERS)
        tl.store(hres_ptr + row * 16 + j16, tl.reshape(P, (16,)))
    tl.store(hpost_ptr + row * 4 + j4, post)

    # aggregate: h[c] = sum_i x[c, i] * H_pre[i]
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    x = tl.load(
        x_ptr + row * C * 4 + offs_c[:, None] * 4 + j4[None, :], mask=mask_c[:, None], other=0.0
    ).to(tl.float32)
    h = tl.sum(x * pre[None, :], axis=1).to(out_ptr.dtype.element_ty)  # rounded like TE's output

    if FUSE_NORM:
        hf = h.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(hf * hf, axis=0) / C + norm_eps)
        w = tl.load(w_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        h = (hf * rstd * w).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * C + offs_c, h, mask=mask_c)


def prep_phi(phi):
    """(24, 4C) -> (4, C, 32): phi4[j, c, n] = phi[n, 4c + j], rows 24..31 zero. Done once per weight."""
    n_out, K = phi.shape
    C = K // N
    phi4 = torch.zeros(N, C, 32, device=phi.device, dtype=torch.float32)
    phi4[:, :, :n_out] = phi.float().view(n_out, C, N).permute(2, 1, 0)
    return phi4


_SM_COUNT = {}


# Smallest channel slice per K1 program. At decode (few tokens) K1 is latency bound, not bandwidth
# bound: with 256 channels per program each program runs 4-8 dependent loop steps, each waiting for
# its slice of phi from memory (H100, M=1: 7.7 us for ~20 KB, C=1024 and 4096 alike). 64 channels
# per program makes it 1-2 steps over more programs; K2 then adds up more partials (one vector load).
K1_MIN_C = int(os.environ.get("MHC_K1_MIN_C", "64"))


def _split_for(M, C, device, min_c=256):
    """Split C so that small token counts still fill the GPU (like DeepSeek's split-K prenorm GEMM).
    Each split gets at least min_c channels."""
    if device not in _SM_COUNT:
        _SM_COUNT[device] = torch.cuda.get_device_properties(device).multi_processor_count
    # aim for ~2 programs per SM assuming SPLIT_ROWS rows per program (bigger row blocks -> fewer
    # programs per split, so split C more)
    want = triton.cdiv(2 * _SM_COUNT[device], triton.cdiv(M, SPLIT_ROWS))
    split = max(1, min(want, C // min_c))
    c_per = triton.cdiv(triton.cdiv(C, split), 64) * 64
    return triton.cdiv(C, c_per), c_per


# keyed by id(phi4) and checked by identity through a weakref, not by address: a freed weight's
# address is reused by the next allocation, and an address-keyed cache then returns the old weight's
# split. (A WeakKeyDictionary does not work for tensors: its lookup compares keys with ==, which for
# tensors is elementwise and raises "Boolean value of Tensor ... is ambiguous" on the second lookup.)
_PHI_SPLIT = {}


def phi_bf16x2(phi4, dtype=torch.bfloat16):
    """phi4 (4, C, 32) fp32 -> (2, 4C, 32) [hi, lo] in dtype, row 4c + j = stream j of channel c
    (the residual's own interleaved order). Cached per weight tensor; recomputed if it is modified."""
    key = id(phi4)
    hit = _PHI_SPLIT.get(key)
    if hit is not None and hit[0]() is phi4 and hit[1] == (phi4._version, dtype):
        return hit[2]
    pi = phi4.permute(1, 0, 2).reshape(-1, 32)
    hi = pi.to(dtype)
    lo = (pi - hi.float()).to(dtype)
    out = torch.stack([hi, lo]).contiguous()
    _PHI_SPLIT[key] = (weakref.ref(phi4, lambda _, k=key: _PHI_SPLIT.pop(k, None)), (phi4._version, dtype), out)
    return out


def combine_project(y, H_post, x, H_res, phi4, precision=None, y_bias=None):
    """K1. x: (M, 4C) bf16, y: (M, C) or None, H_post (M, 4), H_res (M, 4, 4), phi4 = prep_phi(phi).
    y may also be (S, M, C) fp32 split-K partial sums of the GEMM that produces it
    (gemm_mhc.splitk_partials), with that GEMM's bias in y_bias: K1 then does the GEMM's reduction.
    Returns x_new (M, 4C) (x itself if y is None) and K1's partials (H_part, ss_part) for K2."""
    M, K = x.shape
    C = K // N
    split, c_per = _split_for(M, C, x.device, K1_MIN_C)
    H_part = torch.empty(split, M, 32, device=x.device, dtype=torch.float32)
    ss_part = torch.empty(split, M, device=x.device, dtype=torch.float32)
    has_combine = y is not None
    x_new = torch.empty_like(x) if has_combine else x
    precision = precision or K1_PRECISION
    if precision == "bf16x2" and not VEC:
        precision = "tf32"
    phi_arg = phi_bf16x2(phi4, x.dtype) if precision == "bf16x2" else phi4
    f_splits = y.shape[0] if has_combine and y.dim() == 3 else 0
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), split)
    _combine_project_kernel[grid](
        y if has_combine else x,
        H_post if has_combine else ss_part,
        x,
        H_res if has_combine else ss_part,
        phi_arg,
        x_new,
        H_part,
        ss_part,
        y_bias if y_bias is not None else ss_part,
        M,
        C,
        c_per,
        split,
        HAS_COMBINE=has_combine,
        F_SPLITS=f_splits,
        HAS_FBIAS=f_splits > 0 and y_bias is not None,
        PRECISION=precision,
        VEC=VEC,
        PROJ=K1_PROJ,
    )
    return x_new, (H_part, ss_part)


def reduce_partials(part, K):
    """For testing: K1 partials -> (H (M, 32), ms (M,)) as TE's projection returns them."""
    H_part, ss_part = part
    return H_part.sum(0), ss_part.sum(0) / K


def mix_aggregate_norm(part, x, alpha, beta, norm_weight=None, norm_eps=1e-7, iters=20, sinkhorn_eps=0.0):
    """K2. part = K1's partials. Returns h (M, C) (RMSNorm'ed if norm_weight is given),
    H_post (M, 4), H_res (M, 4, 4)."""
    H_part, ss_part = part
    M, K = x.shape
    C = K // N
    out = torch.empty(M, C, device=x.device, dtype=x.dtype)
    H_post = torch.empty(M, 4, device=x.device, dtype=torch.float32)
    H_res = torch.empty(M, 4, 4, device=x.device, dtype=torch.float32)
    BLOCK_C = triton.next_power_of_2(C)
    _mix_aggregate_norm_kernel[(M,)](
        H_part,
        ss_part,
        alpha,
        beta,
        x,
        norm_weight if norm_weight is not None else alpha,
        out,
        H_post,
        H_res,
        M,
        C,
        H_part.shape[0],
        MS_EPS,
        norm_eps,
        sinkhorn_eps,
        ITERS=iters,
        FUSE_NORM=norm_weight is not None,
        BLOCK_C=BLOCK_C,
        BLOCK_S=max(2, triton.next_power_of_2(H_part.shape[0])),
        SCALAR_SK=SCALAR_SINKHORN,
        num_warps=min(16, max(4, BLOCK_C // 256)),
    )
    return out, H_post, H_res

def _sm_count(device):
    if device not in _SM_COUNT:
        _SM_COUNT[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SM_COUNT[device]
