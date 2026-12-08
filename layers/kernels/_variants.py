"""Experimental kernel variants, timed against mhc_fused_triton by scripts/compare_variants.py."""
import torch
import triton
import triton.language as tl

from .mhc_fused_triton import _load_mix_inputs, _sinkhorn_bwd, mix_count, padded_mix_count


# post forward, one 2-D (BM, BC) tile per output stream, one dot per stream (no 3-D reshape)
@triton.jit
def post_fwd_v2(f_ptr, x_ptr, post_ptr, R_ptr, out_ptr, phi_ptr, H_ptr, sq_ptr,
                M, C, K, N,
                n: tl.constexpr, NP: tl.constexpr, HAS_NEXT: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    m2 = mask_m[:, None]
    ar_n = tl.arange(0, n)
    ar_c = tl.arange(0, BC)
    ar_np = tl.arange(0, NP)
    acc = tl.zeros([BM, NP], dtype=tl.float32)
    sq = tl.zeros([BM], dtype=tl.float32)
    for c0 in range(0, C, BC):
        F = tl.load(f_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], mask=m2, other=0.0).to(tl.float32)
        X3 = tl.load(x_ptr + offs_m[:, None, None] * K + ar_n[None, :, None] * C + c0 + ar_c[None, None, :],
                     mask=mask_m[:, None, None], other=0.0).to(tl.float32)
        for j in tl.static_range(n):
            pj = tl.load(post_ptr + offs_m * n + j, mask=mask_m, other=0.0)
            Rj = tl.load(R_ptr + offs_m[:, None] * (n * n) + ar_n[None, :] * n + j, mask=m2, other=0.0)  # R[:, :, j]
            Oj = (pj[:, None] * F + tl.sum(Rj[:, :, None] * X3, axis=1)).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + offs_m[:, None] * K + j * C + c0 + ar_c[None, :], Oj, mask=m2)
            if HAS_NEXT:
                O = Oj.to(tl.float32)
                P = tl.load(phi_ptr + ar_np[:, None] * K + j * C + c0 + ar_c[None, :], mask=(ar_np < N)[:, None],
                            other=0.0)
                acc = tl.dot(O, tl.trans(P), acc, input_precision="tf32")
                sq += tl.sum(O * O, axis=1)
    if HAS_NEXT:
        tl.store(H_ptr + offs_m[:, None] * NP + ar_np[None, :], acc, mask=m2)
        tl.store(sq_ptr + offs_m, sq, mask=mask_m)


def launch_post_fwd_v2(f2, x3, post, R, phi_next, BM=32, BC=64, num_warps=4):
    M, n, C = x3.shape
    out = torch.empty_like(x3)
    NP = padded_mix_count(n)
    H = torch.empty(M, NP, device=x3.device, dtype=torch.float32)
    sq = torch.empty(M, device=x3.device, dtype=torch.float32)
    post_fwd_v2[(triton.cdiv(M, BM),)](f2, x3, post, R, out, phi_next, H, sq, M, C, n * C, mix_count(n), n=n, NP=NP,
                                       HAS_NEXT=True, BM=BM, BC=BC, num_warps=num_warps)
    return out, H, sq


# post forward on a 2-D grid (token block, column block); the next projection is written as
# per-column-block partials Hpart (S, M, NP), sqpart (S, M) that the consumer sums
@triton.jit
def post_fwd_v3(f_ptr, x_ptr, post_ptr, R_ptr, out_ptr, phi_ptr, H_ptr, sq_ptr,
                M, C, K, N,
                n: tl.constexpr, NP: tl.constexpr, HAS_NEXT: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0)
    pid_c = tl.program_id(1)
    c0 = pid_c * BC
    offs_m = pid * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    ar_n = tl.arange(0, n)
    ar_c = tl.arange(0, BC)
    ar_np = tl.arange(0, NP)
    ar_kk = tl.arange(0, n * BC)
    kk_col = (ar_kk // BC) * C + c0 + (ar_kk % BC)
    rr = ar_n[:, None] * n + ar_n[None, :]
    m3 = mask_m[:, None, None]
    post = tl.load(post_ptr + offs_m[:, None] * n + ar_n[None, :], mask=mask_m[:, None], other=0.0)
    R = tl.load(R_ptr + offs_m[:, None, None] * (n * n) + rr[None, :, :], mask=m3, other=0.0)
    F = tl.load(f_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    O = post[:, :, None] * F[:, None, :]
    for i in tl.static_range(n):
        Xi = tl.load(x_ptr + offs_m[:, None] * K + i * C + c0 + ar_c[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        Ri = tl.sum(tl.where((ar_n == i)[None, :, None], R, 0.0), axis=1)
        O += Ri[:, :, None] * Xi[:, None, :]
    Ob = O.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None, None] * K + ar_n[None, :, None] * C + c0 + ar_c[None, None, :], Ob, mask=m3)
    if HAS_NEXT:
        O2 = tl.reshape(Ob.to(tl.float32), (BM, n * BC))
        P = tl.load(phi_ptr + ar_np[:, None] * K + kk_col[None, :], mask=(ar_np < N)[:, None], other=0.0)
        acc = tl.dot(O2, tl.trans(P), input_precision="tf32")
        tl.store(H_ptr + pid_c * M * NP + offs_m[:, None] * NP + ar_np[None, :], acc, mask=mask_m[:, None])
        tl.store(sq_ptr + pid_c * M + offs_m, tl.sum(O2 * O2, axis=1), mask=mask_m)


def launch_post_fwd_v3(f2, x3, post, R, phi_next, BM=32, BC=64, num_warps=4):
    M, n, C = x3.shape
    out = torch.empty_like(x3)
    NP = padded_mix_count(n)
    S = C // BC
    Hp = torch.empty(S, M, NP, device=x3.device, dtype=torch.float32)
    sqp = torch.empty(S, M, device=x3.device, dtype=torch.float32)
    post_fwd_v3[(triton.cdiv(M, BM), S)](f2, x3, post, R, out, phi_next, Hp, sqp, M, C, n * C, mix_count(n), n=n,
                                         NP=NP, HAS_NEXT=True, BM=BM, BC=BC, num_warps=num_warps)
    return out, Hp, sqp


# backward dx on a 2-D grid (token block, column block), no persistent loop; d phi left to cuBLAS,
# d norm-weight written as per-token-block partials
@triton.jit
def dx_v3(x_ptr, go_ptr, gu_ptr, w_ptr, pre_ptr, R_ptr, s_ptr, cagg_ptr, gsq_ptr, gH_ptr, phi_ptr,
          postprev_ptr, gx_ptr, gfprev_ptr, gw_part_ptr,
          M, C, K, N,
          n: tl.constexpr, NP: tl.constexpr, HAS_PREV: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    c0 = pid_c * BC
    ar_n = tl.arange(0, n)
    ar_c = tl.arange(0, BC)
    ar_np = tl.arange(0, NP)
    ar_kk = tl.arange(0, n * BC)
    col = (ar_kk // BC) * C + c0 + (ar_kk % BC)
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
    phiC = tl.load(phi_ptr + ar_np[:, None] * K + col[None, :], mask=(ar_np < N)[:, None], other=0.0)
    agg = tl.sum(X3 * pre[:, :, None], axis=1).to(gx_ptr.dtype.element_ty).to(tl.float32)
    g_agg = s[:, None] * GU * w[None, :] - cagg[:, None] * agg
    GX3 = pre[:, :, None] * g_agg[:, None, :] + 2.0 * X3 * gsq[:, None, None]
    for j in tl.static_range(n):
        GOj = tl.load(go_ptr + offs_m[:, None] * K + j * C + c0 + ar_c[None, :], mask=m2, other=0.0).to(tl.float32)
        Rj = tl.sum(tl.where((ar_n == j)[None, None, :], R, 0.0), axis=2)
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


def launch_dx_v3(x3, go3, gu2, w, pre, R, s, cagg, gsq, gH, phi, post_prev, BM=32, BC=32, num_warps=4):
    M, n, C = x3.shape
    NP = padded_mix_count(n)
    gm = triton.cdiv(M, BM)
    gx = torch.empty_like(x3)
    gf = torch.empty(M, C, device=x3.device, dtype=x3.dtype)
    gw_part = torch.empty(gm, C, device=x3.device, dtype=torch.float32)
    dx_v3[(gm, C // BC)](x3, go3, gu2, w, pre, R, s, cagg, gsq, gH, phi, post_prev, gx, gf, gw_part,
                         M, C, n * C, mix_count(n), n=n, NP=NP, HAS_PREV=True, BM=BM, BC=BC, num_warps=num_warps)
    return gx, gf, gw_part


# backward reduce: element-wise accumulators, reduced over the hidden dim only once at the end
@triton.jit
def reduce_v2(x_ptr, go_ptr, f_ptr, gu_ptr, w_ptr, H_ptr, sq_ptr, s_ptr, alpha_ptr, beta_ptr,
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
    xv_a = tl.zeros([BM, n, BC], dtype=tl.float32)
    fg_a = tl.zeros([BM, n, BC], dtype=tl.float32)
    G_a = tl.zeros([BM, n, n, BC], dtype=tl.float32)
    XG_a = tl.zeros([BM, n, n, BC], dtype=tl.float32)
    for c0 in range(0, C, BC):
        off3 = offs_m[:, None, None] * K + ar_n[None, :, None] * C + c0 + ar_c[None, None, :]
        X3 = tl.load(x_ptr + off3, mask=m3, other=0.0).to(tl.float32)
        GO3 = tl.load(go_ptr + off3, mask=m3, other=0.0).to(tl.float32)
        F = tl.load(f_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], mask=m2, other=0.0).to(tl.float32)
        V = tl.load(gu_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], mask=m2, other=0.0).to(tl.float32) \
            * tl.load(w_ptr + c0 + ar_c).to(tl.float32)[None, :]
        xv_a += X3 * V[:, None, :]
        fg_a += GO3 * F[:, None, :]
        G_a += X3[:, :, None, :] * X3[:, None, :, :]
        XG_a += X3[:, :, None, :] * GO3[:, None, :, :]
    xv = tl.sum(xv_a, axis=2)
    fg = tl.sum(fg_a, axis=2)
    G = tl.sum(G_a, axis=3)
    XG = tl.sum(XG_a, axis=3)

    Hpre, Hpost, Hres, r, h_pre, h_post, h_res = _load_mix_inputs(H_ptr, sq_ptr, alpha_ptr, beta_ptr, offs_m, mask_m,
                                                                  K, eps_rms, n, NP)
    a0 = tl.load(alpha_ptr)
    a1 = tl.load(alpha_ptr + 1)
    a2 = tl.load(alpha_ptr + 2)
    pre = tl.sigmoid(h_pre)
    post = 2.0 * tl.sigmoid(h_post)
    s = tl.load(s_ptr + offs_m, mask=mask_m, other=0.0)
    cagg = s * s * s * tl.sum(pre * xv, axis=1) / C
    g_pre = s[:, None] * xv - cagg[:, None] * tl.sum(G * pre[:, None, :], axis=2)
    g_hpre = g_pre * pre * (1.0 - pre)
    g_hpost = fg * post * (1.0 - 0.5 * post)
    g_hres = _sinkhorn_bwd(h_res, XG, hist_ptr, offs_m, mask_m, n, ITERS)
    tl.store(gH_ptr + offs_m[:, None] * NP + ar_n[None, :], g_hpre * (a0 * r)[:, None], mask=m2)
    tl.store(gH_ptr + offs_m[:, None] * NP + n + ar_n[None, :], g_hpost * (a1 * r)[:, None], mask=m2)
    tl.store(gH_ptr + offs_m[:, None, None] * NP + 2 * n + rr[None, :, :], g_hres * (a2 * r)[:, None, None], mask=m3)
    dpre = tl.sum(g_hpre * Hpre, axis=1)
    dpost = tl.sum(g_hpost * Hpost, axis=1)
    dres = tl.sum(tl.sum(g_hres * Hres, axis=2), axis=1)
    g_r = a0 * dpre + a1 * dpost + a2 * dres
    tl.store(gsq_ptr + offs_m, -0.5 * g_r * r * r * r / K, mask=mask_m)
    tl.store(cagg_ptr + offs_m, cagg, mask=mask_m)
    part = part_ptr + pid * NPART
    tl.store(part + 0, tl.sum(dpre * r, axis=0))
    tl.store(part + 1, tl.sum(dpost * r, axis=0))
    tl.store(part + 2, tl.sum(dres * r, axis=0))
    tl.store(part + 3 + ar_n, tl.sum(g_hpre, axis=0))
    tl.store(part + 3 + n + ar_n, tl.sum(g_hpost, axis=0))
    tl.store(part + 3 + 2 * n + rr, tl.sum(g_hres, axis=0))


def launch_reduce(kernel, x3, go3, f2, gu2, w, alpha, beta, H, sq, s, iters, eps, BM, BC, num_warps):
    M, n, C = x3.shape
    NP = padded_mix_count(n)
    N = mix_count(n)
    dev = x3.device
    gH = torch.zeros(M, NP, device=dev, dtype=torch.float32)
    gsq = torch.empty(M, device=dev, dtype=torch.float32)
    cagg = torch.empty(M, device=dev, dtype=torch.float32)
    hist = torch.empty(M, max(iters, 1), 2, n, device=dev, dtype=torch.float32)
    grid = triton.cdiv(M, BM)
    NPART = triton.next_power_of_2(3 + N)
    part = torch.empty(grid, NPART, device=dev, dtype=torch.float32)
    kernel[(grid,)](x3, go3, f2, gu2, w, H, sq, s, alpha, beta, gH, gsq, cagg, part, hist, M, C, n * C, eps,
                    n=n, NP=NP, NPART=NPART, ITERS=iters, BM=BM, BC=BC, num_warps=num_warps)
    return gH, gsq, cagg, part


# backward dx, one 2-D tile per stream (no 3-D reshape); d phi left to cuBLAS
@triton.jit
def dx_v2(x_ptr, go_ptr, gu_ptr, w_ptr, pre_ptr, R_ptr, s_ptr, cagg_ptr, gsq_ptr, gH_ptr, phi_ptr,
          postprev_ptr, gx_ptr, gfprev_ptr, gw_part_ptr,
          M, C, K, N,
          n: tl.constexpr, NP: tl.constexpr, HAS_PREV: tl.constexpr,
          BM: tl.constexpr, BC: tl.constexpr, SPLIT_M: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_m = tl.program_id(1)
    c0 = pid_c * BC
    ar_n = tl.arange(0, n)
    ar_c = tl.arange(0, BC)
    ar_np = tl.arange(0, NP)
    w = tl.load(w_ptr + c0 + ar_c).to(tl.float32)
    gw = tl.zeros([BC], dtype=tl.float32)
    for mb in range(pid_m, tl.cdiv(M, BM), SPLIT_M):
        offs_m = mb * BM + tl.arange(0, BM)
        mask_m = offs_m < M
        m2 = mask_m[:, None]
        X3 = tl.load(x_ptr + offs_m[:, None, None] * K + ar_n[None, :, None] * C + c0 + ar_c[None, None, :],
                     mask=mask_m[:, None, None], other=0.0).to(tl.float32)
        GO3 = tl.load(go_ptr + offs_m[:, None, None] * K + ar_n[None, :, None] * C + c0 + ar_c[None, None, :],
                      mask=mask_m[:, None, None], other=0.0).to(tl.float32)
        GU = tl.load(gu_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], mask=m2, other=0.0).to(tl.float32)
        pre = tl.load(pre_ptr + offs_m[:, None] * n + ar_n[None, :], mask=m2, other=0.0)
        s = tl.load(s_ptr + offs_m, mask=mask_m, other=0.0)
        cagg = tl.load(cagg_ptr + offs_m, mask=mask_m, other=0.0)
        gsq = tl.load(gsq_ptr + offs_m, mask=mask_m, other=0.0)
        gH = tl.load(gH_ptr + offs_m[:, None] * NP + ar_np[None, :], mask=m2, other=0.0)
        agg = tl.sum(X3 * pre[:, :, None], axis=1).to(gx_ptr.dtype.element_ty).to(tl.float32)
        g_agg = s[:, None] * GU * w[None, :] - cagg[:, None] * agg
        gf = tl.zeros([BM, BC], dtype=tl.float32)
        for i in tl.static_range(n):
            Xi = tl.load(x_ptr + offs_m[:, None] * K + i * C + c0 + ar_c[None, :], mask=m2, other=0.0).to(tl.float32)
            pi = tl.load(pre_ptr + offs_m * n + i, mask=mask_m, other=0.0)
            Ri = tl.load(R_ptr + offs_m[:, None] * (n * n) + i * n + ar_n[None, :], mask=m2, other=0.0)  # R[:, i, :]
            P = tl.load(phi_ptr + ar_np[:, None] * K + i * C + c0 + ar_c[None, :], mask=(ar_np < N)[:, None], other=0.0)
            gxi = pi[:, None] * g_agg + 2.0 * Xi * gsq[:, None] + tl.sum(Ri[:, :, None] * GO3, axis=1) \
                + tl.dot(gH, P, input_precision="tf32")
            gxb = gxi.to(gx_ptr.dtype.element_ty)
            tl.store(gx_ptr + offs_m[:, None] * K + i * C + c0 + ar_c[None, :], gxb, mask=m2)
            if HAS_PREV:
                gf += tl.load(postprev_ptr + offs_m * n + i, mask=mask_m, other=0.0)[:, None] * gxb.to(tl.float32)
        if HAS_PREV:
            tl.store(gfprev_ptr + offs_m[:, None] * C + c0 + ar_c[None, :], gf.to(gfprev_ptr.dtype.element_ty), mask=m2)
        gw += tl.sum(GU * (agg * s[:, None]).to(gx_ptr.dtype.element_ty).to(tl.float32), axis=0)
    tl.store(gw_part_ptr + pid_m * C + c0 + ar_c, gw)


def launch_dx_v2(x3, go3, gu2, w, pre, R, s, cagg, gsq, gH, phi, post_prev, BM=16, BC=64, num_warps=4, waves=4):
    from .mhc_fused_triton import num_sms

    M, n, C = x3.shape
    NP = padded_mix_count(n)
    col_blocks = C // BC
    split_m = max(1, min(triton.cdiv(M, BM), triton.cdiv(waves * num_sms(x3.device), col_blocks)))
    gx = torch.empty_like(x3)
    gf = torch.empty(M, C, device=x3.device, dtype=x3.dtype)
    gw_part = torch.empty(split_m, C, device=x3.device, dtype=torch.float32)
    dx_v2[(col_blocks, split_m)](x3, go3, gu2, w, pre, R, s, cagg, gsq, gH, phi, post_prev, gx, gf, gw_part,
                                 M, C, n * C, mix_count(n), n=n, NP=NP, HAS_PREV=True, BM=BM, BC=BC,
                                 SPLIT_M=split_m, num_warps=num_warps)
    return gx, gf, gw_part
