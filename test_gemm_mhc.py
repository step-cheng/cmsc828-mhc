"""
Correctness tests for gemm_mhc.py (and fused_mhc.py's K2 it builds on), against plain torch.

    pytest -q test_gemm_mhc.py          (needs a CUDA GPU)

Tolerances: bf16 outputs are compared with rtol 1.6e-2 (2 bf16 ulps); a bf16 value of magnitude 4
has ulp 0.03, so atol is set per test from the output's scale. fp32 mixing matrices: 1e-4.
"""
import torch
import torch.nn.functional as F

import fused_mhc as fm
import gemm_mhc as gm

N = 4
try:
    import pytest
    parametrize = pytest.mark.parametrize
except ImportError:  # run without pytest: python test_gemm_mhc.py
    pytest = None

    def parametrize(names, values):
        def deco(fn):
            fn.cases = values
            return fn
        return deco

SHAPES = [(1, 1024), (16, 1024), (64, 2048), (300, 1024), (2048, 2048)]


def make(M, C, K=None, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, device="cuda")
    K = K or C
    return dict(
        x=r(M, N * C).bfloat16(),
        a=r(M, K).bfloat16(),
        w=(r(C, K) / K ** 0.5).bfloat16(),
        bias=(0.1 * r(C)).bfloat16(),
        phi=(0.02 * r(24, N * C)).contiguous(),
        alpha=torch.tensor([0.8, 1.2, 1.5], device="cuda"),
        beta=(0.5 * r(24)).contiguous(),
        H_post=2 * torch.sigmoid(r(M, N)),
        H_res=torch.softmax(r(M, N, N), -1).contiguous(),
        nw=(1 + 0.1 * r(C)).bfloat16(),
    )


def combine_ref(y, H_post, x, H_res):
    M, K = x.shape
    C = K // N
    xs = x.float().view(M, C, N)
    out = y.float()[:, :, None] * H_post[:, None, :] + torch.einsum("mci,mij->mcj", xs, H_res)
    return out.to(x.dtype).view(M, K)


@parametrize("M,C", SHAPES)
def test_linear(M, C):
    d = make(M, C, K=2 * C)
    torch.testing.assert_close(gm.linear(d["a"], d["w"], d["bias"]), F.linear(d["a"], d["w"], d["bias"]),
                               rtol=1.6e-2, atol=1e-2)


@parametrize("M,C", SHAPES)
def test_gemm_combine_project(M, C):
    d = make(M, C)
    x_new, (H_part, ss_part, G_part) = gm.gemm_combine_project(
        d["a"], d["w"], d["bias"], d["H_post"], d["x"], d["H_res"], fm.prep_phi(d["phi"]))
    y = F.linear(d["a"], d["w"], d["bias"])
    ref = combine_ref(y, d["H_post"], d["x"], d["H_res"])
    torch.testing.assert_close(x_new, ref, rtol=1.6e-2, atol=3e-2)

    # partials, checked against torch applied to OUR x_new (isolates the reductions from rounding)
    H, ss, G = gm.exact_partials(x_new, d["phi"])
    torch.testing.assert_close(H_part.sum(0), H[0], rtol=2e-3, atol=2e-2)  # tf32 dot
    torch.testing.assert_close(ss_part.sum(0), ss[0], rtol=1e-4, atol=1e-2)
    torch.testing.assert_close(G_part.sum(0), G[0], rtol=1e-4, atol=1e-2)


@parametrize("M,C", SHAPES)
def test_k1_precision(M, C):
    """K1 (combine + projection) with tf32 and bf16x2 projections: same x_new, partials vs fp64 torch."""
    d = make(M, C)
    phi4 = fm.prep_phi(d["phi"])
    outs = {p: fm.combine_project(d["a"], d["H_post"], d["x"], d["H_res"], phi4, precision=p)
            for p in ("tf32", "bf16x2")}
    x_new = outs["tf32"][0]
    torch.testing.assert_close(outs["bf16x2"][0], x_new, rtol=0, atol=0)
    H = (x_new.double() @ d["phi"].double().T).float()  # (M, 24)
    for p, (_, (H_part, ss_part)) in outs.items():
        got = H_part.sum(0)[:, :24]
        err = ((got - H).abs().max() / H.abs().max()).item()
        print(f"  K1 {p} M={M} C={C}: max rel err of H {err:.1e}")
        assert err < (2e-3 if p == "tf32" else 2e-4), (p, err)


def test_phi_split_cache_not_stale():
    """Regression: the bf16x2 phi split was cached by address, so a new phi4 allocated where a freed
    one lived got the old split. Several different phis in a row must each give their own projection."""
    M, C = 64, 2048
    for seed in range(3):
        d = make(M, C, seed=seed)
        phi4 = fm.prep_phi(d["phi"])
        H = (d["x"].double() @ d["phi"].double().T).float()
        for _ in range(2):  # second call hits the cache (a WeakKeyDictionary raised here)
            _, (H_part, _) = fm.combine_project(None, None, d["x"], None, phi4, precision="bf16x2")
            err = ((H_part.sum(0)[:, :24] - H).abs().max() / H.abs().max()).item()
            assert err < 2e-4, (seed, err)
        del phi4, H_part, d


@parametrize("M,C", SHAPES)
def test_coef_and_prologue(M, C):
    """Level 3 (coef + prologue GEMM) against level 1 (K2 + cuBLAS), from the same partials."""
    d = make(M, C)
    part = gm.exact_partials(d["x"], d["phi"])
    eps = 1e-7
    h, post_k2, res_k2 = fm.mix_aggregate_norm(part[:2], d["x"], d["alpha"], d["beta"], d["nw"], eps)
    coef, post, res = gm.mhc_coef(part, d["alpha"], d["beta"], C, eps)
    torch.testing.assert_close(post, post_k2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(res, res_k2, rtol=1e-4, atol=1e-5)

    # coef reproduces K2's normalized h (up to K2's bf16 rounding of h before the norm)
    xs = d["x"].float().view(M, C, N)
    h_coef = (torch.einsum("mci,mi->mc", xs, coef) * d["nw"].float()).bfloat16()
    torch.testing.assert_close(h_coef, h, rtol=1.6e-2, atol=3e-2)

    out = gm.gemm_prologue(d["x"], coef, d["nw"], d["w"], d["bias"])
    torch.testing.assert_close(out, F.linear(h, d["w"], d["bias"]), rtol=3e-2, atol=5e-2)


PROLOGUE_SHAPES = [(1, 1024), (8, 1024), (32, 1024), (1, 4096), (8, 2048)]


def _k1_part_and_k2(d, C, eps=1e-6):
    """K1's partials for d["x"] and K2's outputs from them (the level-1 reference)."""
    _, part = fm.combine_project(None, None, d["x"], None, fm.prep_phi(d["phi"]))
    h, Hp, Hr = fm.mix_aggregate_norm(part, d["x"], d["alpha"], d["beta"], d["nw"], eps)
    return part, h, Hp, Hr


@parametrize("M,C", PROLOGUE_SHAPES)
def test_prologue_matches_k2(M, C):
    """Level 5: the prologue GEMM's H_post / H_res and its A operand equal K2's outputs.
    With W = I the GEMM returns its A tiles exactly (one non-zero product per output, fp32 accumulate),
    so K2's h is compared element by element. Allowed: h differs by at most 1 bf16 ulp in a few
    elements (fp32 sums over the row are ordered differently from K2's, so rstd can differ in its last
    bit and flip a rounding)."""
    eps = 1e-6
    d = make(M, C)
    part, h_ref, Hp_ref, Hr_ref = _k1_part_and_k2(d, C, eps)
    eye = torch.eye(C, device="cuda", dtype=torch.bfloat16)
    h, (Hp, Hr) = gm.prologue_linear(d["x"], part, d["alpha"], d["beta"], d["nw"], eps, eye)
    print(f"  M={M} C={C}: |dH_post| {(Hp - Hp_ref).abs().max().item():.1e}"
          f"  |dH_res| {(Hr - Hr_ref).abs().max().item():.1e}")
    torch.testing.assert_close(Hp, Hp_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(Hr, Hr_ref, rtol=1e-6, atol=1e-6)
    ulp = (h.view(torch.int16).int() - h_ref.view(torch.int16).int()).abs()
    frac = (ulp > 0).float().mean().item()
    print(f"  M={M} C={C}: h differs from K2 in {frac:.2e} of elements, max {ulp.max().item()} ulp")
    assert ulp.max().item() <= 1 and frac < 1e-3, (ulp.max().item(), frac)


@parametrize("M,C", PROLOGUE_SHAPES)
def test_prologue_linear(M, C):
    """Level 5 GEMM output vs K2 + cuBLAS (level 1), with bias, and the coefs=False path."""
    eps = 1e-6
    d = make(M, C)
    part, h_ref, _, _ = _k1_part_and_k2(d, C, eps)
    w = (torch.randn(3 * C, C, device="cuda") / C ** 0.5).bfloat16()
    b = (0.1 * torch.randn(3 * C, device="cuda")).bfloat16()
    ref = F.linear(h_ref, w, b)
    out, _ = gm.prologue_linear(d["x"], part, d["alpha"], d["beta"], d["nw"], eps, w, b)
    torch.testing.assert_close(out, ref, rtol=1.6e-2, atol=2e-2)
    out2 = gm.prologue_linear(d["x"], part, d["alpha"], d["beta"], d["nw"], eps, w, b, coefs=False)
    torch.testing.assert_close(out2, ref, rtol=1.6e-2, atol=2e-2)  # own autotune key: other tiles


if __name__ == "__main__":
    import sys
    if pytest is not None:
        sys.exit(pytest.main([__file__, "-q"]))
    failed = 0
    for fn in (test_linear, test_gemm_combine_project, test_k1_precision, test_coef_and_prologue):
        for case in fn.cases:
            try:
                fn(*case)
                print(f"PASS {fn.__name__}{case}")
            except Exception as e:
                failed += 1
                print(f"FAIL {fn.__name__}{case}: {str(e).splitlines()[0]}")
                print("   ", " | ".join(str(e).splitlines()[1:6]))
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)


SPLITK_SHAPES = [(1, 1024), (8, 4096), (16, 1024), (64, 2048)]


@parametrize("M,C", SPLITK_SHAPES)
def test_splitk_partials(M, C):
    """Split-K GEMM: its partial sums add up to a @ w^T (fp32 reference)."""
    d = make(M, C, K=4 * C)
    part = gm.splitk_partials(d["a"], d["w"])
    ref = d["a"].float() @ d["w"].float().T
    torch.testing.assert_close(part.sum(0), ref, rtol=1e-3, atol=1e-3)


@parametrize("M,C", SPLITK_SHAPES)
def test_k1_reduces_splitk(M, C):
    """K1 fed split-K partials (+ bias) gives exactly the x that K1 fed the reduced, bf16-rounded y
    gives: the reduction is summed in the same order (split 0, 1, ...; then bias). The projection
    partials h, s are fp32 sums whose order follows the autotuned tile shape, which may differ
    between the two calls (F_SPLITS is an autotune key), so they match to fp32 rounding only."""
    d = make(M, C, K=4 * C)
    phi4 = fm.prep_phi(d["phi"])
    part = gm.splitk_partials(d["a"], d["w"])
    y = part[0].clone()
    for s in range(1, part.shape[0]):
        y = y + part[s]
    y = (y + d["bias"].float()).to(torch.bfloat16)
    x1, (h1, s1) = fm.combine_project(part, d["H_post"], d["x"], d["H_res"], phi4, y_bias=d["bias"])
    x2, (h2, s2) = fm.combine_project(y, d["H_post"], d["x"], d["H_res"], phi4)
    torch.testing.assert_close(x1, x2, rtol=0, atol=0)
    torch.testing.assert_close(h1, h2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s1, s2, rtol=1e-5, atol=1e-5)
