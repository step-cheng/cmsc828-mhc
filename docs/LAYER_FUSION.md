# mHC inside a decoder layer: baselines, kernels, and layer-level fusion

All numbers: one NVIDIA H200 (`csd-h200-cml`, sm_90), bf16 activations, fp32 mHC parameters,
torch 2.13.0+cu130, triton 3.7.1, tilelang 0.1.16. Timing is `triton.testing.do_bench` (CUDA events,
L2 flushed between runs), median.

## 1. Verification of the starting claims

| # | Claim | Verdict |
|---|---|---|
| 1 | `bench_kernels.py` times the mHC kernels for all projections, forward and backward; Sinkhorn is the most important speedup. | **Mostly false.** It times only sinkhorn, aggregate (pre-mix) and expand+combine (post), **forward only** under `torch.no_grad()`. The projection GEMM / RMS / scale steps and every backward are not timed. Sinkhorn has the largest *relative* speedup (~500 µs → 8–17 µs), but its PyTorch time is flat from M = 1k to 16k: it is launch-bound (20 iterations × several tiny kernels). In absolute time, combine (6.9 → 0.4 ms) and aggregate (2.3 → 0.22 ms) save far more at large M×C. |
| 2 | File locations / what exists. | **Mostly true, with corrections.** TE's autograd wrappers are in `transformer_engine/pytorch/triton/mhc.py`, the Triton kernels in `transformer_engine/common/triton/mhc.py`. TE does have a PyTorch mHC implementation: the reference operators in `tests/pytorch/test_mhc.py`. `tile_kernels/torch/mhc.py` holds TileKernels' PyTorch references for every mHC step, not only projections. Its TileLang kernels (`tile_kernels/mhc/*_kernel.py`) are bare fwd/bwd functions with no autograd wrappers, and the prenorm GEMM is expected from DeepGEMM (not part of TileKernels). Neither repo has an mHC decoder layer. TE's kernels only support n = 4; TileKernels' post backward is written for n = 4. |
| 3 | Fusion gives a speedup in forward and backward, larger as the residual stream widens. | Plausible; measured below (§5). |
| 4 | Attention vs MLP placement should not matter; norm placement and layer count might. | The mHC math and fusion opportunities are identical for both sublayers: in both, pre-mix feeds an RMSNorm and a GEMM, and a linear output feeds combine. Norm placement matters for fusion: with pre-norm, the sublayer RMSNorm folds into the aggregate kernel. mHC is defined for pre-norm; post-norm on n streams is not well defined. Layer count: measured in §5. |

`layers/manual.py` also had a Sinkhorn bug, which Stephen fixed during this work. It used `exp` followed by
`softmax` with no `dim`, which on a 4-D tensor normalised over the **sequence** axis.

## 2. Implementations (`layers/`)

| name | file | mHC computed by | attention / MLP |
|---|---|---|---|
| `manual` | `manual.py` | Stephen's PyTorch (separate pre / post / res projections, softmax Sinkhorn) | shared |
| `nvidiaref` | `nvidiaref.py` | TE's PyTorch reference ops (fp64 projection, log-space Sinkhorn) | shared |
| `tilelangref` | `tilelangref.py` | TileKernels' PyTorch reference ops | shared |
| `triton` | `triton_mHClayer.py` | TE Triton kernels: `mhc_generate_mix_and_aggregate` + `mhc_fused_expand_combine` | shared |
| `tilelang` | `tilelang_mHClayer.py` | TileKernels TileLang kernels behind our autograd wrappers (+ cuBLAS for the prenorm GEMM) | shared |
| `triton_fused` | `triton_fused.py` + `kernels/mhc_fused_triton.py` | **ours**, fused with the layer (§3) | shared |
| `no_mhc` | `common.py` | plain single-stream pre-norm residual (cost without mHC) | shared |

Shared modules (`common.py`): fused-QKV causal attention via `F.scaled_dot_product_attention`
(FlashAttention / cuDNN backend), SwiGLU MLP (4C), `nn.RMSNorm` pre-norms, no biases, head_dim 128.
All layers are loaded from the same canonical weights (`make_canonical_layer`) and take the same
input, each in its native layout: TE uses (B, T, C, n), the others (B, T, n, C).

Correctness (`tests/test_layers.py`, `scripts/test_all.sh`): output and **every** gradient (input,
φ/α/β in canonical form, norm weights, attention / MLP weights) of each bf16 layer are compared with
an fp32 reference of the same convention. Limits: relative L2 error < 3e-2, or < 5e-2 for the scalar
α gradients. Cases: n ∈ {2, 4, 8}, 1–3 stacked layers, M not a multiple of the block size, C ∈ {128, 256, 512}.

## 3. What the fused layer changes

RESULTS_DESIGN_PLACEHOLDER

## 4. Results

RESULTS_PLACEHOLDER

## 5. Answers to the scaling questions

SCALING_PLACEHOLDER

## 6. How to reproduce

```bash
scripts/gpu.sh scripts/test_all.sh                                   # correctness
scripts/gpu.sh python bench_layers.py --sweep batch seq hidden n layers --kernels --out results/h200.jsonl
python scripts/report.py results/h200.jsonl                          # tables
scripts/gpu.sh python scripts/profile_layer.py --impls triton triton_fused   # per-kernel times
scripts/gpu.sh python scripts/tune_fused_kernels.py                  # kernel block-size search
```
