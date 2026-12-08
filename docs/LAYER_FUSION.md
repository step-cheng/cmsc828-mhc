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

Where the baselines lose time. At the base config (B=4, T=2048, C=1024, n=4, one layer), the TE and TK
layers add about 1.7 ms of mHC on top of the 2.33 ms the plain layer needs for forward and backward.
Profiling TE's layer shows three sources:

* **Many small kernels per block.** The forward of one block runs projection, scale, Sinkhorn,
  aggregate, RMSNorm and expand-combine as separate kernels. The backward runs about 10 more. Each
  one reads the n·C-wide residual again.
* **Autograd glue.** The residual feeds both pre-mix and combine, so autograd sums the two
  gradients with separate bf16 adds (≈ 265 µs). The dφ path also casts x to fp32 (≈ 198 µs of
  copies).
* **Writing then reading.** The combine writes x′, and the next block's projection immediately
  reads it back. Each block's grad_x is assembled from three partial gradients.

`layers/triton_fused.py` with `layers/kernels/mhc_fused_triton.py` implements the same math and
conventions as TE (log-space Sinkhorn with 20 iterations, post = 2σ, ε_RMS = fp32 eps). Unlike TE's
kernels, it works for any n ≤ 8. Per mHC block:

| | TE kernels | fused |
|---|---|---|
| forward | projection, scale, Sinkhorn, aggregate (4 Triton) + RMSNorm + expand_combine | `_proj` → `_pre_fwd` (scale + σ + Sinkhorn + aggregate + **the sublayer's RMSNorm**) → sublayer → `_post_fwd` (combine) |
| backward | ~10 kernels + autograd adds + fp32 casts | `_pre_bwd_reduce` + `_pre_bwd_dx` + one cuBLAS GEMM for dφ |
| GPU kernels per fwd+bwd (whole layer, base config) | 116 (TK: 104) | 67 (plain layer: 46) |

Design points:

1. **Pre-norm folded into the aggregate.** The sublayer's RMSNorm runs on the aggregated stream
   inside `_pre_fwd`, so the sublayer receives a normalised bf16 tensor without a separate norm
   kernel. The norm-weight gradient is produced in the backward kernels.
2. **One backward reduction pass per block.** `_pre_bwd_reduce` reads x, g_out, f and g_u once per
   token. It forms every reduction the mix backward needs (⟨x_i, w·g_u⟩, the Gram matrix ⟨x_i, x_k⟩,
   ⟨x_i, g_out_j⟩, ⟨f, g_out_j⟩). It then runs the RMSNorm, sigmoid, Sinkhorn and scale backward in
   registers, which gives g_H, g_Σx² and partial dα/dβ.
3. **Sinkhorn backward in O(T) memory.** The forward stores no iterates. The backward stores the
   20 row and column sums and rebuilds each iterate from them, instead of re-running the forward
   T times (O(T²)) or saving 20 n×n matrices per token.
4. **grad_x written once.** `_pre_bwd_dx` computes R·g_out + pre·g_agg + φᵀg_H + 2x·g_Σx² in one
   pass, so autograd never sums gradients and nothing is cast to fp32. In the same pass it emits
   the *previous* block's sublayer gradient g_f = Σ_j post_j·g_x_j, which removes that block's
   combine-backward kernel. Blocks pass this g_f and the precomputed H through a `_Link`. The
   receiver checks the tensor pointer and recomputes if the residual was replaced.
5. **Deterministic.** Gradients summed over tokens (dα, dβ, norm weight) are written as per-block
   partials and summed with `torch.sum`, not with atomics.
6. **bf16×2 projection.** φ is fp32. The kernel splits each tile in registers into bf16 hi + lo and
   runs two bf16 MMAs with fp32 accumulation. This is faster than TE's tf32 MMA on an fp32 copy of
   x, and more precise: the relative error of H against fp64 is 9.7e-6 vs 4.2e-4 for tf32.
7. **Attention and MLP unchanged.** The fused layer reuses the shared SDPA attention and SwiGLU
   modules. Every gain comes from the mHC part.

What did **not** help (measured at M=8192, n=4, C=1024, H200; scripts in `scripts/compare_variants.py`
and `scripts/tune_fused_kernels.py`, logs in `results/tuning/`):

| idea | result |
|---|---|
| next block's projection as an epilogue of the combine (saves re-reading x′) | 150 µs vs 55 µs combine + 45 µs separate projection: the n+1 MMA operands force small tiles on the bandwidth-bound combine |
| 2-D-tile rewrites of the combine (per output stream; (token, column) grid with split partial H) | 168 µs and 240 µs vs 150 µs |
| element-wise accumulators in the backward reduction (sum once at the end) | 107 µs vs 98 µs |
| dφ accumulated inside the dx kernel | slower than dx without it + a 35 µs cuBLAS GEMM |
| persistent split-M dx kernel | 185 µs vs 165 µs for a plain (token block, column block) grid |

**Bug found while benchmarking.** An earlier version kept the sublayer output f *with its autograd
graph* in the link that `_PreFn`'s context holds. That forms a reference cycle, so a forward without
backward was freed only at the next garbage collection. Forward-only timing was inflated
(2.15 → 0.89 ms after the fix), and memory would leak in grad-enabled forward-only use. The fix keeps
only f's values. `tests/test_no_cycles.py` now checks that every implementation frees a dropped
forward immediately.

Limits: n ≤ 8 (at n = 16 the 288-row projection tile does not fit in shared memory). C must be a
multiple of every kernel's column tile (up to 2048/n). Powers of two always satisfy this; tested range
128–4096. At n = 8 the projection reaches only
~660 GB/s, because the 80 mixes pad to 128 MMA rows; a cuBLAS path would likely do better there.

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
