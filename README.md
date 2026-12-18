# CMSC828G — mHC inside a decoder layer: kernels and layer-level fusion

## Goal

mHC (manifold-constrained hyper-connections) replaces a decoder layer's single residual stream with
n = 4 streams. Two libraries ship fast GPU kernels for its operations: NVIDIA Transformer Engine (TE,
Triton) and DeepSeek TileKernels (TK, TileLang). Timed on their own, these kernels are much faster than
the same operations in plain PyTorch.

A kernel that is optimized in isolation may not be fully optimized within a transformer layer. Inside a decoder layer the
mHC operations run around every attention and MLP sub-layer, in both the forward and the backward
pass. They also add work between the kernels: extra launches, residual tensors written by one
kernel and read back by the next, and autograd glue such as gradient sums and dtype casts.

This project measures that gap, and then closes part of it by **fusing the mHC kernels with the rest
of the decoder layer**, in the forward and the backward pass. The aim is not to rewrite the mHC math
inside TE's kernels. It is to remove the passes over memory and the kernel launches *between* mHC
and its neighbours:

- the sub-layer's RMSNorm;
- the next block's projection;
- the gradient hand-off between blocks and layers.

**Scope: n = 4 streams only.** TE's and TK's mHC kernels support only n = 4. A generic n (2, 4, 8)
was explored and dropped: it is not part of this project.

## 1. mHC kernels on their own (forward)

One H100 80GB, bf16, torch 2.14.1 + CUDA 13.0, triton 3.8.0, tilelang 0.1.16. µs per call, lower is
faster. Every output was checked against an fp32 PyTorch reference. TileKernels' official tests
(`pytest tests/mhc`): 120 passed.

| op | M × C | Triton (TE) | TileLang (TileKernels) | PyTorch |
|---|---|---|---|---|
| sinkhorn | 1024 × 1024 | 10.8 | 7.8 | 503.4 |
| sinkhorn | 16384 × 4096 | 16.9 | 13.0 | 500.4 |
| aggregate | 1024 × 1024 | 9.3 | 9.4 | 46.4 |
| aggregate | 16384 × 4096 | 223.1 | 222.9 | 2274.4 |
| combine | 1024 × 1024 | 12.2 | 12.0 | 118.7 |
| combine | 16384 × 4096 | 398.9 | 404.9 | 6928.1 |

## 2. The same kernels inside a decoder layer

`layers/` builds one pre-norm decoder layer with mHC in several ways. All of them share the same
attention (fused QKV, causal `F.scaled_dot_product_attention`, head_dim 128) and the same SwiGLU MLP
(4C, no biases). Only the mHC part differs.

| name | mHC computed by |
|---|---|
| `no_mhc` | nothing: plain single-stream residual (the cost floor) |
| `manual`, `nvidiaref`, `tilelangref` | PyTorch (ours; TE's and TK's PyTorch references) |
| `triton` | TE's Triton kernels |
| `tilelang` | TK's TileLang kernels behind our autograd wrappers, plus cuBLAS for the projection |
| `triton_fused` | **our fused layer** (§3) |
| `triton_fused_v1` | the first fused version, with a 3-kernel forward (kept for comparison) |

**Base config, forward + backward** (B=4, T=2048, C=1024, n=4, one layer; one H200, eager PyTorch):

| layer | fwd ms | bwd ms | fwd+bwd ms | mHC overhead ms | peak MB |
|---|---|---|---|---|---|
| no_mhc | 0.71 | 1.64 | 2.36 | – | 520 |
| PyTorch mHC (`manual` / `tilelangref` / `nvidiaref`)¹ | 4.1–9.5 | 7.4–9.6 | 11.5–19.2 | 9.2–16.8 | 1717–2280 |
| TE kernels (`triton`) | 1.35 | 2.25 | 3.60 | 1.24 | 735 |
| TK kernels (`tilelang`) | 1.36 | 2.16 | 3.53 | 1.17 | 734 |
| **fused (`triton_fused`)** | **0.87** | **2.15** | **3.02** | **0.66** | **652** |

¹ From the earlier sweep (`results/h200.jsonl`). All other rows are from `results/fused_fwd_bwd/`.
"mHC overhead" is the time above `no_mhc`, i.e. the cost of mHC itself.

- **The kernels help a lot in a layer, but leave overhead.** TE's and TK's kernels cut mHC's
  overhead from 9–17 ms (PyTorch) to 1.2–1.8 ms. That is still 50–75% on top of the plain layer.
  These timings vary between runs: at this size TE's layer is partly launch-bound, so its time
  depends on CPU load.
- **Fusing with the layer removes 30–65% of what is left** (most at small sizes, where launches
  dominate).

**mHC overhead, fused vs TE kernels** (ms, forward + backward):

| | B=1 | B=4 | B=16 | T=8192 | C=512 | C=4096 | L=5 |
|---|---|---|---|---|---|---|---|
| TE kernels | 2.84 | 1.24 | 3.48 | 3.42 | 2.58 | 3.20 | 5.15 |
| fused | 1.18 | 0.66 | 2.38 | 2.41 | 0.90 | 2.25 | 3.03 |
| fused / TE | 0.42 | 0.53 | 0.68 | 0.70 | 0.35 | 0.70 | 0.59 |

Whole-layer speed-up over TE ranges from 1.88–1.90× at the smallest sizes (B=1, T=512, C=512)
down to 1.04× (C=4096). The gap narrows at
large C because attention and the MLP grow as C² while mHC grows as n·C. Peak memory is 0.89–0.92× of
TE's at every size. Full tables (forward, backward, memory, every factor):
`results/fused_fwd_bwd/h200_layer.md`.

## 3. What the fused layer fuses

Per mHC block, x → u = RMSNorm(Σ pre_i·x_i) → f = sublayer(u) → x′ = post·f + Rᵀx. Code:
`layers/triton_fused.py`, `layers/kernels/mhc_fused_triton.py`,
`layers/kernels/mhc_post_proj_gen.py`.

**Forward: 2 kernels per block boundary** (TE: about 6). The design is from the ypeng12 branch.

- `mhc_post_proj` runs the **combine** of one block *and* the **projection of the next block** in
  one pass over x′, while x′ is still in registers. With few tokens it splits C across programs and
  writes partial sums. φ is split once into bf16 hi + lo halves (cached per weight version): one MMA
  pair per step, about 40× more accurate than tf32 (relative error of H vs fp64: 9.7e-6 vs 4.2e-4). It is generated by `scripts/gen_post_proj.py`
  (re-run the script after editing it; do not edit the generated file).
- `mhc_pre_part` adds up those partials, then does the mix scaling, sigmoid, Sinkhorn and aggregate,
  **plus the sub-layer's RMSNorm**, so the sub-layer gets its normalised input without a separate norm kernel.
- Across layers, a layer's last combine also computes the next layer's first projection.

**Backward: 2 Triton kernels + 1 cuBLAS GEMM per block** (TE: about 10 kernels plus autograd adds
and fp32 casts).

- `_pre_bwd_reduce` reads x, g_out, f and g_u once per token. It forms every reduction the mix
  backward needs and runs the RMSNorm, sigmoid, Sinkhorn (O(T) memory) and scaling backward in
  registers.
- `_pre_bwd_dx` writes grad_x once: R·g_out + pre·g_agg + φᵀg_H + 2x·g_Σx², so autograd sums
  nothing. In the same pass it emits the *previous* block's sub-layer gradient
  g_f = Σ_j post_j·g_x_j, which removes that block's combine-backward kernel. dφ is one cuBLAS GEMM.
- Blocks hand these results to each other through a `_Link`, checked by tensor pointer. Partial sums
  over tokens are deterministic (no atomics).

**Relation to TE's kernels.** The fused kernels are our own Triton code. TE's compiled kernels cannot
be merged with the operations around them, so fusing across their boundaries means re-implementing
them. They compute the same function with TE's conventions: σ for pre, 2σ for post, 20 Sinkhorn
iterations (row then column), RMS ε = fp32 eps. Checked against the same fp32 reference, their errors
match those of TE's own kernel layer (y 2.9e-3 vs 2.8e-3, grad_x 3.1e-3 vs 4.2e-3).

| | TE kernels | fused layer | why it differs |
|---|---|---|---|
| kernel boundaries | ~6 forward + ~10 backward kernels per block | 2 forward kernels; 2 backward kernels + 1 cuBLAS GEMM | the fusion with the RMSNorm, the next projection and the gradient hand-off |
| projection | tf32 MMA on an fp32 copy of x | bf16 hi + lo split of φ, two bf16 MMAs | no fp32 copy of x; about 40× more accurate |
| Sinkhorn | log-space | exp-space in the forward (the same iterates, without exp / log per step) | cheaper; equal up to rounding |
| residual layout | (M, C, n), streams interleaved | (M, n, C), each stream contiguous | the layout shared by the other layers here |

The math is unchanged. What changes is where the kernel boundaries fall, plus the two numerical
choices above, which do not change the result beyond rounding.

The first fused version (`triton_fused_v1`) has the same backward and a 3-kernel forward, with the
projection as a separate kernel. Design notes, rejected variants and its full sweep:
`docs/LAYER_FUSION.md`.

## 4. Status

Measured on one H200, n = 4.

- **Correctness.** The output and every gradient of `triton_fused` and `triton_fused_v1` (input, φ,
  α, β, norm weights, attention and MLP weights) match an fp32 reference. This covers 1–3 stacked
  layers, a token count that is not a multiple of the block size, and C from 128 to 512. No
  implementation keeps memory alive through reference cycles (`tests/test_no_cycles.py`).
- **Forward kernels alone** (CUDA graph): the 2-kernel forward is 1.27–18× faster than v1's 3
  kernels. It is also 1.01–1.25× faster than the original ypeng12 kernels, which use TE's
  (M, C, 4) layout (`results/fused_fwd_bwd/h200_forward_v1_v2_ypeng12.txt`).
- **Whole layer:** `triton_fused` and `triton_fused_v1` are within ±5%.
  - **8192 tokens and more:** v2's forward is 0–5% faster (3–5% when B or T grows, about 0% at C ≥ 2048).
  - **Up to 4096 tokens:** v2's forward is about 0.09 ms slower, from CPU-side launch overhead
    (Triton autotuner dispatch and Python), not GPU time.
- **Where the remaining cost is:** 77% of the fused layer's mHC overhead at the base config is in the
  backward (0.51 of 0.66 ms). That is the next target.
  - merge the two backward kernels so the second pass reads from L2;
  - apply the forward's tiling to the dx kernel;
  - cut launch overhead at small sizes (cached kernel configs or CUDA graphs).
- `scripts/bench_forward_v2.py` reports v2-vs-v1 mismatches of 1–2e-4 on H and pre/post, against its
  1e-4 limit. These are bf16 rounding differences in the combine (the layer tests above pass), but the
  script exits with an error until its limit is relaxed.

## How to run

You need an NVIDIA GPU with more than 5 GB of memory, gcc ≥ 11, and a CUDA toolkit whose version
matches torch's CUDA.

```bash
git clone --recurse-submodules https://github.com/step-cheng/cmsc828-mhc.git
cd cmsc828-mhc

pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install "tilelang==0.1.16" pytest numpy
pip install -e TileKernels --no-deps
export CUDA_HOME=/path/to/cuda-13.0

# TileKernels tests
(cd TileKernels && TK_TEST_LEVEL=0 python -m pytest tests/mhc -q)

# §1: kernels on their own (prints a results table)
python bench_kernels.py --only-official
```

Transformer Engine does not need to be installed. `bench_kernels.py` and the layers load its Triton
mHC kernels directly from the `TransformerEngine/` submodule.

The decoder-layer part (§2–§4):

```bash
# correctness: output + every gradient vs the fp32 reference, and the reference-cycle check
scripts/test_all.sh            # on a cluster: scripts/gpu.sh scripts/test_all.sh

# whole layer, forward / backward / memory, one factor at a time around the base config
python bench_layers.py --impls no_mhc triton tilelang triton_fused_v1 triton_fused \
    --sweep base batch seq hidden layers --out results.jsonl
python scripts/report.py results.jsonl

# forward kernels only: v1 vs v2 (vs the original ypeng12 kernels if --ypeng12-dir has fused_mhc.py)
python scripts/bench_forward_v2.py --ypeng12-dir /path/with/fused_mhc.py
python scripts/bench_forward_parts.py     # each forward kernel separately

# after editing scripts/gen_post_proj.py
python scripts/gen_post_proj.py
```

### Reproducing the final sweep

The final sweep starts from the base config B=4, T=4096, C=4096, n=4, L=1 and varies one factor at
a time: batch size, tokens, channels (hidden size) and layers. Results for H100-SXM and H200 are in
`results/final_sweep/{h100,h200}/`. On the cluster, `scripts/sbatch/submit.sh h100` (or `h200`) runs
all three stages below as Slurm jobs. To run them by hand on one GPU:

```bash
OUT=results/final_sweep/my_gpu; mkdir -p $OUT

# 1. tune the fused backward kernels' block sizes on this GPU, at the base shape (M = B*T = 16384)
python scripts/tune_fused_kernels.py --M 16384 --n 4 --C 4096 \
    --kernels post_bwd_gf pre_bwd_reduce pre_bwd_dx --json $OUT/tune_bwd.json > $OUT/tune_bwd.txt
export MHC_TUNED_CONFIGS=$OUT/tune_bwd.json   # the sweep and tests use the tuned configs

# 2. one sweep per factor around the base config
for S in batch seq hidden layers; do
    python bench_layers.py --impls no_mhc manual triton tilelang triton_fused \
        --base 4 4096 4096 4 1 --sweep $S \
        --values batch=1,2,4,8,16 seq=1024,2048,4096,16384 hidden=1024,2560,4096,5120,7168 layers=1,4,8 \
        --kernels --resume --out $OUT/sweep_$S.jsonl
done

# 3. tables and plots (forward time and peak memory vs each factor)
cat $OUT/sweep_*.jsonl > $OUT/all.jsonl
python scripts/report.py $OUT/all.jsonl --base 4 4096 4096 4 1 > $OUT/report.md
python results/plotting.py $OUT

# correctness at every hidden size of the sweep (optional; see scripts/sbatch/run_tests.sh)
for C in 1024 2560 4096 5120 7168; do
    python tests/test_layers.py --n 4 --hidden $C --seq 128 --batch 2 --alpha-tol 1.2e-1 \
        --impls manual triton tilelang triton_fused
done
```

A point that runs out of memory is written as an `"error": "OOM"` row and named in the plot legend.
In the existing results the only such point is `manual` at L=8.

## Hugging Face

https://huggingface.co/spaces/Ypeng12/mhc-kernel-fusion
