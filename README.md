# CMSC828G — mHC kernel benchmark

Forward-pass timing of the mHC ops (n = 4 streams): NVIDIA Transformer Engine (Triton), DeepSeek TileKernels (TileLang), and plain PyTorch.

## Results

All runs: one H100 80GB, bf16, torch 2.14.1 + CUDA 13.0, triton 3.8.0, tilelang 0.1.16.

- **TileKernels official tests** (`pytest tests/mhc`): 120 passed.
- **Kernel timing** (µs per call, lower is faster). Every output was checked against an fp32 PyTorch reference.

| op | M × C | Triton (TE) | TileLang (TileKernels) | PyTorch |
|---|---|---|---|---|
| sinkhorn | 1024 × 1024 | 10.8 | 7.8 | 503.4 |
| sinkhorn | 16384 × 4096 | 16.9 | 13.0 | 500.4 |
| aggregate | 1024 × 1024 | 9.3 | 9.4 | 46.4 |
| aggregate | 16384 × 4096 | 223.1 | 222.9 | 2274.4 |
| combine | 1024 × 1024 | 12.2 | 12.0 | 118.7 |
| combine | 16384 × 4096 | 398.9 | 404.9 | 6928.1 |


## Our work: mHC fused into the decoder layer

The table above times each mHC op on its own. In a model, these ops run inside every decoder
layer (attention + MLP), twice per layer, and TE runs them as about 6 separate GPU kernels each
time.

We wrote 2 kernels that do the same math (`fused_mhc.py`). We also moved one small step of the
layer's matrix multiply into them (`gemm_mhc.py`). The outputs are the same, checked by 39 tests;
only the speed changes.

**In short: how much faster**

| What is timed | Ours vs TE | Ours vs DeepSeek (TileLang) |
|---|---|---|
| The mHC kernels alone, large input (16384 tokens) | **1.25–1.36×** | **1.17–1.27×** |
| A whole decoder layer, generating text (1–32 sequences) | **1.39–1.82×** | not measured |
| A whole decoder layer, long prompt (4 × 1024 tokens) | ≈ 1.0× (no gain) | not measured |

When generating text, TE's mHC makes a layer 41–102% slower than the same layer without mHC.
With ours it is −1% to +11% slower, so mHC costs almost nothing extra.

**Why it is faster**

- **Fewer kernels.** When generating one token, each kernel has little to compute. Most of its
  time is the fixed cost of starting it and waiting for it, so fewer kernels means less time.
- **Less data movement.** TE writes the 4-stream residual to memory and reads it back between its
  kernels. Ours does more work per read: about 14 instead of 20 elements moved per token per
  hidden channel.

**The mHC kernels alone** (µs, same timing method as the table above). Each row times one full mHC
step between two sub-layers. TE runs its 6 kernels for it, DeepSeek its 4, and we run K1 + K2:

| M × C | Triton (TE) | TileLang (TileKernels) | Ours (K1 + K2) |
|---|---|---|---|
| 16384 × 1024 | 290.6 | 272.8 | **214.1** |
| 16384 × 4096 | 1006.9 | 947.0 | **805.7** |

Our K1 and K2 run at 2150–2310 GB/s, close to the H100's usable memory bandwidth. Their outputs
match TE's to 1–2 bf16 ulps. DeepSeek's projection GEMM (DeepGEMM) is not installed, so our K1 in
projection-only mode stands in for it.

The smaller 1024-token inputs are left out. With this timing method they mostly measure the CPU
cost of launching kernels, which inflates our advantage over TE to 3–8×. The layer tables below
use CUDA graphs, which remove that cost.

**Time for one decoder layer to generate 1 token** (µs, lower is faster; one H100, CUDA graph):

| Hidden size C | Batch B | Without mHC | With mHC, TE | With mHC, ours | Ours vs TE |
|---|---|---|---|---|---|
| 1024 | 1 | 63.8 | 129.0 | 70.9 | 1.82× |
| 1024 | 8 | 78.8 | 154.0 | 85.2 | 1.81× |
| 1024 | 32 | 111.5 | 190.0 | 118.4 | 1.60× |
| 2048 | 1 | 106.4 | 200.4 | 110.4 | 1.82× |
| 2048 | 8 | 123.6 | 231.2 | 127.3 | 1.82× |
| 2048 | 32 | 191.5 | 287.8 | 195.7 | 1.47× |
| 4096 | 1 | 247.5 | 403.2 | 245.9 | 1.64× |
| 4096 | 8 | 284.4 | 452.7 | 284.2 | 1.59× |
| 4096 | 32 | 412.1 | 580.0 | 416.6 | 1.39× |

Example, first row: a layer without mHC takes 63.8 µs. With TE's mHC kernels it takes 129.0 µs,
twice as long. With ours it takes 70.9 µs, 11% more than without mHC.

Processing a prompt of 4 sequences × 128 tokens:

| Hidden size C | TE | Ours | Ours vs TE |
|---|---|---|---|
| 1024 | 160.4 µs | 95.6 µs | 1.68× |
| 2048 | 282.8 µs | 186.9 µs | 1.51× |
| 4096 | 660.4 µs | 485.4 µs | 1.36× |

**What we changed** (most useful first)

1. **Biggest gain.** TE's ~6 mHC kernels become 2:
   - **K1**: mixes the 4 streams and computes the next projection.
   - **K2**: Sinkhorn + aggregate + RMSNorm.
2. **Large gain when generating.** K1 splits its work over more GPU programs instead of looping.
   At C = 1024, this cut mHC's extra cost from +37% to +15%.
3. **Accuracy, not speed.** The projection uses two bf16 halves of the weights: same speed, about
   100× more accurate than tf32.
4. **Small gain.** cuBLAS ends the o_proj / down matrix multiplies with a separate kernel that adds up partial
   results. K1 now does that addition while it reads them. This removes one kernel per layer
   (2–4% faster when generating).

**Tried, but slower**

These are kept in `gemm_mhc.py`:

- putting mHC inside the matrix multiply, at its end or its start;
- merging K1 and K2 into one kernel.

**Limitations**

- The 2-kernel design is the same idea used by vLLM and DeepSeek. We implemented it
  independently. Our own additions are change 4 and the measurements of which fusions help.
- These numbers are from one H100, random weights, and a single layer rather than a whole model.
- The speedup shrinks as more tokens are processed at once: 1.39× at B = 32, C = 4096, and about
  the same as TE for a 4 × 1024-token prompt. Attention and the matrix multiplies, which we did not
  change, then take most of the time. Why the 1.25–1.36× kernel gain does not show up in that
  prompt case is not yet understood.
- Not yet compared with vLLM's mHC kernels.

**Files**

| File | What it does |
|---|---|
| `fused_mhc.py` | Our 2 mHC kernels. **K1** (`combine_project`) mixes the sub-layer output into the 4 streams and computes the next projection in the same pass. **K2** (`mix_aggregate_norm`) runs Sinkhorn, merges the 4 streams into 1, and applies RMSNorm. |
| `gemm_mhc.py` | Matrix multiplies used with K1. `splitk_partials` is our split-K GEMM: it leaves the partial sums for K1 to add up. The file also keeps the slower GEMM-fused experiments. |
| `layer_gemm_bench.py` | Builds one full decoder layer in each version (no mHC, TE, ours, experiments) and times it. The tables above come from here. |
| `test_gemm_mhc.py` | Correctness tests. Our outputs are checked against PyTorch and against the unfused path. |
| `layer_bench.py` | Shared layer-benchmark helpers: TE's mHC ops, parameter packing, CUDA-graph timing. |
| `bench_fused.py` | Times the mHC kernels alone, ours vs TE, and checks that the outputs match. |
| `bench_vs_deepseek.py` | Times the mHC kernels alone, ours vs DeepSeek's TileKernels, and checks the outputs. |
| `postmix.py` | An experimental variant used by `layer_gemm_bench.py` (versions L4 / L4f). |

**Run it**

```bash
python -m pytest -q test_gemm_mhc.py      # correctness, 39 tests
python bench_fused.py --te-root TransformerEngine --tokens 16384 --hidden 1024 4096
python bench_vs_deepseek.py --tokens 16384 --hidden 1024 4096
python layer_gemm_bench.py --te-root TransformerEngine --hidden 1024 2048 4096 \
  --decode-batch 1 8 32 --prefill 128 --graph no_mhc te L1 L1sk --skip L1_tri L2 L3 L4 L4f L5
```

In the output, `L1sk` is our final version and `te` is TE.

## Hugging Face

https://huggingface.co/spaces/Ypeng12/mhc-kernel-fusion



## How to run

You need an NVIDIA GPU with more than 5 GB of memory, gcc ≥ 11, and a CUDA toolkit whose version matches torch's CUDA.

```bash
git clone --recurse-submodules https://github.com/step-cheng/cmsc828-mhc.git
cd cmsc828-mhc

pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install "tilelang==0.1.16" pytest numpy
pip install -e TileKernels --no-deps
export CUDA_HOME=/path/to/cuda-13.0

# TileKernels tests
(cd TileKernels && TK_TEST_LEVEL=0 python -m pytest tests/mhc -q)

# Kernel benchmark (prints a results table)
python bench_kernels.py --only-official
```

Transformer Engine does not need to be installed. `bench_kernels.py` loads its Triton mHC kernels directly from the `TransformerEngine/` submodule.
