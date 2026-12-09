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


## Hugging Face

https://huggingface.co/spaces/Ypeng12/mhc-kernel-fusion



## Fused layer: ypeng12 forward + layer-fusion backward

`triton_fused` now uses the ypeng12 forward with the existing backward:

- **Forward**: 2 kernels per block boundary instead of 3.
  - `mhc_post_proj` combines `x' = post*f + R^T x` and computes the next block's projection partials in the same pass over `x'`.
  - `mhc_pre_part` reduces the partials and does the mix scaling, Sinkhorn, aggregate and RMSNorm.
- **Backward**: unchanged. The forward saves the same tensors (H, sum x², pre, post, R, s).
- **n = 2, 4, 8**: `scripts/gen_post_proj.py` generates one combine + projection kernel per n into `layers/kernels/mhc_post_proj_gen.py`. Re-run the script after editing it; do not edit the generated file.
- **Old forward**: still available as `triton_fused_v1`, for comparison.

**Status (H100), measured before the latest kernel change.**
- Output and every gradient match the fp32 reference for n = 2, 4, 8.
- Faster than `triton_fused_v1`:
  - at small and medium token counts, up to 30× at n = 8;
  - at n = 2 and n = 4 on every size tested.
- Known slow spots:
  - n = 4 was 1–11% slower than the original n = 4-only ypeng12 kernels;
  - n = 8 with ≥ 8192 tokens was 1.4–1.7× slower than `triton_fused_v1`.

**Latest change, not yet run on a GPU.** The combine + projection kernel now does what the ypeng12 kernel does:
- it joins the n streams into one tile and does one matrix multiply per step, instead of one per stream;
- it uses the same autotune space (at n = 4, exactly the same).

At n = 8 it computes the 80 mix columns as 64 + 16 instead of padding to 128.

As a safety net, the layer uses the old 3-kernel forward for n = 8 above 4096 tokens (`V2_MAX_TOKENS` in `mhc_fused_triton.py`). Re-measure with `scripts/bench_forward_v2.py`; remove that entry if v2 is now faster there.

```bash
# correctness: output + every gradient vs the fp32 reference
python tests/test_layers.py --n 4 --impls nvidiaref triton_fused triton_fused_v1
python tests/test_layers.py --n 8 --layers 2 --seq 100 --hidden 128 --impls nvidiaref triton_fused triton_fused_v1
python tests/test_no_cycles.py

# kernel forward: v1 vs v2 (vs the original ypeng12 kernels if --ypeng12-dir has fused_mhc.py)
python scripts/bench_forward_v2.py
python scripts/bench_forward_parts.py     # time of each forward kernel separately

# whole layer, forward and forward+backward
python bench_layers.py --impls no_mhc tilelang triton_fused_v1 triton_fused --sweep base n batch hidden

# after editing scripts/gen_post_proj.py
python scripts/gen_post_proj.py
```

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
