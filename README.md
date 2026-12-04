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


## some idea found 

#At the smallest size (T = 1024, C = 1024), mHC takes about 65% of layer time. 
# The likely cause is launch overhead rather than the GPU work itself: each mHC call launches about 10 small kernels plus Python calls, 
# so the GPU probably waits on the CPU to issue work. This is not verified yet; a profiler trace (e.g. torch.profiler) would confirm it. 
# If it holds, fusing several kernels into one, or using CUDA Graphs, would help at small sizes.
#  That matches the optimization direction we chose.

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
