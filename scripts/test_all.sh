#!/bin/bash
# Correctness sweep for every layer implementation (run on a GPU node, e.g. scripts/gpu.sh scripts/test_all.sh).
set -e
cd "$(dirname "$0")/.."
python tests/test_layers.py --n 4
python tests/test_layers.py --n 4 --layers 3 --impls triton tilelang triton_fused triton_fused_v1
python tests/test_layers.py --n 4 --seq 100 --hidden 512 --impls triton tilelang triton_fused triton_fused_v1
python tests/test_layers.py --n 4 --layers 2 --seq 100 --hidden 128 --impls nvidiaref triton_fused triton_fused_v1
python tests/test_no_cycles.py
echo "ALL TESTS PASSED"
