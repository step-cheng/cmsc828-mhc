"""
Plan A:
Create a single layer transformer model with mHC, and benchmark the speed of:
- triton
- tilelang
- provided pytorch
- naive pytorch implementation that you write

Then, make a detailed report as to which kernel is the fastest.

"""

#At the smallest size (T = 1024, C = 1024), mHC takes about 65% of layer time. 
# The likely cause is launch overhead rather than the GPU work itself: each mHC call launches about 10 small kernels plus Python calls, 
# so the GPU probably waits on the CPU to issue work. This is not verified yet; a profiler trace (e.g. torch.profiler) would confirm it. 
# If it holds, fusing several kernels into one, or using CUDA Graphs, would help at small sizes.
#  That matches the optimization direction we chose.

# Task 12/02/2026: Stephen finish the naive pytorch implementation
# Yuliang understand/test tilelang and triton speed

import torch
import torch.nn as nn
import torch.nn.functional as F
from layers import mHCDecoderLayerManual
import time


def test(layer_class):
    hidden_dim = 64
    n_channels = 4
    torch.manual_seed(0)
    input = torch.randn(4, 128, n_channels, 64)

    # naive implementation
    layer = layer_class(hidden_dim, n_channels, 4, 4*hidden_dim)
    tic = time.perf_counter()
    output = layer(input)
    toc = time.perf_counter()

    print(f'code ran in {(toc - tic)*1000} ms!')

if __name__ == '__main__':
    layer_class = {
        'naive': mHCDecoderLayerManual,
        'nvidia-ref': mHCDecoderLayerNvidiaRef,
    }
    test(layer_class)