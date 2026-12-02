"""
Plan A:
Create a single layer transformer model with mHC, and benchmark the speed of:
- triton
- tilelang
- provided pytorch
- naive pytorch implementation that you write

Then, make a detailed report as to which kernel is the fastest.

"""

# Task 12/02/2026: Stephen finish the naive pytorch implementation
# Yuliang understand/test tilelang and triton speed

import torch
import torch.nn as nn

class SwiGluMLP(nn.Module):
    def __init__(self, hidden_dim, ffn_dim):
        super().__init__()
        self.upact = nn.Linear(hidden_dim, ffn_dim)
        self.upgate = nn.Linear(hidden_dim, ffn_dim)
        self.down = nn.Linear(ffn_dim, hidden_dim)

    def forward(self, x):
        x_act = self.upact(x)
        x_gate = nn.functional.silu(self.upgate(x))
        x = x_act * x_gate
        x = self.down(x)
        return x

class mHCDecoderLayer(nn.Module):
    def __init__(self, hidden_dim, head_dim, n_heads, ffn_dim):
        super().__init__()
        self.mlp = SwiGluMLP(hidden_dim, ffn_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, n_heads, bias=False)



