import torch
import torch.nn as nn
import torch.nn.functional as F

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

class mHCDecoderLayerManual(nn.Module):
    def __init__(self, hidden_dim, n_channels, n_heads, ffn_dim, sk_iterations=20):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_channels = n_channels
        self.sk_iterations = sk_iterations

        self.input_layernorm = nn.RMSNorm(hidden_dim, eps=1e-7)
        self.post_attention_layernorm = nn.RMSNorm(hidden_dim, eps=1e-7)

        self.mhsa = nn.MultiheadAttention(hidden_dim, n_heads, bias=False, batch_first=True)
        self.mlp = SwiGluMLP(hidden_dim, ffn_dim)

        self.mhc_norm_attn = nn.RMSNorm(hidden_dim*n_channels, 1e-7, False)
        self.mhc_norm_mlp = nn.RMSNorm(hidden_dim*n_channels, 1e-7, False)

        self.proj_res_attn = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels*n_channels), True)
        self.alpha_res_attn = nn.Parameter(0.01*torch.ones(1), True)
        self.b_res_attn = nn.Parameter(torch.zeros(n_channels*n_channels), True)

        self.proj_pre_attn = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels), True)
        self.alpha_pre_attn = nn.Parameter(0.01*torch.ones(1), True)
        self.b_pre_attn = nn.Parameter(torch.zeros(n_channels), True)

        self.proj_post_attn = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels), True)
        self.alpha_post_attn = nn.Parameter(0.01*torch.ones(1), True)
        self.b_post_attn = nn.Parameter(torch.zeros(n_channels), True)

        self.proj_res_mlp = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels*n_channels), True)
        self.alpha_res_mlp = nn.Parameter(0.01*torch.ones(1), True)
        self.b_res_mlp = nn.Parameter(torch.zeros(n_channels*n_channels), True)

        self.proj_pre_mlp = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels), True)
        self.alpha_pre_mlp = nn.Parameter(0.01*torch.ones(1), True)
        self.b_pre_mlp = nn.Parameter(torch.zeros(n_channels), True)

        self.proj_post_mlp = nn.Parameter(0.02*torch.randn(n_channels*hidden_dim, n_channels), True)
        self.alpha_post_mlp = nn.Parameter(0.01*torch.ones(1), True)
        self.b_post_mlp = nn.Parameter(torch.zeros(n_channels), True)

    def sinkhorn_knopp(self, mat: torch.Tensor):

        mat = F.softmax(mat, dim=-1) + 1e-6
        mat = mat / mat.sum(dim=-2, keepdim=True)
        for _ in range(self.sk_iterations-1):
            mat = mat / mat.sum(dim=-2, keepdim=True)    # column normalization
            mat = mat / mat.sum(dim=-1, keepdim=True)    # row normalization

        return mat

    def forward(self, hidden_state: torch.Tensor):
        residual = hidden_state
        B, T, N, D = hidden_state.shape

        # handle attention
        hidden_state_flat = self.mhc_norm_attn(hidden_state.reshape(B,T,-1))
        H_pre_attn = nn.functional.sigmoid(hidden_state_flat @ self.proj_pre_attn * self.alpha_pre_attn + self.b_pre_attn)
        H_post_attn = 2* nn.functional.sigmoid(hidden_state_flat @ self.proj_post_attn * self.alpha_post_attn + self.b_post_attn)
        H_res_attn = (hidden_state_flat @ self.proj_res_attn * self.alpha_res_attn + self.b_res_attn).reshape(B, T, N, N)
        H_res_attn = self.sinkhorn_knopp(H_res_attn)

        hidden_state = self.input_layernorm((H_pre_attn.unsqueeze(-1) * hidden_state).sum(dim=-2))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=hidden_state.device)
        hidden_state = self.mhsa(hidden_state, hidden_state, hidden_state, need_weights=False, is_causal=True, attn_mask=mask)[0].unsqueeze(-2) * H_post_attn.unsqueeze(-1)

        hidden_state = residual = H_res_attn.transpose(-1,-2) @ residual + hidden_state


        # handle mHC with MLP
        hidden_state_flat = self.mhc_norm_mlp(hidden_state.reshape(B,T,-1))
        H_pre_mlp = nn.functional.sigmoid(hidden_state_flat @ self.proj_pre_mlp * self.alpha_pre_mlp + self.b_pre_mlp)
        H_post_mlp = 2* nn.functional.sigmoid(hidden_state_flat @ self.proj_post_mlp * self.alpha_post_mlp + self.b_post_mlp)
        H_res_mlp = (hidden_state_flat @ self.proj_res_mlp * self.alpha_res_mlp + self.b_res_mlp).reshape(B, T, N, N)
        H_res_mlp = self.sinkhorn_knopp(H_res_mlp)

        hidden_state = self.post_attention_layernorm((H_pre_mlp.unsqueeze(-1) * hidden_state).sum(dim=-2))
        hidden_state = self.mlp(hidden_state).unsqueeze(-2) * H_post_mlp.unsqueeze(-1)

        hidden_state = H_res_mlp.transpose(-1,-2) @ residual + hidden_state

        return hidden_state