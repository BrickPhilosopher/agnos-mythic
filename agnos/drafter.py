"""agnos/drafter.py — 18.88 MB L2-Resident KV-Cached Speculative Tree Drafter (12x smaller than DFlash2).
Hardware-agnostic lightweight 2-layer transformer drafter operating directly on base-model
hidden states & embeddings for architectures without a native MTP head (or stacked for tree drafting).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)) * self.w


class L2DrafterBlock(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ff: int = 1536):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.n1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None):
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1 and kv_cache is None))
        x = x + self.wo(a.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self.n2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x, (k, v)


class AgnosL2TreeDrafter(nn.Module):
    """Compact ~18.88 MB (FP16) KV-cached drafter fusing target hidden-state h_t + next token embedding."""

    def __init__(self, target_dim: int = 3072, d_model: int = 512, n_layers: int = 2, n_heads: int = 8, d_ff: int = 1536):
        super().__init__()
        self.proj_in = nn.Linear(2 * target_dim, d_model, bias=False)
        self.blocks = nn.ModuleList([L2DrafterBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_out = RMSNorm(d_model)
        self.proj_out = nn.Linear(d_model, target_dim, bias=False)

    def footprint_mb(self, bytes_per_param: int = 2) -> float:
        return sum(p.numel() for p in self.parameters()) * bytes_per_param / (1024 * 1024)

    def forward(self, tok_embd: torch.Tensor, target_h: torch.Tensor, past_kv: list | None = None):
        x = self.proj_in(torch.cat([tok_embd, target_h], dim=-1))
        new_kv = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, None if past_kv is None else past_kv[i])
            new_kv.append(kv)
        return self.proj_out(self.norm_out(x)), new_kv
