"""agnos/kv_hadamard.py — Hardware-Agnostic Hadamard-Rotated 4-Bit KV Cache (q4_0_had).
Applies an exact orthonormal Fast Walsh-Hadamard Transform (FWHT) along head_dim before
group-32 symmetric 4-bit quantization to flatten outlier channels and cut KV RAM by ~3.6x.
100% PyTorch/Triton hardware-agnostic (AMD ROCm + NVIDIA CUDA + CPU).
"""
from __future__ import annotations

import math
import torch


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension (power-of-2 D)."""
    D = x.shape[-1]
    assert (D & (D - 1)) == 0 and D > 0, f"FWHT requires power-of-2 head_dim, got {D}"
    y = x.float().reshape(-1, D)
    h = 1
    while h < D:
        y = y.view(-1, D // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, D)
        h *= 2
    return (y / math.sqrt(D)).view_as(x)


def quantize_kv_q4_had(x: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack FP16/BF16 KV tensor [..., D] into uint8 nibble-packed q4_0_had + FP16 group scales (~3.6x smaller)."""
    D = x.shape[-1]
    assert D % group_size == 0
    x_rot = fwht_last_dim(x)
    orig = x_rot.shape[:-1]
    g = x_rot.view(*orig, D // group_size, group_size)
    max_abs = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (max_abs / 7.0).to(torch.float16)  # [..., D//G, 1]
    q = torch.round(g / scale.float()).clamp(-8, 7).to(torch.int8)  # signed 4-bit [-8..7]
    u = (q + 8).to(torch.uint8)  # [0..15]
    # Pack two 4-bit values per uint8 byte
    u_pairs = u.view(*orig, D // 2, 2)
    packed = (u_pairs[..., 0] | (u_pairs[..., 1] << 4)).contiguous()
    return packed, scale.squeeze(-1).contiguous()


def dequantize_kv_q4_had(packed: torch.Tensor, scale: torch.Tensor, group_size: int = 32, dtype=torch.float16) -> torch.Tensor:
    """Unpack q4_0_had back to FP16/BF16 via inverse FWHT (FWHT is self-inverse!)."""
    orig = packed.shape[:-1]
    D = packed.shape[-1] * 2
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    q = torch.stack((lo, hi), dim=-1).view(*orig, D // group_size, group_size).float()
    x_rot = (q * scale.unsqueeze(-1).float()).view(*orig, D)
    return fwht_last_dim(x_rot).to(dtype)
