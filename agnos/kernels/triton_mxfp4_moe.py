"""agnos/kernels/triton_mxfp4_moe.py — Hardware-Agnostic Fused Grouped MXFP4 MoE Kernel (Triton 3.6).
Compiles the EXACT same source to:
  - AMD RDNA 3.5 / CDNA WMMA Matrix Cores (Strix Halo, XTX, MI300)
  - NVIDIA Tensor Cores (RTX 4090/5090, H100, B200)
ZERO vendor-specific intrinsics, ZERO unpacked FP16 weight buffer in RAM, 2 GPU launches for all 512 experts!
"""
from __future__ import annotations

import os

import json
import time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open


@triton.jit
def _e2m1_decode(nib):
    # Pure branchless hardware-agnostic OCP MXFP4 (E2M1) decode in registers!
    # 0..7: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0; bit 3 is sign.
    sign = tl.where((nib & 8) != 0, -1.0, 1.0)
    mag_i = nib & 7
    # mag lookup via fast register arithmetic / selects:
    # 0->0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
    v = tl.where(mag_i < 4, mag_i.to(tl.float32) * 0.5,
        tl.where(mag_i == 4, 2.0,
        tl.where(mag_i == 5, 3.0,
        tl.where(mag_i == 6, 4.0, 6.0))))
    return sign * v


@triton.jit
def agnos_triton_mxfp4_grouped_kernel(
    X_ptr, tok_idx_ptr, tok_w_ptr,
    Wp_ptr, Ws_ptr,
    tile_meta_ptr,
    Y_half_ptr, Y_out_f32_ptr,
    K: tl.constexpr, N_out: tl.constexpr,
    stride_xm, stride_ym,
    FUSE_RELU2: tl.constexpr,
    USE_INDEX_X: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,  # 64 (2 MXFP4 scale blocks of 32!)
):
    pid = tl.program_id(0)
    eid = tl.load(tile_meta_ptr + pid * 4 + 0)
    m_start = tl.load(tile_meta_ptr + pid * 4 + 1)
    m_cnt = tl.load(tile_meta_ptr + pid * 4 + 2)
    n_start = tl.load(tile_meta_ptr + pid * 4 + 3)

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = n_start + tl.arange(0, BLOCK_N)
    mask_m = offs_m < m_cnt
    mask_n = offs_n < N_out

    tok_ids = tl.load(tok_idx_ptr + m_start + offs_m, mask=mask_m, other=0)
    src_rows = tok_ids if USE_INDEX_X else (m_start + offs_m)

    K_half: tl.constexpr = K // 2
    K_blks: tl.constexpr = K // 32
    wp_exp_off = eid.to(tl.int64) * (N_out * K_half)
    ws_exp_off = eid.to(tl.int64) * (N_out * K_blks)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Half-width K offsets for packed MXFP4 bytes (each byte holds 2 consecutive K values!)
    offs_kh = tl.arange(0, BLOCK_K // 2)  # 0..31 -> covers 64 K elements!
    offs_k_even = offs_kh * 2
    offs_k_odd = offs_kh * 2 + 1
    blk_local = offs_kh >> 4  # 0 for first 16 bytes (32 vals), 1 for next 16 bytes (32 vals)

    for k0 in range(0, K, BLOCK_K):
        # Load X even/odd columns as [BLOCK_M, BLOCK_K//2] fp16
        xe = tl.load(X_ptr + src_rows[:, None].to(tl.int64) * stride_xm + (k0 + offs_k_even[None, :]), mask=mask_m[:, None], other=0.0)
        xo = tl.load(X_ptr + src_rows[:, None].to(tl.int64) * stride_xm + (k0 + offs_k_odd[None, :]), mask=mask_m[:, None], other=0.0)

        # Load packed MXFP4 weights [BLOCK_N, BLOCK_K//2] uint8 & E8M0 scales [BLOCK_N, BLOCK_K//2]
        pk = tl.load(Wp_ptr + wp_exp_off + offs_n[:, None].to(tl.int64) * K_half + (k0 // 2 + offs_kh[None, :]), mask=mask_n[:, None], other=0)
        sc_u8 = tl.load(Ws_ptr + ws_exp_off + offs_n[:, None].to(tl.int64) * K_blks + (k0 // 32 + blk_local[None, :]), mask=mask_n[:, None], other=127)
        sc = (sc_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)

        # In-register OCP MXFP4 decode -> FP16 hardware matrix-core tl.dot!
        we = (_e2m1_decode(pk & 15) * sc).to(tl.float16)          # [BLOCK_N, BLOCK_K//2]
        wo = (_e2m1_decode((pk >> 4) & 15) * sc).to(tl.float16)   # [BLOCK_N, BLOCK_K//2]

        # Hardware matrix-core dot (WMMA on AMD RDNA 3.5, Tensor Core on NVIDIA!)
        acc = tl.dot(xe, tl.trans(we), acc=acc)
        acc = tl.dot(xo, tl.trans(wo), acc=acc)

    if FUSE_RELU2:
        r = tl.maximum(acc, 0.0)
        # Exact NemoChonk build_relu_clamp(x, 16.0)^2: tanh(z) = (e^(2z)-1)/(e^(2z)+1)
        z = tl.minimum(r * 0.0625, 10.0)
        e2z = tl.exp(2.0 * z)
        r = 16.0 * (e2z - 1.0) / (e2z + 1.0)
        r = (r * r).to(tl.float16)
        tl.store(Y_half_ptr + (m_start + offs_m[:, None]).to(tl.int64) * stride_ym + offs_n[None, :], r, mask=mask_m[:, None] & mask_n[None, :])
    else:
        w = tl.load(tok_w_ptr + m_start + offs_m, mask=mask_m, other=0.0)
        val = acc * w[:, None]
        tl.atomic_add(Y_out_f32_ptr + tok_ids[:, None].to(tl.int64) * N_out + offs_n[None, :], val, mask=mask_m[:, None] & mask_n[None, :])


def build_tile_meta(uniq_e, counts, n_out, block_m=32, block_n=64):
    ue = uniq_e.tolist()
    cs = counts.tolist()
    n_blocks = range(0, n_out, block_n)
    rows = []
    off = 0
    for eid, cnt in zip(ue, cs):
        for m0 in range(0, cnt, block_m):
            mc = min(block_m, cnt - m0)
            for nb in n_blocks:
                rows.append((eid, off + m0, mc, nb))
        off += cnt
    return torch.tensor(rows, dtype=torch.int32, device="cuda").contiguous(), len(rows)
