"""agnos/kernels/triton_mxfp4_moe_v3.py — ZERO-SYNC Static-Grid Hardware-Agnostic Triton 3.6 Grouped MXFP4 MoE!
100% CUDAGraph / HIPGraph capturable on BOTH AMD ROCm and NVIDIA CUDA:
  - 1-CTA Triton Tile Planner (zero torch.nonzero, zero .item(), zero host syncs!)
  - Shared m_tile_meta reused across BOTH W1 (N=4096) and W2 (N=768)
  - 2D static grid (MAX_M_TILES, N_out // BLOCK_N) with nanosecond early-exit for unused tiles
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from agnos.kernels.triton_mxfp4_moe import _e2m1_decode


@triton.jit
def triton_plan_moe_tiles_kernel(
    se_ptr,                # [M_total] sorted expert IDs (int32/int64)
    m_tile_meta_ptr,       # [MAX_M_TILES, 3] int32 output: (eid, m_start, m_cnt)
    num_m_tiles_ptr,       # [1] int32 output
    M_total: tl.constexpr,
    N_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # Single-program fast planner: scans sorted se[0..M_total-1] in 1 wave!
    # Zero torch.nonzero, zero .item(), 100% static shape & CUDAGraph/HIPGraph safe!
    if tl.program_id(0) != 0:
        return
    t_idx = 0
    if M_total > 0:
        cur_e = tl.load(se_ptr + 0).to(tl.int32)
        run_start = 0
        run_len = 1
        for i in range(1, M_total):
            e = tl.load(se_ptr + i).to(tl.int32)
            if e == cur_e:
                run_len += 1
            else:
                # Emit ceil(run_len / BLOCK_M) tiles for cur_e
                m0 = 0
                while m0 < run_len:
                    mc = tl.minimum(BLOCK_M, run_len - m0)
                    tl.store(m_tile_meta_ptr + t_idx * 3 + 0, cur_e)
                    tl.store(m_tile_meta_ptr + t_idx * 3 + 1, run_start + m0)
                    tl.store(m_tile_meta_ptr + t_idx * 3 + 2, mc)
                    t_idx += 1
                    m0 += BLOCK_M
                cur_e = e
                run_start = i
                run_len = 1
        # Final run
        m0 = 0
        while m0 < run_len:
            mc = tl.minimum(BLOCK_M, run_len - m0)
            tl.store(m_tile_meta_ptr + t_idx * 3 + 0, cur_e)
            tl.store(m_tile_meta_ptr + t_idx * 3 + 1, run_start + m0)
            tl.store(m_tile_meta_ptr + t_idx * 3 + 2, mc)
            t_idx += 1
            m0 += BLOCK_M
    tl.store(num_m_tiles_ptr, t_idx)


@triton.jit
def agnos_triton_mxfp4_grouped_2d_kernel(
    X_ptr, tok_idx_ptr, tok_w_ptr,
    Wp_ptr, Ws_ptr,
    m_tile_meta_ptr,       # [MAX_M_TILES, 3] int32: (eid, m_start, m_cnt)
    num_m_tiles_ptr,       # [1] int32
    Y_half_ptr, Y_out_f32_ptr,
    K: tl.constexpr, N_out: tl.constexpr,
    stride_xm, stride_ym,
    FUSE_RELU2: tl.constexpr,
    USE_INDEX_X: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m_idx = tl.program_id(0)
    num_mt = tl.load(num_m_tiles_ptr)
    if m_idx >= num_mt:
        return
    nb_idx = tl.program_id(1)
    n_start = nb_idx * BLOCK_N

    eid = tl.load(m_tile_meta_ptr + m_idx * 3 + 0)
    m_start = tl.load(m_tile_meta_ptr + m_idx * 3 + 1)
    m_cnt = tl.load(m_tile_meta_ptr + m_idx * 3 + 2)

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

    offs_kh = tl.arange(0, BLOCK_K // 2)
    offs_k_even = offs_kh * 2
    offs_k_odd = offs_kh * 2 + 1
    blk_local = offs_kh >> 4

    for k0 in range(0, K, BLOCK_K):
        xe = tl.load(X_ptr + src_rows[:, None].to(tl.int64) * stride_xm + (k0 + offs_k_even[None, :]), mask=mask_m[:, None], other=0.0)
        xo = tl.load(X_ptr + src_rows[:, None].to(tl.int64) * stride_xm + (k0 + offs_k_odd[None, :]), mask=mask_m[:, None], other=0.0)

        pk = tl.load(Wp_ptr + wp_exp_off + offs_n[:, None].to(tl.int64) * K_half + (k0 // 2 + offs_kh[None, :]), mask=mask_n[:, None], other=0)
        sc_u8 = tl.load(Ws_ptr + ws_exp_off + offs_n[:, None].to(tl.int64) * K_blks + (k0 // 32 + blk_local[None, :]), mask=mask_n[:, None], other=127)
        sc = (sc_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)

        we = (_e2m1_decode(pk & 15) * sc).to(tl.float16)
        wo = (_e2m1_decode((pk >> 4) & 15) * sc).to(tl.float16)

        acc = tl.dot(xe, tl.trans(we), acc=acc)
        acc = tl.dot(xo, tl.trans(wo), acc=acc)

    if FUSE_RELU2:
        r = tl.maximum(acc, 0.0)
        z = tl.minimum(r * 0.0625, 10.0)
        e2z = tl.exp(2.0 * z)
        r = 16.0 * (e2z - 1.0) / (e2z + 1.0)
        r = (r * r).to(tl.float16)
        tl.store(Y_half_ptr + (m_start + offs_m[:, None]).to(tl.int64) * stride_ym + offs_n[None, :], r, mask=mask_m[:, None] & mask_n[None, :])
    else:
        w = tl.load(tok_w_ptr + m_start + offs_m, mask=mask_m, other=0.0)
        val = acc * w[:, None]
        tl.atomic_add(Y_out_f32_ptr + tok_ids[:, None].to(tl.int64) * N_out + offs_n[None, :], val, mask=mask_m[:, None] & mask_n[None, :])


@torch.no_grad()
def run_mxfp4_moe_zero_sync(
    lat: torch.Tensor,          # [N, 768] fp16
    top_i: torch.Tensor,        # [N, k_exp] int64/int32
    top_w: torch.Tensor,        # [N, k_exp] fp32
    W1_p: torch.Tensor,
    W1_s: torch.Tensor,
    W2_p: torch.Tensor,
    W2_s: torch.Tensor,
    n_experts: int = 512,
    scratch: dict | None = None,
) -> torch.Tensor:
    N, k_exp = top_i.shape
    M_total = N * k_exp
    device = lat.device
    bm = 16 if N <= 128 else 32
    bn = 64
    max_m_tiles = min(M_total, n_experts + (M_total // bm))

    if scratch is not None and scratch.get("key") == (N, k_exp, bm):
        flat_tok = scratch["flat_tok"]
        m_tile_meta = scratch["m_tile_meta"]
        num_m_tiles = scratch["num_m_tiles"]
        Y_mid = scratch["Y_mid"]
        Y_out = scratch["Y_out"]
        Y_out.zero_()
    else:
        flat_tok = torch.arange(N, device=device, dtype=torch.int32).repeat_interleave(k_exp)
        m_tile_meta = torch.empty((max_m_tiles, 3), dtype=torch.int32, device=device)
        num_m_tiles = torch.empty((1,), dtype=torch.int32, device=device)
        Y_mid = torch.empty((M_total, 4096), dtype=torch.float16, device=device)
        Y_out = torch.zeros((N, 768), dtype=torch.float32, device=device)
        if scratch is not None:
            scratch.update(key=(N, k_exp, bm), flat_tok=flat_tok, m_tile_meta=m_tile_meta,
                           num_m_tiles=num_m_tiles, Y_mid=Y_mid, Y_out=Y_out)

    flat_e = top_i.reshape(-1)
    flat_w = top_w.reshape(-1).float()
    order = torch.argsort(flat_e)
    se = flat_e[order]
    st = flat_tok[order].contiguous()
    sw = flat_w[order].contiguous()

    # 1-CTA zero-sync planner (works identically inside CUDAGraph / HIPGraph!)
    triton_plan_moe_tiles_kernel[(1,)](
        se, m_tile_meta, num_m_tiles,
        M_total=M_total, N_EXPERTS=n_experts, BLOCK_M=bm, num_warps=1,
    )

    agnos_triton_mxfp4_grouped_2d_kernel[(max_m_tiles, 4096 // bn)](
        lat, st, sw, W1_p, W1_s, m_tile_meta, num_m_tiles, Y_mid, Y_out,
        K=768, N_out=4096, stride_xm=768, stride_ym=4096,
        FUSE_RELU2=True, USE_INDEX_X=True, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=64,
        num_warps=4, num_stages=2,
    )
    agnos_triton_mxfp4_grouped_2d_kernel[(max_m_tiles, 768 // bn)](
        Y_mid, st, sw, W2_p, W2_s, m_tile_meta, num_m_tiles, Y_mid, Y_out,
        K=4096, N_out=768, stride_xm=4096, stride_ym=768,
        FUSE_RELU2=False, USE_INDEX_X=False, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=64,
        num_warps=4, num_stages=2,
    )
    return Y_out
