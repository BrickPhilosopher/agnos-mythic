# agnos/kernels/triton_w4_dense.py
# ROCm 7.2 / Triton 3.6 W4A16 (Asymmetric INT4-G64/128) + 16:1 GQA Decode Attention (gfx1100)

from typing import Optional
import torch
import triton
import triton.language as tl


@triton.jit
def _w4a16_gemv_m1_kernel(
    x_ptr,
    qw_ptr,
    scales_ptr,
    zeros_ptr,
    out_ptr,
    K,
    N,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_sk = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    num_groups = K // GROUP_SIZE
    groups_per_split = tl.cdiv(num_groups, SPLIT_K)
    g_start = pid_sk * groups_per_split
    g_end = tl.minimum(g_start + groups_per_split, num_groups)

    PACKS_PER_GROUP: tl.constexpr = GROUP_SIZE // 8
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for g in range(g_start, g_end):
        s = tl.load(scales_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        z = tl.load(zeros_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        base_pack = g * PACKS_PER_GROUP
        for p in range(PACKS_PER_GROUP):
            kp = base_pack + p
            qw = tl.load(qw_ptr + kp * N + offs_n, mask=mask_n, other=0).to(tl.uint32)
            k0 = kp * 8
            for b in tl.static_range(8):
                xv = tl.load(x_ptr + k0 + b).to(tl.float32)
                q = ((qw >> (b * 4)) & 0xF).to(tl.float32)
                acc += xv * (q * s + z)

    if SPLIT_K == 1:
        tl.store(out_ptr + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)
    else:
        tl.store(out_ptr + pid_sk * N + offs_n, acc, mask=mask_n)


@triton.jit
def _w4a16_gemv_batched_kernel(
    x_ptr,
    qw_ptr,
    scales_ptr,
    zeros_ptr,
    out_ptr,
    M,
    K,
    N,
    stride_xm,
    stride_om,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_sk = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    num_groups = K // GROUP_SIZE
    groups_per_split = tl.cdiv(num_groups, SPLIT_K)
    g_start = pid_sk * groups_per_split
    g_end = tl.minimum(g_start + groups_per_split, num_groups)

    PACKS_PER_GROUP: tl.constexpr = GROUP_SIZE // 8
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for g in range(g_start, g_end):
        s = tl.load(scales_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        z = tl.load(zeros_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        base_pack = g * PACKS_PER_GROUP
        for p in range(PACKS_PER_GROUP):
            kp = base_pack + p
            qw = tl.load(qw_ptr + kp * N + offs_n, mask=mask_n, other=0).to(tl.uint32)
            k0 = kp * 8
            for b in tl.static_range(8):
                xv = tl.load(
                    x_ptr + offs_m * stride_xm + (k0 + b), mask=mask_m, other=0.0
                ).to(tl.float32)
                w = ((qw >> (b * 4)) & 0xF).to(tl.float32) * s + z
                acc += xv[:, None] * w[None, :]

    out_mask = mask_m[:, None] & mask_n[None, :]
    if SPLIT_K == 1:
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=out_mask,
        )
    else:
        tl.store(
            out_ptr + pid_sk * (M * N) + offs_m[:, None] * N + offs_n[None, :],
            acc,
            mask=out_mask,
        )


@triton.jit
def _w4a16_gemm_prefill_kernel(
    x_ptr,
    qw_ptr,
    scales_ptr,
    zeros_ptr,
    out_ptr,
    M,
    K,
    N,
    stride_xm,
    stride_om,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    k_pack_off = offs_k // 8
    k_shift = ((offs_k & 7) * 4).to(tl.uint32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_base in range(0, K, BLOCK_K):
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + (k_base + offs_k)[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        g = k_base // GROUP_SIZE
        s = tl.load(scales_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        z = tl.load(zeros_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)

        kp = (k_base // 8) + k_pack_off
        qw = tl.load(
            qw_ptr + kp[:, None] * N + offs_n[None, :],
            mask=mask_n[None, :],
            other=0,
        ).to(tl.uint32)
        w_tile = (
            ((qw >> k_shift[:, None]) & 0xF).to(tl.float32) * s[None, :] + z[None, :]
        ).to(x_tile.dtype)
        acc = tl.dot(x_tile, w_tile, acc)

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def w4_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    """
    Fused W4A16 linear: y = x @ dequant(qweight, scales, zeros)
    x:       [..., K] (bfloat16 or float16)
    qweight: [K // 8, N] int32 (8 nibbles packed along K, contiguous along N)
    scales:  [K // group_size, N] float16
    zeros:   [K // group_size, N] float16
    """
    orig_shape = x.shape
    K = orig_shape[-1]
    N = qweight.shape[1]
    x_2d = x.reshape(-1, K)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]

    if M == 1:
        # Tuned for RDNA3 (gfx1100) wave32 coalesced 1024B/row loads + full CU occupancy
        BLOCK_N = 256 if (N >= 1024 and (N % 64) == 0) else 64
        split_k = 4 if (K >= 4096 and N >= 16384) else (8 if K >= 4096 else 1)
        grid = (triton.cdiv(N, BLOCK_N), split_k)
        if split_k == 1:
            out = torch.empty((1, N), dtype=x.dtype, device=x.device)
            _w4a16_gemv_m1_kernel[grid](
                x_2d, qweight, scales, zeros, out,
                K, N,
                GROUP_SIZE=group_size, BLOCK_N=BLOCK_N, SPLIT_K=1,
                num_warps=4,
            )
        else:
            partial = torch.empty((split_k, N), dtype=torch.float32, device=x.device)
            _w4a16_gemv_m1_kernel[grid](
                x_2d, qweight, scales, zeros, partial,
                K, N,
                GROUP_SIZE=group_size, BLOCK_N=BLOCK_N, SPLIT_K=split_k,
                num_warps=4,
            )
            out = partial.sum(dim=0, keepdim=True).to(x.dtype)
    elif M <= 32:
        BLOCK_M = 16 if M <= 16 else 32
        BLOCK_N = 64
        split_k = 2 if (M <= 16 and N <= 8192 and K >= 4096) else 1
        grid = (triton.cdiv(N, BLOCK_N), split_k)
        if split_k == 1:
            out = torch.empty((M, N), dtype=x.dtype, device=x.device)
            _w4a16_gemv_batched_kernel[grid](
                x_2d, qweight, scales, zeros, out,
                M, K, N, x_2d.stride(0), out.stride(0),
                GROUP_SIZE=group_size, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, SPLIT_K=1,
                num_warps=4,
            )
        else:
            partial = torch.empty((split_k, M, N), dtype=torch.float32, device=x.device)
            _w4a16_gemv_batched_kernel[grid](
                x_2d, qweight, scales, zeros, partial,
                M, K, N, x_2d.stride(0), N,
                GROUP_SIZE=group_size, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, SPLIT_K=split_k,
                num_warps=4,
            )
            out = partial.sum(dim=0).to(x.dtype)
    else:
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 64
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _w4a16_gemm_prefill_kernel[grid](
            x_2d, qweight, scales, zeros, out,
            M, K, N, x_2d.stride(0), out.stride(0),
            GROUP_SIZE=group_size,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4, num_stages=2,
        )

    return out.reshape(*orig_shape[:-1], N)


@triton.jit
def _gqa_decode_attn_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_cur_ptr,
    v_cur_ptr,
    pos_ptr,
    out_ptr,
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_ks,
    stride_kcb, stride_kch,
    stride_ob, stride_oh,
    scale,
    S_CAP: tl.constexpr,
    G: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    READ_ONLY: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_kv = tl.program_id(1)

    offs_g = tl.arange(0, G)
    offs_d = tl.arange(0, HEAD_DIM)

    q_head_idx = pid_kv * G + offs_g
    q = tl.load(
        q_ptr + pid_b * stride_qb + q_head_idx[:, None] * stride_qh + offs_d[None, :]
    )  # [G, HEAD_DIM]

    pos = tl.load(pos_ptr + pid_b).to(tl.int32)
    if READ_ONLY:
        limit = tl.minimum(pos, S_CAP)
        evict_slot = tl.where(pos >= S_CAP, pos & (S_CAP - 1), -1)
    else:
        limit = tl.minimum(pos + 1, S_CAP)
        evict_slot = -1

    k_base = k_cache_ptr + pid_b * stride_kb + pid_kv * stride_kh
    v_base = v_cache_ptr + pid_b * stride_kb + pid_kv * stride_kh

    m_i = tl.full((G,), -1e30, dtype=tl.float32)
    l_i = tl.zeros((G,), dtype=tl.float32)
    acc = tl.zeros((G, HEAD_DIM), dtype=tl.float32)

    for s_start in range(0, limit, BLOCK_S):
        offs_s = s_start + tl.arange(0, BLOCK_S)
        mask_s = (offs_s < limit) & (offs_s != evict_slot)

        k = tl.load(
            k_base + offs_s[:, None] * stride_ks + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        )
        v = tl.load(
            v_base + offs_s[:, None] * stride_ks + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(k)) * scale
        scores = tl.where(mask_s[None, :], scores, -1e30)

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(mask_s[None, :], tl.exp(scores - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    if READ_ONLY:
        k_cur = tl.load(k_cur_ptr + pid_b * stride_kcb + pid_kv * stride_kch + offs_d)
        v_cur = tl.load(v_cur_ptr + pid_b * stride_kcb + pid_kv * stride_kch + offs_d)
        s_cur = tl.sum(q.to(tl.float32) * k_cur[None, :].to(tl.float32), axis=1) * scale
        m_new = tl.maximum(m_i, s_cur)
        alpha = tl.exp(m_i - m_new)
        p_cur = tl.exp(s_cur - m_new)
        l_i = l_i * alpha + p_cur
        acc = acc * alpha[:, None] + p_cur[:, None] * v_cur[None, :].to(tl.float32)

    out = (acc / l_i[:, None]).to(q.dtype)
    tl.store(
        out_ptr + pid_b * stride_ob + q_head_idx[:, None] * stride_oh + offs_d[None, :],
        out,
    )


def gqa_decode_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos_buf: torch.Tensor,
    scale: float,
    k_cur: Optional[torch.Tensor] = None,
    v_cur: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Fused 16:1 GQA decode attention (HIPGraph-safe, zero KV expansion).
    q:       [B, 32, 128]
    k_cache: [B, 2, S_cap, 128] (S_cap=2048 for sliding ring, max_seq_len for NoPE)
    v_cache: [B, 2, S_cap, 128]
    pos_buf: [B] int32 logical token position
    If k_cur/v_cur are supplied, runs strictly READ-ONLY (for plasma laps).
    """
    B, H_q, D = q.shape
    H_kv = k_cache.shape[1]
    S_cap = k_cache.shape[2]
    G = H_q // H_kv
    out = torch.empty_like(q)
    read_only = k_cur is not None

    kc = k_cur if read_only else k_cache
    vc = v_cur if read_only else v_cache

    _gqa_decode_attn_kernel[(B, H_kv)](
        q, k_cache, v_cache, kc, vc, pos_buf, out,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        kc.stride(0), kc.stride(1),
        out.stride(0), out.stride(1),
        scale,
        S_CAP=S_cap, G=G, HEAD_DIM=D, BLOCK_S=64, READ_ONLY=read_only,
        num_warps=4,
    )
    return out
