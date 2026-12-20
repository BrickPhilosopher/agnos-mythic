"""agnos/kernels/triton_gdp_step.py — Hardware-Agnostic Fused Triton 3.6 GDP (Gated DeltaNet r=3) + Conv1d Kernels!
Pins the [dv=64, dq=128] recurrent state S in GPU registers for all r=3 Householder updates + query readout +
silu gate + per-head RMSNorm(dv=64) + o_norm: 38 PyTorch launches -> 1 GPU launch, 12x S traffic -> 2x!
Works identically on AMD ROCm (RDNA 3.5) and NVIDIA CUDA.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def triton_conv1d_k4_step_silu_kernel(
    cur_ptr,      # [B, C] fp16
    prev_ptr,     # [B, C, 3] fp16 (updated in-place!)
    w_ptr,        # [C, 4] fp16
    out_ptr,      # [B, C] fp16
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    cb = tl.program_id(1)
    offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < C

    base_bc = b * C + offs
    p_base = base_bc * 3
    w_base = offs * 4

    p0 = tl.load(prev_ptr + p_base + 0, mask=mask, other=0.0).to(tl.float32)
    p1 = tl.load(prev_ptr + p_base + 1, mask=mask, other=0.0).to(tl.float32)
    p2 = tl.load(prev_ptr + p_base + 2, mask=mask, other=0.0).to(tl.float32)
    x0 = tl.load(cur_ptr + base_bc, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(w_ptr + w_base + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + w_base + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + w_base + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + w_base + 3, mask=mask, other=0.0).to(tl.float32)

    acc = p0 * w0 + p1 * w1 + p2 * w2 + x0 * w3
    y = acc * tl.sigmoid(acc)
    tl.store(out_ptr + base_bc, y.to(tl.float16), mask=mask)
    tl.store(prev_ptr + p_base + 0, p1.to(tl.float16), mask=mask)
    tl.store(prev_ptr + p_base + 1, p2.to(tl.float16), mask=mask)
    tl.store(prev_ptr + p_base + 2, x0.to(tl.float16), mask=mask)


@triton.jit
def triton_gdp_r3_fused_kernel(
    q_ptr,        # [B, T, H, 128] fp16 (post-conv+silu)
    k_ptr,        # [B, T, H, 3, 128] fp16 (post-conv+silu)
    v_ptr,        # [B, T, H, 3, 64] fp16 (post-conv+silu)
    beta_ptr,     # [B, T, H, 3] fp16 (pre-sigmoid)
    decay_ptr,    # [B, T, H] fp16 (pre-softplus)
    gate_ptr,     # [B, T, H, 64] fp16 (pre-silu)
    dt_bias_ptr,  # [H] fp32
    a_neg_ptr,    # [H] fp32
    o_norm_ptr,   # [H, 64] fp16
    S_ptr,        # [B, H, 64, 128] fp32 (updated in-place!)
    out_ptr,      # [B, T, H, 64] fp16
    T,
    eps: tl.constexpr,
    H: tl.constexpr,
    DV: tl.constexpr,
    DQ: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)

    offs_v = tl.arange(0, DV)
    offs_d = tl.arange(0, DQ)

    s_base = (b * H + h) * DV * DQ
    S = tl.load(S_ptr + s_base + offs_v[:, None] * DQ + offs_d[None, :])  # [64, 128] fp32

    dt_b = tl.load(dt_bias_ptr + h)
    aneg = tl.load(a_neg_ptr + h)
    onw = tl.load(o_norm_ptr + h * DV + offs_v).to(tl.float16)
    scale_q = 0.08838834764831845  # 128 ** -0.5

    for t in range(T):
        bth = (b * T + t) * H + h
        dec_in = tl.load(decay_ptr + bth).to(tl.float32) + dt_b
        sp = tl.where(dec_in > 20.0, dec_in, tl.log(1.0 + tl.exp(dec_in)))
        decay = tl.exp(sp * aneg)
        S = S * decay

        for u in range(3):
            bthu = bth * 3 + u
            ku_raw = tl.load(k_ptr + bthu * DQ + offs_d).to(tl.float32)
            ku = ku_raw * tl.rsqrt(tl.maximum(tl.sum(ku_raw * ku_raw, axis=0), 1e-12))
            vu = tl.load(v_ptr + bthu * DV + offs_v).to(tl.float32)
            bu = tl.sigmoid(tl.load(beta_ptr + bthu).to(tl.float32))
            pred = tl.sum(S * ku[None, :], axis=1)
            delta = bu * (vu - pred)
            S = S + delta[:, None] * ku[None, :]

        q_raw = tl.load(q_ptr + bth * DQ + offs_d).to(tl.float32)
        q_vec = q_raw * tl.rsqrt(tl.maximum(tl.sum(q_raw * q_raw, axis=0), 1e-12))
        o = tl.sum(S * q_vec[None, :], axis=1) * scale_q

        g_raw = tl.load(gate_ptr + bth * DV + offs_v).to(tl.float32)
        gated = o * (g_raw * tl.sigmoid(g_raw))
        rms_inv = tl.rsqrt(tl.sum(gated * gated, axis=0) * (1.0 / 64.0) + eps)
        y = (gated * rms_inv).to(tl.float16) * onw
        tl.store(out_ptr + bth * DV + offs_v, y)

    tl.store(S_ptr + s_base + offs_v[:, None] * DQ + offs_d[None, :], S)


def gdp_r3_fused(
    q: torch.Tensor,         # [B, T, 24, 128] fp16
    k: torch.Tensor,         # [B, T, 24, 3, 128] fp16
    v: torch.Tensor,         # [B, T, 24, 3, 64] fp16
    beta_raw: torch.Tensor,  # [B, T, 24, 3] fp16
    decay_raw: torch.Tensor, # [B, T, 24] fp16
    gate_raw: torch.Tensor,  # [B, T, 24, 64] fp16
    dt_bias: torch.Tensor,   # [24] fp32
    a_neg: torch.Tensor,     # [24] fp32
    o_norm_w: torch.Tensor,  # [1536] fp16
    S: torch.Tensor,         # [B, 24, 64, 128] fp32 (in-place!)
    eps: float = 1e-5,
) -> torch.Tensor:
    B, T, H, _ = q.shape
    out = torch.empty((B, T, H, 64), dtype=torch.float16, device=q.device)
    triton_gdp_r3_fused_kernel[(B, H)](
        q.contiguous(), k.contiguous(), v.contiguous(),
        beta_raw.contiguous(), decay_raw.contiguous(), gate_raw.contiguous(),
        dt_bias, a_neg, o_norm_w, S, out,
        T=T, eps=eps, H=24, DV=64, DQ=128,
        num_warps=4,
    )
    return out.view(B, T, H * 64)


def conv1d_k4_step_silu(cur: torch.Tensor, prev: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # cur: [B, C] fp16, prev: [B, C, 3] fp16 (in-place), w: [C, 4] fp16 -> [B, C] fp16
    B, C = cur.shape
    out = torch.empty_like(cur)
    triton_conv1d_k4_step_silu_kernel[(B, triton.cdiv(C, 256))](
        cur.contiguous(), prev, w, out, C=C, BLOCK_C=256, num_warps=4,
    )
    return out


if __name__ == '__main__':
    import time, torch.nn.functional as F
    torch.manual_seed(0)
    B, T, H, dq, dv, r = 16, 1, 24, 128, 64, 3
    q = torch.randn(B, T, H, dq, device='cuda', dtype=torch.float16)
    k = torch.randn(B, T, H, r, dq, device='cuda', dtype=torch.float16)
    v = torch.randn(B, T, H, r, dv, device='cuda', dtype=torch.float16)
    beta_raw = torch.randn(B, T, H, r, device='cuda', dtype=torch.float16)
    decay_raw = torch.randn(B, T, H, device='cuda', dtype=torch.float16)
    gate_raw = torch.randn(B, T, H, dv, device='cuda', dtype=torch.float16)
    dt_bias = torch.randn(H, device='cuda', dtype=torch.float32)
    a_neg = -torch.exp(torch.randn(H, device='cuda', dtype=torch.float32) * 0.2)
    o_norm_w = torch.randn(H * dv, device='cuda', dtype=torch.float16)
    S0 = torch.randn(B, H, dv, dq, device='cuda', dtype=torch.float32) * 0.1

    # Reference
    S_ref = S0.clone()
    qf = F.normalize(q.float(), dim=-1, eps=1e-6)
    kf = F.normalize(k.float(), dim=-1, eps=1e-6)
    vf = v.float()
    bf = torch.sigmoid(beta_raw.float())
    gf = F.softplus(decay_raw.float() + dt_bias) * a_neg
    S_ref = S_ref * torch.exp(gf[:, 0]).view(B, H, 1, 1)
    for u in range(3):
        pred = torch.einsum('bhvd,bhd->bhv', S_ref, kf[:, 0, :, u, :])
        S_ref = S_ref + torch.einsum('bhv,bhd->bhvd', bf[:, 0, :, u].view(B, H, 1) * (vf[:, 0, :, u, :] - pred), kf[:, 0, :, u, :])
    out_r = torch.einsum('bhvd,bhd->bhv', S_ref, qf[:, 0]) * (dq ** -0.5)
    gated = out_r * F.silu(gate_raw[:, 0].float())
    inv = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    y_ref = (gated * inv).reshape(B, 1, H * dv).half() * o_norm_w

    S_tri = S0.clone()
    y_tri = gdp_r3_fused(q, k, v, beta_raw, decay_raw, gate_raw, dt_bias, a_neg, o_norm_w, S_tri)
    err_y = (y_tri.float() - y_ref.float()).abs().max().item()
    err_S = (S_tri - S_ref).abs().max().item()
    print(f'[TRITON-GDP] EXACTNESS B={B} T={T}: max_err_y={err_y:.6f} max_err_S={err_S:.6f}', flush=True)

    # Bench fused vs PyTorch ref for B=1 and B=16
    for Bb in (1, 16):
        qq = q[:Bb].contiguous(); kk = k[:Bb].contiguous(); vv = v[:Bb].contiguous()
        bb = beta_raw[:Bb].contiguous(); dd = decay_raw[:Bb].contiguous(); gg = gate_raw[:Bb].contiguous()
        SS = S0[:Bb].clone()
        _ = gdp_r3_fused(qq, kk, vv, bb, dd, gg, dt_bias, a_neg, o_norm_w, SS)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for _ in range(50):
            _ = gdp_r3_fused(qq, kk, vv, bb, dd, gg, dt_bias, a_neg, o_norm_w, SS)
        torch.cuda.synchronize()
        ms = (time.monotonic() - t0) * 1000.0 / 50.0
        print(f'[TRITON-GDP] B={Bb:2d} T=1: {ms:.4f} ms/layer -> 28 layers = {ms*28:.2f} ms!', flush=True)
