"""agnos/kernels/triton_fp8_moe.py — Hardware-Agnostic Zero-Sync Static-Grid Triton 3.6 Grouped FP8 MoE Kernel!
Reads official Qwen4-35B-A3B-FP8 safetensors directly (FP8 E4M3 weights + 128x128 block weight_scale_inv),
dequantizes FP8 -> FP16 in registers on AMD RDNA 3.5 / CDNA WMMA and NVIDIA Tensor Cores (zero vendor intrinsics!),
with fused SwiGLU (silu(gate) * up) and 2 GPU launches for all 256 experts (HIPGraph / CUDAGraph safe!).
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from agnos.kernels.triton_mxfp4_moe_v3 import triton_plan_moe_tiles_kernel


@triton.jit
def _fp8_grouped_gate_up_swiglu_kernel(
    X_ptr, tok_ids_ptr,
    Wg_ptr, Sg_ptr, Wu_ptr, Su_ptr,
    m_tile_meta_ptr, num_m_tiles_ptr,
    Y_mid_ptr,
    K: tl.constexpr,          # 2048
    N_out: tl.constexpr,      # 512
    BS: tl.constexpr,         # 128 (FP8 block scale size)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    mt_idx = tl.program_id(0)
    nb_idx = tl.program_id(1)
    n_active = tl.load(num_m_tiles_ptr)
    if mt_idx >= n_active:
        return

    exp_id = tl.load(m_tile_meta_ptr + mt_idx * 3 + 0)
    m_start = tl.load(m_tile_meta_ptr + mt_idx * 3 + 1)
    m_cnt = tl.load(m_tile_meta_ptr + mt_idx * 3 + 2)

    n_start = nb_idx * BLOCK_N
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = n_start + tl.arange(0, BLOCK_N)
    mask_m = offs_m < m_cnt
    mask_n = offs_n < N_out

    tok_ids = tl.load(tok_ids_ptr + m_start + offs_m, mask=mask_m, other=0)

    K_blks: tl.constexpr = K // BS
    N_blks: tl.constexpr = N_out // BS
    w_exp_off = exp_id.to(tl.int64) * N_out * K
    s_exp_off = exp_id.to(tl.int64) * N_blks * K_blks
    sn_idx = offs_n // BS

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_K)

    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        sk_idx = k0 // BS
        x = tl.load(X_ptr + tok_ids[:, None].to(tl.int64) * K + k_idx[None, :], mask=mask_m[:, None], other=0.0)

        wg_raw = tl.load(Wg_ptr + w_exp_off + offs_n[:, None].to(tl.int64) * K + k_idx[None, :], mask=mask_n[:, None], other=0.0)
        wu_raw = tl.load(Wu_ptr + w_exp_off + offs_n[:, None].to(tl.int64) * K + k_idx[None, :], mask=mask_n[:, None], other=0.0)
        sg = tl.load(Sg_ptr + s_exp_off + sn_idx[:, None].to(tl.int64) * K_blks + sk_idx, mask=mask_n[:, None], other=1.0).to(tl.float32)
        su = tl.load(Su_ptr + s_exp_off + sn_idx[:, None].to(tl.int64) * K_blks + sk_idx, mask=mask_n[:, None], other=1.0).to(tl.float32)

        wg = (wg_raw.to(tl.float32) * sg).to(tl.float16)
        wu = (wu_raw.to(tl.float32) * su).to(tl.float16)
        acc_g = tl.dot(x, tl.trans(wg), acc=acc_g)
        acc_u = tl.dot(x, tl.trans(wu), acc=acc_u)

    # Fused SwiGLU: silu(gate) * up
    silu_g = acc_g * tl.sigmoid(acc_g)
    y = (silu_g * acc_u).to(tl.float16)
    tl.store(Y_mid_ptr + (m_start + offs_m[:, None]).to(tl.int64) * N_out + offs_n[None, :], y, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _fp8_grouped_down_scatter_kernel(
    Y_mid_ptr, tok_ids_ptr, tok_w_ptr,
    Wd_ptr, Sd_ptr,
    m_tile_meta_ptr, num_m_tiles_ptr,
    Y_out_f32_ptr,
    K: tl.constexpr,          # 512
    N_out: tl.constexpr,      # 2048
    BS: tl.constexpr,         # 128
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    mt_idx = tl.program_id(0)
    nb_idx = tl.program_id(1)
    n_active = tl.load(num_m_tiles_ptr)
    if mt_idx >= n_active:
        return

    exp_id = tl.load(m_tile_meta_ptr + mt_idx * 3 + 0)
    m_start = tl.load(m_tile_meta_ptr + mt_idx * 3 + 1)
    m_cnt = tl.load(m_tile_meta_ptr + mt_idx * 3 + 2)

    n_start = nb_idx * BLOCK_N
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = n_start + tl.arange(0, BLOCK_N)
    mask_m = offs_m < m_cnt
    mask_n = offs_n < N_out

    tok_ids = tl.load(tok_ids_ptr + m_start + offs_m, mask=mask_m, other=0)

    K_blks: tl.constexpr = K // BS
    N_blks: tl.constexpr = N_out // BS
    w_exp_off = exp_id.to(tl.int64) * N_out * K
    s_exp_off = exp_id.to(tl.int64) * N_blks * K_blks
    sn_idx = offs_n // BS

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_K)

    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        sk_idx = k0 // BS
        x = tl.load(Y_mid_ptr + (m_start + offs_m[:, None]).to(tl.int64) * K + k_idx[None, :], mask=mask_m[:, None], other=0.0)
        wd_raw = tl.load(Wd_ptr + w_exp_off + offs_n[:, None].to(tl.int64) * K + k_idx[None, :], mask=mask_n[:, None], other=0.0)
        sd = tl.load(Sd_ptr + s_exp_off + sn_idx[:, None].to(tl.int64) * K_blks + sk_idx, mask=mask_n[:, None], other=1.0).to(tl.float32)
        wd = (wd_raw.to(tl.float32) * sd).to(tl.float16)
        acc = tl.dot(x, tl.trans(wd), acc=acc)

    w = tl.load(tok_w_ptr + m_start + offs_m, mask=mask_m, other=0.0)
    val = acc * w[:, None]
    tl.atomic_add(Y_out_f32_ptr + tok_ids[:, None].to(tl.int64) * N_out + offs_n[None, :], val, mask=mask_m[:, None] & mask_n[None, :])


@torch.no_grad()
def run_fp8_moe_zero_sync(
    x: torch.Tensor,          # [N, 2048] fp16
    top_i: torch.Tensor,      # [N, 8] int64
    top_w: torch.Tensor,      # [N, 8] fp32
    Wg: torch.Tensor, Sg: torch.Tensor,
    Wu: torch.Tensor, Su: torch.Tensor,
    Wd: torch.Tensor, Sd: torch.Tensor,
    n_experts: int = 256,
    scratch: dict | None = None,
) -> torch.Tensor:
    N, D = x.shape
    k_exp = top_i.shape[1]
    M_total = N * k_exp
    device = x.device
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
        Y_mid = torch.empty((M_total, 512), dtype=torch.float16, device=device)
        Y_out = torch.zeros((N, D), dtype=torch.float32, device=device)
        if scratch is not None:
            scratch.update(key=(N, k_exp, bm), flat_tok=flat_tok, m_tile_meta=m_tile_meta,
                           num_m_tiles=num_m_tiles, Y_mid=Y_mid, Y_out=Y_out)

    flat_e = top_i.reshape(-1)
    flat_w = top_w.reshape(-1).float()
    order = torch.argsort(flat_e)
    se = flat_e[order]
    st = flat_tok[order].contiguous()
    sw = flat_w[order].contiguous()

    triton_plan_moe_tiles_kernel[(1,)](
        se, m_tile_meta, num_m_tiles,
        M_total=M_total, N_EXPERTS=n_experts, BLOCK_M=bm, num_warps=1,
    )
    _fp8_grouped_gate_up_swiglu_kernel[(max_m_tiles, 512 // bn)](
        x, st, Wg, Sg, Wu, Su, m_tile_meta, num_m_tiles, Y_mid,
        K=2048, N_out=512, BS=128, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=64,
        num_warps=4, num_stages=2,
    )
    _fp8_grouped_down_scatter_kernel[(max_m_tiles, 2048 // bn)](
        Y_mid, st, sw, Wd, Sd, m_tile_meta, num_m_tiles, Y_out,
        K=512, N_out=2048, BS=128, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=64,
        num_warps=4, num_stages=2,
    )
    return Y_out.half()


if __name__ == "__main__":
    import json, time
    import torch.nn.functional as F
    from safetensors import safe_open

    root = os.environ.get("AGNOS_QWEN4_DIR", "./models/Qwen4-35B-A3B-FP8")
    idx = json.loads(open(f"{root}/model.safetensors.index.json").read())["weight_map"]
    by_s = {}
    for e in range(256):
        for nm in ("gate_proj.weight", "gate_proj.weight_scale_inv", "up_proj.weight", "up_proj.weight_scale_inv", "down_proj.weight", "down_proj.weight_scale_inv"):
            k = f"model.language_model.layers.0.mlp.experts.{e}.{nm}"
            by_s.setdefault(idx[k], []).append((e, nm, k))
    ten = {}
    for sh, specs in by_s.items():
        with safe_open(f"{root}/{sh}", framework="pt", device="cuda") as f:
            for e, nm, k in specs:
                ten[(e, nm)] = f.get_tensor(k)
    Wg = torch.stack([ten[(e, "gate_proj.weight")] for e in range(256)]).contiguous()
    Sg = torch.stack([ten[(e, "gate_proj.weight_scale_inv")] for e in range(256)]).contiguous()
    Wu = torch.stack([ten[(e, "up_proj.weight")] for e in range(256)]).contiguous()
    Su = torch.stack([ten[(e, "up_proj.weight_scale_inv")] for e in range(256)]).contiguous()
    Wd = torch.stack([ten[(e, "down_proj.weight")] for e in range(256)]).contiguous()
    Sd = torch.stack([ten[(e, "down_proj.weight_scale_inv")] for e in range(256)]).contiguous()
    print(f"LOADED 256 REAL QWEN4 LAYER-0 FP8 EXPERTS: Wg={tuple(Wg.shape)} {Wg.dtype} Sg={tuple(Sg.shape)}", flush=True)

    torch.manual_seed(0)
    sc = {}
    for N in (1, 16, 64, 256):
        x = torch.randn(N, 2048, device="cuda", dtype=torch.float16) * 0.2
        top_i = torch.randint(0, 256, (N, 8), device="cuda", dtype=torch.int64)
        top_w = torch.full((N, 8), 0.125, device="cuda", dtype=torch.float32)
        for _ in range(3):
            y = run_fp8_moe_zero_sync(x, top_i, top_w, Wg, Sg, Wu, Su, Wd, Sd, 256, sc)
        torch.cuda.synchronize()
        iters = 30 if N <= 64 else 15
        t0 = time.perf_counter()
        for _ in range(iters):
            y = run_fp8_moe_zero_sync(x, top_i, top_w, Wg, Sg, Wu, Su, Wd, Sd, 256, sc)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / iters * 1000
        kt_1L = N / (ms / 1000) / 1000
        est_40L = kt_1L / 40.0
        print(f"[QWEN4-FP8-MOE] N={N:3d} | {ms:6.3f} ms/layer | 1L={kt_1L:6.2f} ktok/s | est_40L={est_40L:6.3f} ktok/s ({est_40L*1000:6.1f} tok/s)", flush=True)
