# agnos/kernels/triton_bf16_dense.py
# Tuned Strix Halo (gfx1151, 20 WGPs / 40 CUs, 32 MB MALL, 256-bit LPDDR5X-8000)
# BF16 dense GEMV + fused SwiGLU + fused CenteredRMSNorm kernels.
# Observed greedy parity: 448/448 test tokens (M=1 and M=K+1 use distinct BF16 reduction orders).

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bf16_gemv_rowmajor_kernel(
    x_ptr, w_ptr, out_ptr, K, N, stride_wn,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_sk = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    k_per_split = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
    k_start = pid_sk * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_k_base = tl.arange(0, BLOCK_K)
    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + offs_k_base
        mask_k = offs_k < K
        xv = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        wv = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    if SPLIT_K == 1:
        tl.store(out_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)
    else:
        tl.store(out_ptr + pid_sk * N + offs_n, acc, mask=mask_n)


@triton.jit
def _bf16_gemv_splitk_reduce_kernel(
    partial_ptr, out_ptr, N, SPLIT_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + sk * N + offs_n, mask=mask_n, other=0.0)
    tl.store(out_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _bf16_fused_gate_up_silu_m1_kernel(
    x_ptr, w_ptr, out_ptr, K, I_DIM, stride_wn,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < I_DIM
    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_k_base = tl.arange(0, BLOCK_K)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + offs_k_base
        mask_k = offs_k < K
        xv = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        wg = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        wu = tl.load(
            w_ptr + (offs_n + I_DIM)[:, None] * stride_wn + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc_g += tl.sum(wg * xv[None, :], axis=1)
        acc_u += tl.sum(wu * xv[None, :], axis=1)
    silu_g = acc_g * tl.sigmoid(acc_g)
    tl.store(out_ptr + offs_n, (silu_g * acc_u).to(tl.bfloat16), mask=mask_n)


class _HipBF16Mod:
    def __init__(self, so_path: Path):
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.launch_bf16_gemv_m1.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.launch_bf16_gemv_m1.restype = ctypes.c_int
        self.lib.launch_bf16_fused_gu_silu_m1.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.launch_bf16_fused_gu_silu_m1.restype = ctypes.c_int
        self.lib.launch_bf16_gemm_nt.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self.lib.launch_bf16_gemm_nt.restype = ctypes.c_int
        self.lib.launch_bf16_fused_gu_silu_nt.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self.lib.launch_bf16_fused_gu_silu_nt.restype = ctypes.c_int
        self.lib.launch_bf16_centered_rmsnorm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        self.lib.launch_bf16_centered_rmsnorm.restype = ctypes.c_int
        self.lib.launch_bf16_residual_add_centered_rmsnorm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        self.lib.launch_bf16_residual_add_centered_rmsnorm.restype = ctypes.c_int
        self.lib.launch_dflash2_select_path.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.launch_dflash2_select_path.restype = ctypes.c_int

    @staticmethod
    def _check_rc(rc: int, fn_name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{fn_name} failed with status {rc}")

    def hip_bf16_gemv_m1(self, x: torch.Tensor, w: torch.Tensor, waves: int = 8, r_rows: int = 2, use_nt: int = 1) -> torch.Tensor:
        N, K = w.shape
        out = torch.empty((1, N), dtype=torch.bfloat16, device=x.device)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.lib.launch_bf16_gemv_m1(
            w.data_ptr(), x.data_ptr(), out.data_ptr(),
            int(N), int(K), int(waves), int(r_rows), int(use_nt), int(stream),
        )
        self._check_rc(rc, "launch_bf16_gemv_m1")
        return out

    def hip_bf16_fused_gate_up_silu_m1(self, x: torch.Tensor, w: torch.Tensor, waves: int = 8, r_pair: int = 1, use_nt: int = 1) -> torch.Tensor:
        I_DIM = w.shape[0] // 2
        K = w.shape[1]
        out = torch.empty((1, I_DIM), dtype=torch.bfloat16, device=x.device)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.lib.launch_bf16_fused_gu_silu_m1(
            w.data_ptr(), x.data_ptr(), out.data_ptr(),
            int(I_DIM), int(K), int(waves), int(r_pair), int(use_nt), int(stream),
        )
        self._check_rc(rc, "launch_bf16_fused_gu_silu_m1")
        return out

    def hip_bf16_gemm_nt(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        M = x.numel() // w.shape[1]
        N, K = w.shape
        if M < 1 or M > 16:
            raise ValueError(f"launch_bf16_gemm_nt requires 1 <= M <= 16, got M={M}")
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.lib.launch_bf16_gemm_nt(
            w.data_ptr(), x.data_ptr(), out.data_ptr(),
            int(M), int(N), int(K), int(stream),
        )
        self._check_rc(rc, "launch_bf16_gemm_nt")
        return out

    def hip_bf16_fused_gate_up_silu_nt(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        I_DIM = w.shape[0] // 2
        K = w.shape[1]
        M = x.numel() // K
        if M not in (4, 8, 16):
            raise ValueError(f"launch_bf16_fused_gu_silu_nt requires M in (4, 8, 16), got M={M}")
        out = torch.empty((M, I_DIM), dtype=torch.bfloat16, device=x.device)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.lib.launch_bf16_fused_gu_silu_nt(
            w.data_ptr(), x.data_ptr(), out.data_ptr(),
            int(M), int(I_DIM), int(K), int(stream),
        )
        self._check_rc(rc, "launch_bf16_fused_gu_silu_nt")
        return out

    def hip_centered_rmsnorm(self, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        out = torch.empty_like(x)
        D = x.shape[-1]
        rows = x.numel() // D
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.lib.launch_bf16_centered_rmsnorm(
            x.data_ptr(), w.data_ptr(), out.data_ptr(),
            int(rows), int(D), float(eps), int(stream),
        )
        self._check_rc(rc, "launch_bf16_centered_rmsnorm")
        return out

    def hip_residual_add_centered_rmsnorm(self, res: torch.Tensor, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        out = torch.empty_like(res)
        D = x.shape[-1]
        rows = x.numel() // D
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = self.lib.launch_bf16_residual_add_centered_rmsnorm(
            res.data_ptr(), x.data_ptr(), w.data_ptr(), out.data_ptr(),
            int(rows), int(D), float(eps), int(stream),
        )
        self._check_rc(rc, "launch_bf16_residual_add_centered_rmsnorm")
        return out

    def dflash2_select_path(self, unary: torch.Tensor, cand: torch.Tensor, hp: torch.Tensor, pred_cb: torch.Tensor, succ_cb: torch.Tensor, anchor_tok: int) -> torch.Tensor:
        K, TOPK = cand.shape
        if TOPK <= 0 or TOPK > 32:
            raise ValueError(f"dflash2_select_path requires 1 <= TOPK <= 32, got TOPK={TOPK}")
        RANK = hp.shape[1]
        out_ids = torch.empty((K,), dtype=torch.int64, device=cand.device)
        stream = torch.cuda.current_stream(cand.device).cuda_stream
        rc = self.lib.launch_dflash2_select_path(
            unary.data_ptr(), cand.data_ptr(), hp.data_ptr(),
            pred_cb.data_ptr(), succ_cb.data_ptr(),
            int(anchor_tok), int(K), int(TOPK), int(RANK),
            out_ids.data_ptr(), int(stream),
        )
        self._check_rc(rc, "launch_dflash2_select_path")
        return out_ids


_HIP_MOD: Optional[_HipBF16Mod] = None
_HIP_TRIED = False


def get_hip_bf16_mod() -> Optional[_HipBF16Mod]:
    global _HIP_MOD, _HIP_TRIED
    if _HIP_TRIED:
        return _HIP_MOD
    _HIP_TRIED = True
    try:
        arch = torch.cuda.get_device_properties(0).gcnArchName
        if not arch.startswith("gfx1151"):
            return None
    except Exception:
        return None
    so_path = Path(__file__).resolve().parent / "libbf16_gemv_gfx1151.so"
    if not so_path.is_file():
        return None
    try:
        _HIP_MOD = _HipBF16Mod(so_path)
    except Exception as e:
        print(f"[triton_bf16_dense] HIP .so load skipped: {e}")
        _HIP_MOD = None
    return _HIP_MOD


# Verified gfx1151 winners (cold 48 MiB RO L3-flushed on AMD Strix Halo (gfx1151) vs hipBLASLt F.linear):
#   (N, K) -> (waves, r_rows, use_nt)
_FAST_DISPATCH_ENABLED = os.environ.get("AGNOS_BF16_FAST_GEMV", "1") == "1"
_WINNING_M1_SHAPES: Dict[Tuple[int, int], Tuple[int, int, int]] = {
    (19968, 6656): (8, 2, 1),   # 240.5 GB/s vs 204.7 (1.175x)
    (6656, 19968): (8, 2, 1),   # 233.6 GB/s vs 152.3 (1.534x)
    (8192, 6656):  (8, 2, 1),   # 234.3 GB/s vs 176.9 (1.324x)
    (6656, 4096):  (8, 2, 1),   # 230.8 GB/s vs 109.6 (2.106x)
    (512, 6656):   (2, 4, 0),   # 192.6 GB/s vs  38.2 (5.036x)
    (202048, 6656): (8, 2, 1),  # Glimmer 1.5 vocab lm_head: 239.6 GB/s vs 201.4 (1.189x)
    (39936, 6656): (8, 2, 1),   # stacked gate_up
    # DFlash-2 assistant shapes (5L, 6656 hidden)
    (6656, 33280): (8, 2, 1),
    (4096, 6656):  (8, 2, 1),
    (1024, 6656):  (4, 2, 0),
    (6144, 6656):  (8, 2, 1),
    (1664, 6656):  (4, 2, 0),
}
_WINNING_GU_SILU: Tuple[int, int, int] = (8, 1, 1)  # 234.4 GB/s vs 199.3 (1.176x)
_MAX_FAST_M: int = 8  # Enabled after verifying M=2..16 NT beats hipBLASLt


def bf16_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Drop-in BF16 linear using gfx1151 cooperative NT kernels (observed greedy parity: 448/448 test tokens; M=1 and M=K+1 use distinct BF16 reduction orders)."""
    if not _FAST_DISPATCH_ENABLED or w.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
        return F.linear(x, w)
    if not (x.is_contiguous() and w.is_contiguous()):
        return F.linear(x, w)
    N, K = w.shape
    if (K & 7) != 0 or x.shape[-1] != K:
        return F.linear(x, w)
    M = x.numel() // K
    mod = get_hip_bf16_mod()
    if mod is None:
        return F.linear(x, w)
    if M == 1:
        cfg = _WINNING_M1_SHAPES.get((N, K), (8, 2, 1) if N >= 4096 else (4, 2, 0))
        return mod.hip_bf16_gemv_m1(x, w, cfg[0], cfg[1], cfg[2]).reshape(*x.shape[:-1], N)
    if 2 <= M <= _MAX_FAST_M and N >= 512:
        return mod.hip_bf16_gemm_nt(x, w).reshape(*x.shape[:-1], N)
    if _MAX_FAST_M < M <= 64 and N >= 4096 and (K & 63) == 0:
        from agnos.kernels.bf16_smallbatch_gfx1151 import get_smallbatch_bf16_mod
        sb_mod = get_smallbatch_bf16_mod()
        if sb_mod is not None:
            return sb_mod.linear(x, w)
    return F.linear(x, w)


def bf16_gate_up_silu(x: torch.Tensor, w_gate_up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU MLP gate_up + SiLU (exact expf, FP32 accumulate)."""
    I_DIM = w_gate_up.shape[0] // 2
    if _FAST_DISPATCH_ENABLED and w_gate_up.dtype == torch.bfloat16 and x.dtype == torch.bfloat16:
        K = w_gate_up.shape[1]
        if (K & 7) == 0 and x.shape[-1] == K and x.is_contiguous() and w_gate_up.is_contiguous():
            M = x.numel() // K
            mod = get_hip_bf16_mod()
            if mod is not None:
                if M == 1:
                    w_, r_, nt_ = _WINNING_GU_SILU
                    return mod.hip_bf16_fused_gate_up_silu_m1(x, w_gate_up, w_, r_, nt_).reshape(*x.shape[:-1], I_DIM)
                if M in (4, 8):
                    return mod.hip_bf16_fused_gate_up_silu_nt(x, w_gate_up).reshape(*x.shape[:-1], I_DIM)
    gu = F.linear(x, w_gate_up)
    mg, mu = gu.split(I_DIM, dim=-1)
    return F.silu(mg) * mu


def bf16_centered_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    if _FAST_DISPATCH_ENABLED and x.dtype == torch.bfloat16 and w.dtype == torch.float32 and x.is_contiguous():
        mod = get_hip_bf16_mod()
        if mod is not None:
            return mod.hip_centered_rmsnorm(x, w, eps)
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * (1.0 + w)).to(x.dtype)


def bf16_residual_add_centered_rmsnorm(res: torch.Tensor, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    if _FAST_DISPATCH_ENABLED and x.dtype == torch.bfloat16 and res.dtype == torch.bfloat16 and w.dtype == torch.float32 and x.is_contiguous() and res.is_contiguous():
        mod = get_hip_bf16_mod()
        if mod is not None:
            return mod.hip_residual_add_centered_rmsnorm(res, x, w, eps)
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return res + (y * (1.0 + w)).to(x.dtype)

