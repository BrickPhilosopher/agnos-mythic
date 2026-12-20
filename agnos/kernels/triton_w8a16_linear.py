"""agnos/kernels/triton_w8a16_linear.py — Hardware-Agnostic Triton 3.6 W8A16 Weight-Only INT8 Linear!
Compiles the EXACT same source to AMD RDNA 3.5/CDNA WMMA and NVIDIA Tensor Cores.
  - Cuts dense weight RAM & 256 GB/s bus traffic in HALF (2 bytes FP16 -> 1 byte INT8 + fp16 row scale)
  - M <= 8: fast memory-bandwidth W8A16 GEMV kernel (zero matrix-core padding waste!)
  - M >= 16: tiled W8A16 GEMM kernel using native tl.dot matrix cores
  - 100% static-shape & CUDAGraph / HIPGraph capturable
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@torch.no_grad()
def quantize_rowwise_int8(w_fp16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # w_fp16: [N, K] fp16/bf16 -> (w_q [N, K] int8, scale [N] fp16)
    w_f = w_fp16.float()
    max_abs = w_f.abs().amax(dim=-1).clamp(min=1e-6)
    scale = (max_abs / 127.0).contiguous()
    w_q = torch.round(w_f / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    return w_q, scale.half().contiguous()


@triton.jit
def _w8a16_gemv_kernel(
    X_ptr, Wq_ptr, Scale_ptr, Y_ptr,
    M, N, K: tl.constexpr,
    stride_xm, stride_ym,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program computes BLOCK_N output rows for all M (M <= 8) tokens!
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    offs_k = tl.arange(0, BLOCK_K)
    scale = tl.load(Scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)

    # Loop over small M (usually M=1) so W is loaded ONCE from RAM for all M tokens!
    # For M=1, unrolls completely with zero overhead.
    for m in range(0, M):
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < K
            x = tl.load(X_ptr + m * stride_xm + k_idx, mask=mask_k, other=0.0).to(tl.float32)
            wq = tl.load(Wq_ptr + offs_n[:, None].to(tl.int64) * K + k_idx[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0).to(tl.float32)
            acc += tl.sum(wq * x[None, :], axis=1)
        out = (acc * scale).to(tl.float16)
        tl.store(Y_ptr + m * stride_ym + offs_n, out, mask=mask_n)


@triton.jit
def _w8a16_gemm_kernel(
    X_ptr, Wq_ptr, Scale_ptr, Y_ptr,
    M, N, K: tl.constexpr,
    stride_xm, stride_ym,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        mask_k = k_idx < K
        x = tl.load(X_ptr + offs_m[:, None].to(tl.int64) * stride_xm + k_idx[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        wq = tl.load(Wq_ptr + offs_n[:, None].to(tl.int64) * K + k_idx[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0)
        # Dequant int8 -> fp16 in registers, multiply on native matrix cores!
        w_f16 = wq.to(tl.float16)
        acc = tl.dot(x, tl.trans(w_f16), acc=acc)

    scale = tl.load(Scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    out = (acc * scale[None, :]).to(tl.float16)
    tl.store(Y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :], out, mask=mask_m[:, None] & mask_n[None, :])


@torch.no_grad()
def w8a16_linear(x: torch.Tensor, w_q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape[:-1]
    K = x.shape[-1]
    N = w_q.shape[0]
    x_2d = x.reshape(-1, K).contiguous()
    M = x_2d.shape[0]
    if x_2d.dtype != torch.float16:
        x_2d = x_2d.half()
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)

    if M == 1:
        BLOCK_N = 16
        BLOCK_K = 256 if K >= 256 else 128
        grid = (triton.cdiv(N, BLOCK_N),)
        _w8a16_gemv_kernel[grid](
            x_2d, w_q, scale, y, M=M, N=N, K=K,
            stride_xm=K, stride_ym=N,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
    else:
        BLOCK_M = 16 if M <= 16 else (32 if M <= 32 else 64)
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _w8a16_gemm_kernel[grid](
            x_2d, w_q, scale, y, M=M, N=N, K=K,
            stride_xm=K, stride_ym=N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4, num_stages=2,
        )
    return y.view(*orig_shape, N)


if __name__ == "__main__":
    import time, torch.nn.functional as F
    torch.manual_seed(0)
    for (N, K) in [(18528, 3072), (262144, 3072)]:
        w = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.05
        wq, sc = quantize_rowwise_int8(w)
        print(f"=== SHAPE N={N} K={K} (FP16={w.nbytes/1e6:.1f}MB -> INT8={wq.nbytes/1e6:.1f}MB) ===", flush=True)
        for M in (1, 16, 64, 128, 256):
            if N == 262144 and M > 128:
                continue
            x = torch.randn((M, K), device="cuda", dtype=torch.float16)
            y_ref = F.linear(x, w)
            y_q = w8a16_linear(x, wq, sc)
            rel_err = (y_ref - y_q).abs().max().item() / (y_ref.abs().max().item() + 1e-6)
            for _ in range(3):
                _ = F.linear(x, w)
                _ = w8a16_linear(x, wq, sc)
            torch.cuda.synchronize()
            iters = 30 if N < 50000 else 10
            t0 = time.monotonic()
            for _ in range(iters):
                _ = F.linear(x, w)
            torch.cuda.synchronize()
            t_fp16 = (time.monotonic() - t0) / iters * 1000
            t0 = time.monotonic()
            for _ in range(iters):
                _ = w8a16_linear(x, wq, sc)
            torch.cuda.synchronize()
            t_w8 = (time.monotonic() - t0) / iters * 1000
            print(f"  M={M:3d} | fp16={t_fp16:6.3f}ms | w8a16={t_w8:6.3f}ms ({t_fp16/t_w8:5.2f}x) | rel_err={rel_err:.4f}", flush=True)


class W8A16Linear:
    """Drop-in hardware-agnostic INT8 weight-only linear layer (zero FP16 weight retention)."""
    __slots__ = ("w_q", "scale")

    def __init__(self, w_fp16: torch.Tensor):
        self.w_q, self.scale = quantize_rowwise_int8(w_fp16)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return w8a16_linear(x, self.w_q, self.scale)
