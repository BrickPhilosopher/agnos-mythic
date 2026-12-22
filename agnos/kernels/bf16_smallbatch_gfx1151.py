"""Optional ctypes wrapper for the gfx1151 Wave32 WMMA BF16 small-batch GEMM kernel.

Targets RDNA 3 / 3.5 Wave32 ``v_wmma_f32_16x16x16_bf16`` (tuned for gfx1151 unified memory).
Falls back cleanly to ``torch.nn.functional.linear`` (hipBLASLt) whenever the
compiled shared library is absent, running on non-gfx1151 hardware, or when the
tensor shape/alignment falls outside the kernel scope (e.g. narrow N < 4096 or M > 64).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

KERNEL_NAMES = {
    0: "hipblaslt_fallback",
    162: "m16_64_nt_swz",
    163: "m16_w4_64_p8_sk4",
    164: "m16_w4_64_p8_swz",
    322: "m32_w8_128_p8_sk2",
    323: "m32_w8_64_p8_swz",
    642: "m64_w16_128_p8_sk2",
    643: "m64_w16_64_p8_swz",
    644: "m64_w16_64_p8_swz",
    645: "m64_w16_128_p8_nt",
}

DEFAULT_SO_PATH = Path(__file__).resolve().parent / "libgfx1151_bf16_smallbatch_gemm.so"


def is_supported_shape(M: int, N: int, K: int) -> bool:
    """Return True if (M, N, K) satisfies the HIP kernel dispatch bounds."""
    return 0 < M <= 64 and N >= 4096 and K >= 64 and (K & 63) == 0


def required_scratch_bytes(M: int, N: int, K: int) -> int:
    """Return minimum FP32 split-K scratch buffer size in bytes for (M, N, K)."""
    if not is_supported_shape(M, N, K):
        return 0
    if N <= 8192 and K >= 16384:
        if M <= 16:
            return 4 * M * N * 4
        if M > 32:
            return 2 * M * N * 4
    return 0


def select_kernel_id(
    M: int,
    N: int,
    K: int,
    *,
    scratch_bytes: int = 0,
    aligned: bool = True,
) -> int:
    """Mirror the C++ kernel selection logic in gfx1151_bf16_smallbatch_gemm.hip."""
    if not aligned or not is_supported_shape(M, N, K):
        return 0
    need = required_scratch_bytes(M, N, K)
    if M <= 16:
        if N <= 8192 and K <= 4096:
            return 162
        if N <= 8192 and K >= 16384 and scratch_bytes >= need:
            return 163
        return 164
    if M <= 32:
        if N <= 8192:
            return 644
        return 323
    if N <= 8192 and K >= 16384 and scratch_bytes >= need:
        return 642
    if N <= 8192 and K <= 4096:
        return 643
    if N <= 8192:
        return 644
    return 645


class SmallBatchBF16Module:
    """Thin ctypes binding around ``agnos_bf16_smallbatch_linear``."""

    def __init__(self, so_path: Path = DEFAULT_SO_PATH) -> None:
        self.so_path = Path(so_path)
        self.lib = ctypes.CDLL(str(self.so_path))
        self._fn = self.lib.agnos_bf16_smallbatch_linear
        self._fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        self._fn.restype = ctypes.c_int
        self._scratch: dict[object, object] = {}

    def _get_scratch(self, device, min_bytes: int):
        import torch

        buf = self._scratch.get(device)
        if buf is None or buf.numel() * 4 < min_bytes:
            elems = max((min_bytes + 3) // 4, 8 * 1024 * 1024)
            buf = torch.empty(elems, device=device, dtype=torch.float32)
            self._scratch[device] = buf
        return buf

    def linear_with_id(self, x, w) -> tuple[object, int]:
        """Run Y = X @ W^T and return ``(Y, kernel_id)`` where 0 means hipBLASLt fallback."""
        import torch
        import torch.nn.functional as F

        if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
            return F.linear(x, w), 0
        if not (x.is_cuda and w.is_cuda and x.is_contiguous() and w.is_contiguous()):
            return F.linear(x, w), 0
        if w.ndim != 2 or x.shape[-1] != w.shape[1]:
            return F.linear(x, w), 0

        N, K = int(w.shape[0]), int(w.shape[1])
        M = int(x.numel() // K)
        if not is_supported_shape(M, N, K):
            return F.linear(x, w), 0

        out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
        need_bytes = required_scratch_bytes(M, N, K)
        scratch = self._get_scratch(x.device, need_bytes) if need_bytes > 0 else None
        scratch_ptr = ctypes.c_void_p(scratch.data_ptr()) if scratch is not None else ctypes.c_void_p(0)
        scratch_bytes = scratch.numel() * 4 if scratch is not None else 0
        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)

        kid = self._fn(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(w.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            M,
            N,
            K,
            scratch_ptr,
            scratch_bytes,
            stream,
        )
        if kid < 0:
            raise RuntimeError(f"agnos_bf16_smallbatch_linear failed with status {kid}")
        if kid == 0:
            return F.linear(x, w), 0
        return out.reshape(*x.shape[:-1], N), kid

    def linear(self, x, w):
        out, _ = self.linear_with_id(x, w)
        return out


_CACHED_MOD: Optional[SmallBatchBF16Module] = None
_PROBE_DONE = False


def get_smallbatch_bf16_mod() -> Optional[SmallBatchBF16Module]:
    """Return a cached ``SmallBatchBF16Module`` on gfx1151 if built, else ``None``."""
    global _CACHED_MOD, _PROBE_DONE
    if _PROBE_DONE:
        return _CACHED_MOD
    _PROBE_DONE = True
    if os.environ.get("AGNOS_BF16_SMALLBATCH", "1") == "0":
        return None
    if not DEFAULT_SO_PATH.is_file():
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        arch = torch.cuda.get_device_properties(0).gcnArchName
        if not arch.startswith("gfx1151"):
            return None
        _CACHED_MOD = SmallBatchBF16Module(DEFAULT_SO_PATH)
    except Exception:
        _CACHED_MOD = None
    return _CACHED_MOD


def bf16_smallbatch_linear(x, w):
    """Drop-in BF16 linear using the optional gfx1151 small-batch kernel."""
    import torch.nn.functional as F

    mod = get_smallbatch_bf16_mod()
    if mod is None:
        return F.linear(x, w)
    return mod.linear(x, w)
