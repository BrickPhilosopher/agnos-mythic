# SPDX-License-Identifier: MIT
# Copyright (c) 2026 BrickPhilosopher
"""Optional ctypes wrapper for the gfx1151 Wave32 WMMA BF16 small-batch GEMM kernel.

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
        if M <= 0 or M > 64 or N < 4096 or K < 64 or (K & 63) != 0:
            return F.linear(x, w), 0

        out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
        need_bytes = 4 * M * N * 4 if (N <= 8192 and K >= 16384) else 0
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
