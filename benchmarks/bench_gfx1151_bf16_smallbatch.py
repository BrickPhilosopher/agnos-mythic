#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 BrickPhilosopher
"""Cold L3/MALL-flushed parity and speedup benchmark for gfx1151 BF16 small-batch GEMM."""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agnos.kernels.bf16_smallbatch_gfx1151 import (
    DEFAULT_SO_PATH,
    KERNEL_NAMES,
    SmallBatchBF16Module,
)

# Representative 30B-class transformer linear shapes: (name, N, K, layers_per_pass)
SHAPES = [
    ("ffn_down",          6656,   19968, 52),
    ("ffn_gate_up_fused", 39936,   6656, 52),
    ("attn_q_gate",       8192,    6656, 52),
    ("attn_o",            6656,    4096, 52),
    ("attn_kv",           512,     6656, 52),
    ("lm_head",           202048,  6656,  1),
]


def bench_cold_ms(fn, flush_buf, warmup: int = 3, iters: int = 12) -> dict[str, float]:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        flush_buf.add_(1)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    times.sort()
    return {
        "min_ms": round(times[0], 4),
        "med_ms": round(statistics.median(times), 4),
        "mean_ms": round(statistics.mean(times), 4),
    }


def bf16_ulp_diff(a, b) -> int:
    import torch

    au = a.view(torch.uint16).to(torch.int32)
    bu = b.view(torch.uint16).to(torch.int32)
    ai = torch.where((au & 0x8000) != 0, 0x8000 - (au & 0x7FFF), 0x8000 + au)
    bi = torch.where((bu & 0x8000) != 0, 0x8000 - (bu & 0x7FFF), 0x8000 + bu)
    mask = b.abs() > 1e-3
    return int((ai[mask] - bi[mask]).abs().max().item()) if mask.any() else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--so", type=Path, default=DEFAULT_SO_PATH, help="Path to libgfx1151_bf16_smallbatch_gemm.so")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--iters", type=int, default=12, help="Timed iterations per shape")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations per shape")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F

    if not args.so.is_file():
        raise FileNotFoundError(f"Missing compiled kernel library: {args.so}")

    dev = torch.cuda.get_device_name(0)
    mod = SmallBatchBF16Module(args.so)
    fn = mod._fn
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    scratch = torch.empty(8 * 1024 * 1024, device="cuda", dtype=torch.float32)
    scratch_ptr = ctypes.c_void_p(scratch.data_ptr())
    scratch_bytes = scratch.numel() * 4
    # 128 MiB flush buffer exceeds the 32 MiB MALL/L3 cache on gfx1151.
    flush = torch.zeros(32 * 1024 * 1024, device="cuda", dtype=torch.float32)

    print(f"Device: {dev} | PyTorch: {torch.__version__} | Library: {args.so.name}", flush=True)
    results: dict[str, object] = {
        "device": dev,
        "torch": torch.__version__,
        "shapes": [],
        "summary": {},
    }

    for sname, N, K, layers in SHAPES:
        torch.manual_seed(42 + N % 97)
        W = (torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
        w_bytes = N * K * 2
        for M in (16, 32, 64):
            X = (torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
            Y = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            ref = F.linear(X, W)

            kid = fn(
                ctypes.c_void_p(X.data_ptr()),
                ctypes.c_void_p(W.data_ptr()),
                ctypes.c_void_p(Y.data_ptr()),
                M, N, K, scratch_ptr, scratch_bytes, stream,
            )
            if kid < 0:
                raise RuntimeError(f"Kernel error {kid} on {sname} M={M}")
            torch.cuda.synchronize()

            if kid == 0:
                # Shape intentionally falls back to hipBLASLt (F.linear).
                Y.copy_(ref)
                max_abs = 0.0
                rel_l2 = 0.0
                max_ulp = 0
                tb = bench_cold_ms(lambda: F.linear(X, W), flush, warmup=args.warmup, iters=args.iters)
                tc = dict(tb)
            else:
                diff = (Y.float() - ref.float()).abs()
                max_abs = diff.max().item()
                rel_l2 = (Y.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-12)
                max_ulp = bf16_ulp_diff(Y, ref)
                if torch.isnan(Y).any() or rel_l2 >= 0.005:
                    raise AssertionError(f"Parity failure on {sname} M={M}: rel_l2={rel_l2}")
                tb = bench_cold_ms(lambda: F.linear(X, W), flush, warmup=args.warmup, iters=args.iters)
                tc = bench_cold_ms(
                    lambda: fn(
                        ctypes.c_void_p(X.data_ptr()),
                        ctypes.c_void_p(W.data_ptr()),
                        ctypes.c_void_p(Y.data_ptr()),
                        M, N, K, scratch_ptr, scratch_bytes, stream,
                    ),
                    flush,
                    warmup=args.warmup,
                    iters=args.iters,
                )

            gb_b = (w_bytes / 1e9) / (tb["min_ms"] / 1e3)
            gb_c = (w_bytes / 1e9) / (tc["min_ms"] / 1e3)
            spd_min = tb["min_ms"] / tc["min_ms"]
            spd_med = tb["med_ms"] / tc["med_ms"]
            kname = KERNEL_NAMES.get(kid, f"kernel_{kid}")

            rec = {
                "shape": sname,
                "M": M,
                "N": N,
                "K": K,
                "layers": layers,
                "w_bytes": w_bytes,
                "kernel_id": kid,
                "kernel_name": kname,
                "parity": {
                    "max_abs": round(max_abs, 6),
                    "rel_l2": round(rel_l2, 7),
                    "max_bf16_ulp": max_ulp,
                },
                "hipblaslt": {**tb, "gbs_w": round(gb_b, 2)},
                "smallbatch": {**tc, "gbs_w": round(gb_c, 2)},
                "speedup_min": round(spd_min, 4),
                "speedup_med": round(spd_med, 4),
            }
            results["shapes"].append(rec)
            print(
                f"{sname:18s} M={M:2d} [{kname:18s}] | ulp={max_ulp:2d} rel={rel_l2:.6f} | "
                f"blas {tb['min_ms']:6.3f}ms ({gb_b:5.1f} GB/s) | "
                f"kern {tc['min_ms']:6.3f}ms ({gb_c:5.1f} GB/s) | "
                f"{spd_min:5.2f}x (med {spd_med:5.2f}x)",
                flush=True,
            )
            del X, Y, ref
        del W
        torch.cuda.empty_cache()

    print("\n=== FULL 52-LAYER + lm_head WEIGHTED SUMMARY ===", flush=True)
    for M in (16, 32, 64):
        sub = [r for r in results["shapes"] if r["M"] == M]
        tw = sum(r["w_bytes"] * r["layers"] for r in sub)
        b_min = sum(r["hipblaslt"]["min_ms"] * r["layers"] for r in sub)
        c_min = sum(r["smallbatch"]["min_ms"] * r["layers"] for r in sub)
        b_med = sum(r["hipblaslt"]["med_ms"] * r["layers"] for r in sub)
        c_med = sum(r["smallbatch"]["med_ms"] * r["layers"] for r in sub)
        dispatched = [r for r in sub if r["kernel_id"] > 0]
        wins = sum(1 for r in dispatched if r["speedup_min"] > 1.0)
        summary = {
            "dispatched_wins": f"{wins}/{len(dispatched)}",
            "hipblaslt_min_ms": round(b_min, 2),
            "hipblaslt_min_gbs": round((tw / 1e9) / (b_min / 1e3), 2),
            "smallbatch_min_ms": round(c_min, 2),
            "smallbatch_min_gbs": round((tw / 1e9) / (c_min / 1e3), 2),
            "speedup_min": round(b_min / c_min, 4),
            "hipblaslt_med_ms": round(b_med, 2),
            "hipblaslt_med_gbs": round((tw / 1e9) / (b_med / 1e3), 2),
            "smallbatch_med_ms": round(c_med, 2),
            "smallbatch_med_gbs": round((tw / 1e9) / (c_med / 1e3), 2),
            "speedup_med": round(b_med / c_med, 4),
        }
        results["summary"][f"M{M}"] = summary
        print(
            f"  M={M:2d} (dispatched wins {summary['dispatched_wins']}): "
            f"min {summary['hipblaslt_min_ms']:6.2f}ms ({summary['hipblaslt_min_gbs']:5.1f} GB/s) -> "
            f"{summary['smallbatch_min_ms']:6.2f}ms ({summary['smallbatch_min_gbs']:5.1f} GB/s) = "
            f"{summary['speedup_min']:.3f}x | med {summary['speedup_med']:.3f}x",
            flush=True,
        )

    max_min = max(r["speedup_min"] for r in results["shapes"])
    max_med = max(r["speedup_med"] for r in results["shapes"])
    results["max_speedup_min"] = max_min
    results["max_speedup_med"] = max_med
    print(f"\nMAX speedup across all shapes: min={max_min:.4f}x | med={max_med:.4f}x", flush=True)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
