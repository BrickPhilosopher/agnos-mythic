#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 BrickPhilosopher
"""Cold L3/MALL-flushed parity and speedup benchmark for gfx1151 BF16 small-batch GEMM.

Compares the custom Wave32 WMMA BF16 kernel against stock torch.nn.functional.linear
(default hipBLASLt) and optionally TunableOp-autotuned F.linear (PYTORCH_TUNABLEOP_ENABLED=1).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import tempfile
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
TRANSFORMER_SHAPES = [
    ("ffn_down",          6656,   19968, 52),
    ("ffn_gate_up_fused", 39936,   6656, 52),
    ("attn_q_gate",       8192,    6656, 52),
    ("attn_o",            6656,    4096, 52),
    ("attn_kv",           512,     6656, 52),
    ("lm_head",           202048,  6656,  1),
]

# Standard generic Llama-3 8B/70B-style linear shapes: (name, N, K, layers_per_pass)
GENERIC_SHAPES = [
    ("llama_8192x8192",   8192,    8192,  1),
    ("llama_14336x4096",  14336,   4096,  1),
    ("llama_4096x14336",  4096,   14336,  1),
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


def _select_shapes(suite: str) -> list[tuple[str, int, int, int, str]]:
    out: list[tuple[str, int, int, int, str]] = []
    if suite in ("all", "transformer"):
        out.extend((*s, "transformer") for s in TRANSFORMER_SHAPES)
    if suite in ("all", "generic"):
        out.extend((*s, "generic") for s in GENERIC_SHAPES)
    return out


def _tune_linear_once(F, X, W, flush_buf, tunable, tune_warmup: int = 2) -> None:
    import torch

    tunable.enable(True)
    tunable.tuning_enable(True)
    for _ in range(tune_warmup):
        flush_buf.add_(1)
        F.linear(X, W)
    torch.cuda.synchronize()
    tunable.tuning_enable(False)


def _summarize_group(rows: list[dict], weighted: bool) -> dict[str, object]:
    out: dict[str, object] = {}
    for M in (16, 32, 64):
        sub = [r for r in rows if r["M"] == M]
        if not sub:
            continue
        w_fn = (lambda r: r["layers"]) if weighted else (lambda _r: 1)
        tw = sum(r["w_bytes"] * w_fn(r) for r in sub)
        b_min = sum(r["hipblaslt"]["min_ms"] * w_fn(r) for r in sub)
        c_min = sum(r["smallbatch"]["min_ms"] * w_fn(r) for r in sub)
        b_med = sum(r["hipblaslt"]["med_ms"] * w_fn(r) for r in sub)
        c_med = sum(r["smallbatch"]["med_ms"] * w_fn(r) for r in sub)
        dispatched = [r for r in sub if r["kernel_id"] > 0]
        wins_stock = sum(1 for r in dispatched if r["speedup_min"] > 1.0)
        entry: dict[str, object] = {
            "dispatched_wins": f"{wins_stock}/{len(dispatched)}",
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
        if all("hipblaslt_tuned" in r for r in sub):
            t_min = sum(r["hipblaslt_tuned"]["min_ms"] * w_fn(r) for r in sub)
            t_med = sum(r["hipblaslt_tuned"]["med_ms"] * w_fn(r) for r in sub)
            ct_min = sum(r["smallbatch_vs_tuned"]["min_ms"] * w_fn(r) for r in sub)
            ct_med = sum(r["smallbatch_vs_tuned"]["med_ms"] * w_fn(r) for r in sub)
            wins_tuned = sum(1 for r in dispatched if r["speedup_vs_tuned_min"] > 1.0)
            entry.update({
                "dispatched_wins_vs_tuned": f"{wins_tuned}/{len(dispatched)}",
                "hipblaslt_tuned_min_ms": round(t_min, 2),
                "hipblaslt_tuned_min_gbs": round((tw / 1e9) / (t_min / 1e3), 2),
                "smallbatch_vs_tuned_min_ms": round(ct_min, 2),
                "smallbatch_vs_tuned_min_gbs": round((tw / 1e9) / (ct_min / 1e3), 2),
                "speedup_vs_tuned_min": round(t_min / ct_min, 4),
                "hipblaslt_tuned_med_ms": round(t_med, 2),
                "hipblaslt_tuned_med_gbs": round((tw / 1e9) / (t_med / 1e3), 2),
                "smallbatch_vs_tuned_med_ms": round(ct_med, 2),
                "smallbatch_vs_tuned_med_gbs": round((tw / 1e9) / (ct_med / 1e3), 2),
                "speedup_vs_tuned_med": round(t_med / ct_med, 4),
            })
        out[f"M{M}"] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--so", type=Path, default=DEFAULT_SO_PATH, help="Path to libgfx1151_bf16_smallbatch_gemm.so")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--iters", type=int, default=12, help="Timed iterations per shape")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations per shape")
    parser.add_argument(
        "--suite",
        choices=("all", "transformer", "generic"),
        default="all",
        help="Shape suite to benchmark (default: all)",
    )
    parser.add_argument(
        "--tunableop",
        action="store_true",
        help="Also benchmark TunableOp-autotuned F.linear (hipBLASLt tuning pass + frozen cold timing)",
    )
    parser.add_argument(
        "--tunableop-file",
        type=Path,
        default=None,
        help="Optional CSV path for TunableOp results (defaults to a fresh temporary file)",
    )
    parser.add_argument(
        "--tunableop-max-duration",
        type=int,
        default=30,
        help="Per-solution max tuning duration in milliseconds when --tunableop is enabled",
    )
    parser.add_argument(
        "--tunableop-max-iters",
        type=int,
        default=100,
        help="Per-GEMM max tuning iterations when --tunableop is enabled",
    )
    parser.add_argument(
        "--tunableop-rotating-mb",
        type=int,
        default=128,
        help="Rotating buffer size in MiB used during TunableOp tuning",
    )
    parser.add_argument(
        "--stock-json",
        type=Path,
        default=None,
        help="Optional JSON from a prior PYTORCH_TUNABLEOP_ENABLED=0 run to reuse as stock baseline",
    )
    parser.add_argument(
        "--only-tuned",
        action="store_true",
        help="When running with PYTORCH_TUNABLEOP_ENABLED=1, skip in-process stock timing (use with --stock-json)",
    )
    parser.add_argument(
        "--clock-warmup-iters",
        type=int,
        default=20,
        help="Brief BF16 matmul warmup iterations before timing to settle GPU clocks",
    )
    parser.add_argument(
        "--retune",
        action="store_true",
        help="Force TunableOp to retune even if --tunableop-file already exists",
    )
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F

    if not args.so.is_file():
        raise FileNotFoundError(f"Missing compiled kernel library: {args.so}")

    stock_lookup: dict[tuple[str, int], dict] = {}
    if args.stock_json is not None:
        prior = json.loads(args.stock_json.read_text(encoding="utf-8"))
        for r in prior.get("shapes", []):
            stock_lookup[(r["shape"], int(r["M"]))] = r["hipblaslt"]

    tunable = getattr(torch.cuda, "tunable", None) if args.tunableop else None
    tmp_csv = None
    if args.tunableop:
        if tunable is None:
            raise RuntimeError("torch.cuda.tunable is not available in this PyTorch build")
        if args.tunableop_file is not None:
            csv_path = args.tunableop_file
            csv_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            tmp_csv = tempfile.NamedTemporaryFile(prefix="agnos_tunableop_", suffix=".csv", delete=False)
            csv_path = Path(tmp_csv.name)
            tmp_csv.close()
        os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
        tunable.set_filename(str(csv_path))
        tunable.set_max_tuning_duration(args.tunableop_max_duration)
        tunable.set_max_tuning_iterations(args.tunableop_max_iters)
        if hasattr(tunable, "set_rotating_buffer_size"):
            tunable.set_rotating_buffer_size(args.tunableop_rotating_mb)
        # Start disabled so stock measurements (when run in-process) are genuinely untuned.
        if not args.only_tuned:
            tunable.enable(False)
            tunable.tuning_enable(False)
    else:
        csv_path = None

    dev = torch.cuda.get_device_name(0)
    mod = SmallBatchBF16Module(args.so)
    fn = mod._fn
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    scratch = torch.empty(8 * 1024 * 1024, device="cuda", dtype=torch.float32)
    scratch_ptr = ctypes.c_void_p(scratch.data_ptr())
    scratch_bytes = scratch.numel() * 4
    # 128 MiB flush buffer exceeds the 32 MiB MALL/L3 cache on gfx1151.
    flush = torch.zeros(32 * 1024 * 1024, device="cuda", dtype=torch.float32)

    reuse_csv = bool(
        args.tunableop
        and not args.retune
        and csv_path is not None
        and csv_path.is_file()
        and len(csv_path.read_text(encoding="utf-8").splitlines()) > 5
    )
    if reuse_csv:
        tunable.enable(True)
        tunable.read_file()
        tunable.tuning_enable(False)

    if args.clock_warmup_iters > 0:
        _w = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        _x = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
        for _ in range(args.clock_warmup_iters):
            F.linear(_x, _w)
        torch.cuda.synchronize()
        del _w, _x

    print(
        f"Device: {dev} | PyTorch: {torch.__version__} | Library: {args.so.name} | "
        f"Suite: {args.suite} | TunableOp: {args.tunableop}",
        flush=True,
    )
    results: dict[str, object] = {
        "device": dev,
        "torch": torch.__version__,
        "suite": args.suite,
        "tunableop": args.tunableop,
        "shapes": [],
        "summary": {},
        "generic_summary": {},
    }

    shapes = _select_shapes(args.suite)
    for sname, N, K, layers, group in shapes:
        torch.manual_seed(42 + N % 97)
        W = (torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
        w_bytes = N * K * 2
        for M in (16, 32, 64):
            X = (torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
            Y = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

            if args.tunableop and not args.only_tuned:
                tunable.enable(False)
                tunable.tuning_enable(False)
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

            if (sname, M) in stock_lookup:
                tb = {
                    k: stock_lookup[(sname, M)][k]
                    for k in ("min_ms", "med_ms", "mean_ms")
                }
            else:
                tb = bench_cold_ms(lambda: F.linear(X, W), flush, warmup=args.warmup, iters=args.iters)

            tt = None
            if args.tunableop:
                if reuse_csv:
                    tunable.enable(True)
                    tunable.tuning_enable(False)
                else:
                    _tune_linear_once(F, X, W, flush, tunable, tune_warmup=2)
                tt = bench_cold_ms(lambda: F.linear(X, W), flush, warmup=args.warmup, iters=args.iters)
                if not args.only_tuned:
                    tunable.enable(False)
                    tunable.tuning_enable(False)

            if kid == 0:
                Y.copy_(ref)
                max_abs = 0.0
                rel_l2 = 0.0
                max_ulp = 0
                tc = dict(tb)
                tc_tuned = dict(tt) if tt is not None else None
            else:
                diff = (Y.float() - ref.float()).abs()
                max_abs = diff.max().item()
                rel_l2 = (Y.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-12)
                max_ulp = bf16_ulp_diff(Y, ref)
                if torch.isnan(Y).any() or rel_l2 >= 0.005:
                    raise AssertionError(f"Parity failure on {sname} M={M}: rel_l2={rel_l2}")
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
                tc_tuned = tc

            gb_b = (w_bytes / 1e9) / (tb["min_ms"] / 1e3)
            gb_c = (w_bytes / 1e9) / (tc["min_ms"] / 1e3)
            spd_min = tb["min_ms"] / tc["min_ms"]
            spd_med = tb["med_ms"] / tc["med_ms"]
            kname = KERNEL_NAMES.get(kid, f"kernel_{kid}")

            rec: dict[str, object] = {
                "group": group,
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
            tuned_str = ""
            if tt is not None:
                gb_t = (w_bytes / 1e9) / (tt["min_ms"] / 1e3)
                spdt_min = tt["min_ms"] / tc_tuned["min_ms"]
                spdt_med = tt["med_ms"] / tc_tuned["med_ms"]
                gb_ct = (w_bytes / 1e9) / (tc_tuned["min_ms"] / 1e3)
                rec["hipblaslt_tuned"] = {**tt, "gbs_w": round(gb_t, 2)}
                rec["smallbatch_vs_tuned"] = {**tc_tuned, "gbs_w": round(gb_ct, 2)}
                rec["speedup_vs_tuned_min"] = round(spdt_min, 4)
                rec["speedup_vs_tuned_med"] = round(spdt_med, 4)
                tuned_str = f" | tuned {tt['min_ms']:6.3f}ms ({gb_t:5.1f} GB/s)"
                spd_out = f"{spd_min:5.2f}x/{spdt_min:5.2f}x (med {spd_med:5.2f}x/{spdt_med:5.2f}x)"
            else:
                spd_out = f"{spd_min:5.2f}x (med {spd_med:5.2f}x)"

            results["shapes"].append(rec)
            print(
                f"{sname:18s} M={M:2d} [{kname:18s}] | ulp={max_ulp:2d} rel={rel_l2:.6f} | "
                f"stock {tb['min_ms']:6.3f}ms ({gb_b:5.1f} GB/s){tuned_str} | "
                f"kern {tc['min_ms']:6.3f}ms ({gb_c:5.1f} GB/s) | {spd_out}",
                flush=True,
            )
            del X, Y, ref
        del W
        torch.cuda.empty_cache()

    if args.tunableop and csv_path is not None and csv_path.is_file():
        results["tunableop_csv"] = csv_path.read_text(encoding="utf-8")
        if tmp_csv is not None:
            csv_path.unlink(missing_ok=True)

    tf_rows = [r for r in results["shapes"] if r["group"] == "transformer"]
    gen_rows = [r for r in results["shapes"] if r["group"] == "generic"]

    if tf_rows:
        print("\n=== FULL 52-LAYER + lm_head WEIGHTED SUMMARY ===", flush=True)
        results["summary"] = _summarize_group(tf_rows, weighted=True)
        for key, s in results["summary"].items():
            extra = ""
            if "speedup_vs_tuned_min" in s:
                extra = (
                    f" | vs tuned ({s['dispatched_wins_vs_tuned']}): "
                    f"{s['hipblaslt_tuned_min_ms']:6.2f}ms ({s['hipblaslt_tuned_min_gbs']:5.1f} GB/s) -> "
                    f"{s['speedup_vs_tuned_min']:.3f}x (med {s['speedup_vs_tuned_med']:.3f}x)"
                )
            print(
                f"  {key:3s} (wins {s['dispatched_wins']}): "
                f"stock {s['hipblaslt_min_ms']:6.2f}ms ({s['hipblaslt_min_gbs']:5.1f} GB/s) -> "
                f"kern {s['smallbatch_min_ms']:6.2f}ms ({s['smallbatch_min_gbs']:5.1f} GB/s) = "
                f"{s['speedup_min']:.3f}x (med {s['speedup_med']:.3f}x){extra}",
                flush=True,
            )

    if gen_rows:
        print("\n=== GENERIC LLAMA-3-STYLE SHAPES SUMMARY (UNWEIGHTED) ===", flush=True)
        results["generic_summary"] = _summarize_group(gen_rows, weighted=False)
        for key, s in results["generic_summary"].items():
            extra = ""
            if "speedup_vs_tuned_min" in s:
                extra = (
                    f" | vs tuned ({s['dispatched_wins_vs_tuned']}): "
                    f"{s['hipblaslt_tuned_min_ms']:6.2f}ms ({s['hipblaslt_tuned_min_gbs']:5.1f} GB/s) -> "
                    f"{s['speedup_vs_tuned_min']:.3f}x (med {s['speedup_vs_tuned_med']:.3f}x)"
                )
            print(
                f"  {key:3s} (wins {s['dispatched_wins']}): "
                f"stock {s['hipblaslt_min_ms']:6.2f}ms ({s['hipblaslt_min_gbs']:5.1f} GB/s) -> "
                f"kern {s['smallbatch_min_ms']:6.2f}ms ({s['smallbatch_min_gbs']:5.1f} GB/s) = "
                f"{s['speedup_min']:.3f}x (med {s['speedup_med']:.3f}x){extra}",
                flush=True,
            )

    max_min = max(r["speedup_min"] for r in results["shapes"])
    max_med = max(r["speedup_med"] for r in results["shapes"])
    results["max_speedup_min"] = max_min
    results["max_speedup_med"] = max_med
    print(f"\nMAX speedup vs stock across all shapes: min={max_min:.4f}x | med={max_med:.4f}x", flush=True)
    if args.tunableop:
        max_tmin = max(r["speedup_vs_tuned_min"] for r in results["shapes"])
        max_tmed = max(r["speedup_vs_tuned_med"] for r in results["shapes"])
        results["max_speedup_vs_tuned_min"] = max_tmin
        results["max_speedup_vs_tuned_med"] = max_tmed
        print(f"MAX speedup vs tuned across all shapes: min={max_tmin:.4f}x | med={max_tmed:.4f}x", flush=True)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
