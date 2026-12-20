"""Agnos Mythic — Self-Reported Benchmark Receipts & Local Hardware-Bus Bandwidth Probe.
MIT License — Copyright (c) 2026 BrickPhilosopher.
Probes local GPU memcpy bandwidth and prints self-reported receipts; does not execute model inference.
"""
from __future__ import annotations

import json
import platform
import time

PUBLISHED_RECEIPTS = {
    "llama_cpp_vulkan_95b_strix_halo": {
        "hardware": "AMD Strix Halo (256 GB/s)",
        "b1_tok_s": 31.6,
        "b16_tok_s": 109.5,
    },
    "agnos_mythic_v7_95b_strix_halo": {
        "hardware": "AMD Strix Halo (256 GB/s)",
        "b1_tok_s": 16.3,
        "b16_tok_s": 145.0,
        "b64_tok_s": 370.5,
        "b128_tok_s": 432.3,
        "b256_tok_s": 474.9,
        "mtp_k3_exact_acc_per_sweep": 3.10,
        "load_s_safetensors": 16.2,
    },
    "agnos_mythic_rtx3060_q2_g64_moe_microbench": {
        "hardware": "NVIDIA GeForce RTX 3060 12 GB (360 GB/s)",
        "w8a16_measured_gb_s": 310.6,
        "qwen4_40l_q2_gb": 9.83,
        "moe_n1_tok_s_ceiling": 124.7,
        "moe_n256_tok_s_ceiling": 1647.4,
    },
}


def probe_gpu_bandwidth() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(), "gpu": "cpu-only"}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["torch"] = torch.__version__
            n_bytes = 256 * 1024 * 1024
            a = torch.empty(n_bytes // 2, dtype=torch.float16, device="cuda")
            b = torch.empty_like(a)
            for _ in range(5):
                b.copy_(a)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 40
            for _ in range(iters):
                b.copy_(a)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / iters
            info["measured_memcpy_gb_s"] = round((2.0 * n_bytes) / dt / 1e9, 1)
    except Exception as exc:
        info["probe_note"] = str(exc)
    return info


def main() -> None:
    report = {
        "local_hardware": probe_gpu_bandwidth(),
        "published_receipts": PUBLISHED_RECEIPTS,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
