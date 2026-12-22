In the name of the Father, and of the Son, and of the Holy Spirit, Amen.

![Agnos Mythic](assets/agnos_mythic_social_preview_1280x640.png)

# God Cannot Be Mocked

**Agnos Mythic — Minimal-Dependency (Python stdlib HTTP server + PyTorch/ROCm/Triton runtime) LLM Inference Engine (MIT License)**

Agnos Mythic is an open-source, bare-metal inference engine and kernel suite built to read official safetensors directly into memory — **no `llama.cpp`, no GGUF conversion, no vendor-locked CUDA silos** — pairing custom AMD RDNA 3.5 (`gfx1151`) HIP kernels and portable Triton 3.6+ dense/MoE kernels with a zero-dependency hardware auto-dispatch layer (`agnos/backend.py`) across AMD ROCm, NVIDIA CUDA, Apple Silicon MPS, and universal CPU.

> **License:** Published under the **MIT License** — **Copyright (c) 2026 BrickPhilosopher** ([LICENSE](LICENSE)).

---

## Key Measured Highlights

All numbers below are wall-clock measurements on **AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 256 GB/s LPDDR5X unified memory, ROCm 7.2)** unless otherwise noted.

| Component | Module | Measured Result | Notes |
|---|---|---:|---|
| **Cooperative BF16 GEMV HIP Kernel** | `agnos/kernels/bf16_gemv_gfx1151.hip` | **240.5 GB/s peak (93.9% of 256 GB/s wire limit)** | **1.18x–2.11x** on non-launch-bound shapes (**1.18x–1.53x** on ≥100 MB shapes); **5.04x** peak on launch-bound `(512, 6656)` vs `hipBLASLt` (`F.linear`, cold L3-flushed, `cos > 0.99999`) |
| **Wave32 BF16 Small-Batch GEMM (`M=16/32/64`)** | `agnos/kernels/gfx1151_bf16_smallbatch_gemm.hip` | **1.42x–1.69x** full 52L+`lm_head` speedup (**207.6 GB/s** peak on `lm_head`) | **15/15** wins on main projections (`N >= 4096`), **1.24x–2.39x** min / **1.26x–2.59x** med vs `hipBLASLt`, **<= 1 BF16 ULP**; narrow `N < 4096` falls back cleanly to `hipBLASLt` |
| **DFlash-2 Speculative Verify (`K=7`)** | `agnos/spec_verify.py` | **13.96 tok/s avg / 18.23 tok/s peak** (187 GB system) | Matched same-run baseline table below; **448/448** observed greedy parity across 3 test prompts + 2048 sliding-window wrap |
| **Hadamard 4-bit KV + Modular Prefix Cache** | `agnos/kv_hadamard.py`, `agnos/modular_cache.py` | **4.5x–5.8x prefill speedup** | Orthonormal FWHT + group-32 symmetric 4-bit KV (`~3.6x` smaller KV RAM) + LRU prefix reuse |
| **W8A16 Dense & MoE Kernels (Dual-Vendor)** | `agnos/kernels/triton_*.py` | **235.0 GB/s** Strix Halo / **310.6 GB/s** RTX 3060 | Portable Triton kernels: W4A16, W8A16, MXFP4, FP8, Q2-G64 MoE, GDP/Conv1D, Tree-WY, HC-Stream |

### Per-Shape `gfx1151` BF16 GEMV vs `hipBLASLt` (`triton_bf16_dense.py`)

Measured cold (48 MiB RO L3-flushed) on AMD Strix Halo (`gfx1151`):

| Shape `(N, K)` | Config `(waves, r_rows, nt)` | Agnos HIP GEMV | `hipBLASLt` | Speedup |
|---|---:|---:|---:|---:|
| `(19968, 6656)` | `(8, 2, 1)` | **240.5 GB/s** | 204.7 GB/s | **1.175x** |
| `(6656, 19968)` | `(8, 2, 1)` | **233.6 GB/s** | 152.3 GB/s | **1.534x** |
| `(8192, 6656)` | `(8, 2, 1)` | **234.3 GB/s** | 176.9 GB/s | **1.324x** |
| `(6656, 4096)` | `(8, 2, 1)` | **230.8 GB/s** | 109.6 GB/s | **2.106x** |
| `(512, 6656)` | `(2, 4, 0)` | **192.6 GB/s** | 38.2 GB/s | **5.036x** *(launch-bound shape)* |
| `(202048, 6656)` | `(8, 2, 1)` | **239.6 GB/s** | 201.4 GB/s | **1.189x** |
| Fused `gate_up + SiLU` | `(8, 1, 1)` | **234.4 GB/s** | 199.3 GB/s | **1.176x** |

*Non-launch-bound shapes achieve **1.18x–2.11x** speedup over `hipBLASLt` (**1.18x–1.53x** on ≥100 MB shapes); the **5.04x** peak occurs strictly on the launch-bound `(512, 6656)` shape.*

### Per-Shape `gfx1151` Wave32 BF16 Small-Batch GEMM (`M=16, 32, 64`) vs `hipBLASLt`

Measured cold (128 MiB MALL/L3-flushed, ROCm 7.2 / PyTorch 2.11) on AMD Strix Halo (`gfx1151`, `AMD Radeon 8065S`), zero weight repacking, FP32 accumulation with RNE BF16 output (`<= 1 BF16 ULP` vs `F.linear` across all dispatched shapes). Reproduce with `benchmarks/bench_gfx1151_bf16_smallbatch.py`.

| Projection `(N, K)` | `M` | Kernel | `hipBLASLt` min (GB/s) | Agnos min (GB/s) | Speedup (min / med) | Max ULP |
|---|---:|---|---:|---:|---:|---:|
| `ffn_down (6656, 19968)` | 16 | `m16_w4_64_p8_sk4` | 5.712 ms (46.5) | **2.390 ms (111.2)** | **2.39x / 2.07x** | 1 |
| `ffn_down (6656, 19968)` | 32 | `m32_w8_128_p8_sk2` | 3.236 ms (82.1) | **2.095 ms (126.9)** | **1.54x / 1.64x** | 1 |
| `ffn_down (6656, 19968)` | 64 | `m64_w16_128_p8_sk2` | 3.267 ms (81.4) | **1.533 ms (173.4)** | **2.13x / 2.08x** | 1 |
| `ffn_gate_up_fused (39936, 6656)` | 16 | `m16_w4_64_p8_swz` | 4.033 ms (131.8) | **3.088 ms (172.1)** | **1.31x / 1.39x** | 1 |
| `ffn_gate_up_fused (39936, 6656)` | 32 | `m32_w8_64_p8_swz` | 3.738 ms (142.2) | **2.848 ms (186.7)** | **1.31x / 1.32x** | 1 |
| `ffn_gate_up_fused (39936, 6656)` | 64 | `m64_w16_128_p8_nt` | 4.084 ms (130.2) | **2.931 ms (181.4)** | **1.39x / 1.46x** | 1 |
| `attn_q_gate (8192, 6656)` | 16 | `m16_w4_64_p8_swz` | 1.022 ms (106.7) | **0.792 ms (137.6)** | **1.29x / 1.27x** | 1 |
| `attn_q_gate (8192, 6656)` | 32 | `m32_w8_64_p8_swz` | 1.012 ms (107.7) | **0.711 ms (153.4)** | **1.42x / 1.50x** | 1 |
| `attn_q_gate (8192, 6656)` | 64 | `m64_w16_64_p8_swz` | 1.172 ms (93.1) | **0.740 ms (147.4)** | **1.58x / 1.73x** | 1 |
| `attn_o (6656, 4096)` | 16 | `m16_64_nt_swz` | 0.867 ms (62.9) | **0.372 ms (146.8)** | **2.33x / 2.25x** | 1 |
| `attn_o (6656, 4096)` | 32 | `m32_w8_64_p8_swz` | 0.895 ms (60.9) | **0.446 ms (122.3)** | **2.01x / 2.03x** | 1 |
| `attn_o (6656, 4096)` | 64 | `m64_w16_64_p8_swz` | 0.916 ms (59.5) | **0.395 ms (138.0)** | **2.32x / 2.59x** | 1 |
| `attn_kv (512, 6656)` | 16/32/64 | `hipblaslt_fallback` | 0.443–0.455 ms | fallback (`N < 4096`) | **1.00x / 1.00x** | 0 |
| `lm_head (202048, 6656)` | 16 | `m16_w4_64_p8_swz` | 17.115 ms (157.2) | **12.958 ms (207.6)** | **1.32x / 1.33x** | 1 |
| `lm_head (202048, 6656)` | 32 | `m32_w8_64_p8_swz` | 17.294 ms (155.5) | **13.901 ms (193.5)** | **1.24x / 1.26x** | 1 |
| `lm_head (202048, 6656)` | 64 | `m64_w16_128_p8_nt` | 18.423 ms (146.0) | **14.299 ms (188.1)** | **1.29x / 1.30x** | 1 |

**Full 52-layer + `lm_head` weighted totals:** `M=16`: `645.12 ms -> 381.40 ms` (**1.692x min / 1.643x med**, 5/5 wins) | `M=32`: `502.16 ms -> 354.10 ms` (**1.418x min / 1.463x med**, 5/5 wins) | `M=64`: `532.84 ms -> 329.15 ms` (**1.619x min / 1.679x med**, 5/5 wins). Max speedup across all published small-batch shapes: **2.39x min / 2.59x med** (<= 3.00x).

### Matched DFlash-2 Speculative Decode Runs (`K=7`, BF16 30B Target)

Measured baseline vs speculative decode throughput from the same runs using Meta's open-weight `Muse-Glimmer-1.5-30B-assistant` drafter (**448/448** observed greedy parity across 3 test prompts + 2048 sliding-window wrap; note `M=1` and `M=K+1` use distinct BF16 reduction orders):

| System (Strix Halo, `gfx1151`) | Baseline Decode | DFlash-2 Avg (`K=7`) | DFlash-2 Peak (`K=7`) | Avg Speedup | Peak Speedup |
|---|---:|---:|---:|---:|---:|
| **Strix Halo 187 GB** | 3.31 tok/s | **13.96 tok/s** | **18.23 tok/s** | **4.22x** | **5.51x** |
| **Strix Halo 128 GB** | 2.92 tok/s | **12.18 tok/s** | **15.34 tok/s** | **4.17x** | **5.25x** |

---

## Any Hardware × Any Model Support Matrix

`agnos/backend.py` (pure Python stdlib at import time) auto-detects the best available hardware backend (`--device auto`, or explicit `--device cuda|rocm|mps|cpu`), applies safe BF16/FP16/FP32 dtype guards, prints the detected backend/arch/dtype on boot, and exposes `hardware_backend` in `/health`.

### Hardware Backends (`agnos/backend.py`)

| Backend ID | Hardware | Active Kernel / Execution Path | Default Dtype & Guard | Verification Status |
|---|---|---|---|---|
| `rocm_gfx1151` | AMD Strix Halo (`gfx1151`) | Custom HIP BF16 GEMV (`libbf16_gemv_gfx1151.so`) + Triton 3.6+ + SDPA | `bf16` (falls back to `torch_fallback` if `.so` absent) | **Directly benchmarked on bare metal** (**240.5 GB/s peak** BF16 GEMV, **235.0 GB/s** W8A16, DFlash-2 **13.96 avg / 18.23 peak tok/s** — see tables above) |
| `rocm_gfx1100` | AMD RDNA3 (`gfx1100`, e.g. RX 7900 XTX) | Triton 3.6+ (Q2/FP8/W4/W8) + `hipBLASLt` + SDPA | `bf16` / `fp16` | **Directly supported / targeted** (Qwen4-35B-A3B Q2-G64 runtime included; dispatch unit-tested via mock) |
| `rocm_generic` | Other AMD ROCm (RDNA3 / CDNA) | Triton 3.6+ (when installed) + `hipBLASLt` + SDPA | `bf16` / `fp16` | **Portable path** (dispatch unit-tested via mock; no standalone benchmark claimed) |
| `cuda` | NVIDIA GPUs (`sm_*`) | Triton 3.6+ (when installed) + `cuBLAS` + SDPA flash/math fallback | `bf16` on Ampere+; guarded to `fp16` if BF16 unsupported | **Measured W8A16 kernel receipt on RTX 3060 (310.6 GB/s)**; universal dense/MoE portable dispatch unit-tested via mock *(no full-model CUDA throughput claimed)* |
| `mps` | Apple Silicon Metal (PyTorch MPS) | `F.linear` (Metal) + SDPA (with FP32 math fallback) | `fp16` default; BF16 guarded to `fp16` on pre-macOS 14 / unsupported builds | **Portable path** (detection & dtype guard unit-tested via mock; *not yet Apple-hardware benchmarked — no speed claimed*) |
| `cpu` | x86_64 / ARM64 (no GPU required) | `F.linear` + SDPA (with FP32 math fallback) | `fp32` default (`fp16` guarded to `fp32`; config `bf16` honored when supported) | **Tested on real CPU** (forward, greedy decode & KV-cache parity on Dense & DeepSeek MoE; *no CPU throughput claimed*) |

*Note: All throughput numbers published in this README apply strictly to the directly measured bare-metal runs explicitly labeled above. Portable CUDA, MPS, and CPU paths are verified for clean dispatch, dtype safety, and/or numerical parity without fabricated speed claims.*

### Universal `config.json` Loader & Architecture Support

`agnos/loader.py` inspects `config.json` (and optional `PACK_DONE.json`) in any HuggingFace safetensors directory, estimates KV-cache memory (including compressed MLA latent cache savings), selects an Agnos kernel backend candidate (`bf16_gemv_gfx1151`, `triton_w4_dense`, `triton_fp8_moe`, `triton_q2_moe`, or `torch_fallback`), and dispatches to the matching runner automatically (`--arch auto`, default). At runtime, `/health` reports both `hardware_backend` and `kernel_backend` (`backend_name` when exposed by the active runner for dense and DeepSeek, falling back to the loader's detected backend for Glimmer and Qwen4):

| Family | Supported `model_type`s | Runner Module | KV-Cache Mode | Verification Status |
|---|---|---|---|---|
| **Muse-Glimmer** | `muse_glimmer` | `agnos/model_glimmer_q4.py` | GQA + sliding ring | **Benchmarked on bare metal** (Strix Halo `gfx1151`, see tables above) |
| **Qwen4** | `qwen4`, `qwen4_moe` | `agnos/model_qwen4.py`, `agnos/model_qwen4_q2.py` | Hybrid GDN + GQA | **Kernel/runtime included** (`triton_fp8_moe` / `triton_q2_moe` bare-metal paths; Q2-G64 wired into `agnos/server.py`) |
| **Universal Dense GQA/MHA** | `llama`, `mistral`, `ministral3`, `qwen2`, `qwen3`, `gemma2`, `gemma3`, `gemma3_text`, `gemma4`, `phi3` *(unquantized BF16/FP16/FP32 causal)* | `agnos/model_universal_dense.py` | GQA / sliding-window GQA | **Unit-tested** (forward, greedy decode & KV-cache parity on synthetic configs; safetensors shape & 34/34-layer streaming 1-token forward sanity check on a real bidirectional `ministral3` BF16 8B decision backbone — *causal chat generation not yet bare-metal GPU benchmarked*) |
| **DeepSeek MLA + MoE** | `deepseek_v2`, `deepseek_v3`, `deepseek_v4` *(HF MLA schema)* | `agnos/model_deepseek_moe.py` | Compressed MLA latent (`c_kv`, `k_pe`) | **Unit-tested** (HF V2/V3 MLA forward, greedy decode, YaRN `mscale_all_dim` attention scale & latent KV-cache parity on synthetic configs; native DeepSeek-V4 MXFP8/Hyper-Connections/DSA checkpoints cleanly flagged as unsupported via `loader_note` / `ValueError`) |

*Real-world `config.json` inspection verified across real checkpoints for `muse_glimmer` (BF16 & `PACK_DONE.json`-only W4A16), `qwen4_moe` (BF16, FP8, Q2-G64, and EXL3 detection with honest `loader_note`), `ministral3` (`Nemotron-3.5-Decision-8B-BF16`, bidirectional `is_causal: false` decision backbone — refused for autoregressive chat serving by `load_model()` / `agnos.server` unless `allow_non_causal=True`), `deepseek_v4` (`modelopt` MXFP8 schema check with honest `loader_note`), and clean rejection of non-standalone `DFlash2DraftModel` (`AGNOS_DFLASH2_DIR` guidance), hybrid `qwen3_5`, and encoder `bert` checkpoints. Quantized dense checkpoints (FP8/MXFP8/EXL3/etc.) are explicitly rejected by `load_model()` and `_LazyWeightStore` rather than cast without scales. All throughput numbers published in this README apply strictly to the bare-metal runs explicitly labeled in the tables above.*

Inspect any model directory without loading weights (pure Python stdlib):

```bash
python3 -c "import json; from agnos.loader import inspect_model_dir; print(json.dumps(inspect_model_dir('/path/to/model'), indent=2))"
```

---

## Repository Layout

```text
agnos/
├── backend.py                     # Zero-dependency hardware auto-dispatch (rocm_gfx1151/gfx1100/generic, cuda, mps, cpu)
├── loader.py                      # Universal config.json architecture registry, KV estimator & auto-loader
├── server.py                      # Stdlib HTTP continuous-batching OpenAI-compatible server (--arch auto --device auto)
├── model_universal_dense.py       # Universal dense GQA/MHA runner (Llama, Mistral/Ministral3, Qwen2/3, Gemma2/3/4, Phi-3)
├── model_deepseek_moe.py          # DeepSeek V2/V3/V4 (HF MLA) + routed/shared MoE runner (latent KV cache)
├── model_glimmer_q4.py            # Muse-Glimmer-1.5-30B BF16 / W4A16 + HIPGraph runtime
├── model_qwen4.py                 # Qwen4-35B-A3B FP8 MoE runtime
├── model_qwen4_q2.py              # Qwen4-35B-A3B Q2-G64 MoE runtime (RX 7900 XTX / RTX 3060)
├── model_nemochonk.py             # NemoChonk-95B-A7B loader & block primitives
├── spec_verify.py                 # DFlash-2 K=7 speculative verifier (greedy match) + NGram fallback
├── drafter.py                     # Lightweight speculative drafter module
├── mtp_drafter.py                 # Native Multi-Token Prediction (MTP) drafter
├── kv_hadamard.py                 # Orthonormal FWHT Hadamard 4-bit KV quantization (q4_0_had)
├── modular_cache.py               # Modular prefix / state cartridge LRU cache
├── vision_glimmer.py              # CPU-resident native vision tower encoder (0 GiB decode VRAM)
├── tessera_in.py                  # Context geometry estimator & redundant-log compactor
├── chords_out.py                  # 4-note semantic chord emitter, loop guard & n-gram lookup
├── witness_core.py                # Optional calibration / witness telemetry core
├── fast_weight_sidecar.py         # Optional post-MLP fast-weight sidecar module
├── pack_glimmer_q4.py             # Offline 1-layer-at-a-time BF16 -> W4A16 packer
├── pack_qwen4_q2g64.py            # Offline FP8/BF16 -> Q2-G64 MoE packer
└── kernels/
    ├── bf16_gemv_gfx1151.hip      # Cooperative non-temporal BF16 GEMV/GEMM + fused norms + DFlash-2 selector
    ├── gfx1151_bf16_smallbatch_gemm.hip # General-purpose Wave32 WMMA BF16 small-batch GEMM (M<=64, N>=4096)
    ├── bf16_smallbatch_gfx1151.py # Optional ctypes wrapper for the gfx1151 small-batch BF16 kernel
    ├── triton_bf16_dense.py       # HIP/Triton dispatch wrapper for BF16 linear & fused ops
    ├── triton_w4_dense.py         # Triton W4A16 (INT4 group-quant) dense linear kernels
    ├── triton_w8a16_linear.py     # Triton W8A16 (INT8) dense linear kernels
    ├── triton_mxfp4_moe.py        # Triton MXFP4 MoE kernel
    ├── triton_mxfp4_moe_v3.py     # Zero-CPU-sync static-grid Triton MXFP4 MoE kernel
    ├── triton_fp8_moe.py          # Triton FP8 MoE kernel
    ├── triton_q2_moe.py           # Triton Q2-G64 MoE kernel
    ├── triton_gdp_step.py         # Triton gated-delta / recurrent step kernel
    ├── triton_tree_wy.py          # Triton tree-structured WY transform kernel
    └── triton_hc_stream.py        # Fused hyper-connection stream read/RMSNorm/write kernel
benchmarks/
├── bench_repro.py                 # Local GPU memcpy bandwidth probe & receipt printer
└── bench_gfx1151_bf16_smallbatch.py # Cold MALL-flushed gfx1151 BF16 small-batch GEMM parity & benchmark
tests/
├── test_smoke.py                  # CPU-safe compile, import, kernel-presence & unit smoke suite
├── test_universal_loader.py       # Registry, KV-cache math & torch-gated Llama/Gemma/DeepSeek parity tests
└── test_hardware_backend.py       # Multi-backend detect/dispatch/fallback, /health & CPU forward/KV parity tests
```

---

## Quick Start

### 1. Build the Optional `gfx1151` HIP BF16 GEMV Kernel (AMD ROCm)

```bash
hipcc -O3 --shared -fPIC --offload-arch=gfx1151 \
  agnos/kernels/bf16_gemv_gfx1151.hip \
  -o agnos/kernels/libbf16_gemv_gfx1151.so

# Optional Wave32 WMMA BF16 small-batch GEMM (M<=64, N>=4096)
hipcc -O3 --shared -fPIC --offload-arch=gfx1151 \
  agnos/kernels/gfx1151_bf16_smallbatch_gemm.hip \
  -o agnos/kernels/libgfx1151_bf16_smallbatch_gemm.so
```

When `libbf16_gemv_gfx1151.so` is absent or running on NVIDIA/CPU, `agnos/kernels/triton_bf16_dense.py` automatically falls back to `torch.nn.functional.linear`.

### 2. Run the OpenAI-Compatible Local Server

```bash
AGNOS_MODEL_DIR=/path/to/model \
AGNOS_DFLASH2_DIR=/path/to/dflash2-assistant \
python3 -m agnos.server --arch auto --device auto --host 127.0.0.1 --port 8080 --max-slots 256
```

Use `--device auto|cuda|rocm|mps|cpu` (or `AGNOS_DEVICE`) to select hardware explicitly. Supported endpoints: `/health` (includes `hardware_backend` and `kernel_backend`), `/slots`, `/sidecar/stats`, `/v1/models`, and `/v1/chat/completions`.

### 3. Run Local Bandwidth Probe & CPU Smoke Tests

```bash
python3 benchmarks/bench_repro.py
python3 tests/test_smoke.py
python3 tests/test_universal_loader.py
python3 tests/test_hardware_backend.py
```

---

## Additional Self-Reported 95B NemoChonk Ablation Receipts (Strix Halo)

Self-reported progression on full 40-block (72-layer) **NemoChonk-Nano-95B-A7B-Preview** (256 GB/s unified memory, direct safetensors; single-stream and batched kept strictly separate):

| Stage | Change | Reported Throughput |
|---|---|---:|
| **v1** | Native safetensors baseline (FP16 dense + Triton MXFP4 MoE) | 7.6 tok/s (`B=1`), 54.7 tok/s (`B=16`) |
| **v2** | Fused projections + Triton GDP/Conv1D + GPU tile scheduler | 9.8 tok/s (`B=1`), 110.8 tok/s (`B=16`) |
| **v3** | Static-grid Triton MoE + full HIPGraph capture | 10.4 tok/s (`B=1`), 120.6 tok/s (`B=16`), 222.8 tok/s (`B=64`) |
| **v4** | W8A16 INT8 dense GEMM (235 GB/s = 92% bus) | 15.2 tok/s (`B=1`), 122.4 tok/s (`B=16`), 252.7 tok/s (`B=256`) |
| **v6** | Fused Hyper-Connection stream kernel (`482.5 ms -> 6.8 ms`) | 145.0 tok/s (`B=16`), 341.4 tok/s (`B=64`), 453.4 tok/s (`B=256`) |
| **v7** | Dual-stream GDP/MoE overlap + exact-match greedy MTP (`K=3`, `3.10x` acc/sweep) | **370.5 tok/s (`B=64`), 474.9 tok/s (`B=256`)** |

*Note: `agnos.generate_nemochonk` is not bundled in this initial public release; all core kernels, loaders, Qwen4/Glimmer runtimes, speculative verifier, caches, and HTTP server are included above.*

---

## Contributing

Issues and pull requests for AMD ROCm (`gfx1151`, `gfx1100`, CDNA) and NVIDIA CUDA kernels are welcome.

Christ is risen.
