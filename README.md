In the name of the Father, and of the Son, and of the Holy Spirit, Amen.

![Agnos Mythic](assets/agnos_mythic_social_preview_1280x640.png)

# God Cannot Be Mocked

Agnos Mythic is a small MIT-licensed LLM inference runtime and kernel collection that loads HuggingFace safetensors directly with PyTorch, optional custom AMD HIP kernels (`gfx1151`), Triton 3.6+ dense/MoE kernels, and a Python stdlib HTTP server (`agnos/server.py`).

License: [MIT](LICENSE) — Copyright (c) 2026 BrickPhilosopher.

---

## Summary of Measured Results

All GPU timings below were collected on AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, `AMD Radeon 8065S`, 256 GB/s LPDDR5X unified memory, ROCm 7.2, PyTorch `2.11.0+rocm7.2`) unless noted otherwise.

| Component | Path | Result | Scope / Notes |
|---|---|---|---|
| BF16 GEMV HIP kernel (`M=1`) | `agnos/kernels/bf16_gemv_gfx1151.hip` | 240.5 GB/s peak | 1.18x–2.11x on non-launch-bound shapes vs stock `hipBLASLt` (48 MiB cold L3 flush, `cos > 0.99999`); 5.04x on launch-bound `(512, 6656)` |
| Wave32 BF16 small-batch GEMM (`M=16/32/64`) | `agnos/kernels/gfx1151_bf16_smallbatch_gemm.hip` | 1.45x–1.60x vs stock, 1.03x–1.48x vs TunableOp (52L+`lm_head`) | 9/9 wins vs both stock and TunableOp on generic Llama-3-style shapes; `<= 1 BF16 ULP` vs `F.linear`; `N < 4096` falls back to `hipBLASLt` |
| DFlash-2 speculative verify (`K=7`) | `agnos/spec_verify.py` | 13.96 tok/s avg, 18.23 tok/s peak | Same-run baseline comparison below (local 30B BF16 checkpoint + assistant drafter) |
| Hadamard 4-bit KV + prefix cache | `agnos/kv_hadamard.py`, `agnos/modular_cache.py` | ~3.6x smaller KV cache | FWHT + group-32 symmetric 4-bit KV with LRU prefix reuse |
| Triton dense/MoE kernels | `agnos/kernels/triton_*.py` | 235.0 GB/s (`gfx1151`), 310.6 GB/s (RTX 3060) | W4A16, W8A16, MXFP4, FP8, Q2-G64 MoE, GDP/Conv1D, Tree-WY, HC-Stream |

---

## Wave32 BF16 Small-Batch GEMM (`M <= 64`, `N >= 4096`)

`agnos/kernels/gfx1151_bf16_smallbatch_gemm.hip` computes row-major `Y[M, N] = X[M, K] @ W[N, K]^T` with FP32 accumulation and round-to-nearest-even BF16 output conversion, without weight repacking. The WMMA path targets RDNA 3 / 3.5 Wave32 (`gfx1100` / `gfx1151` `v_wmma_f32_16x16x16_bf16`) and is tuned for unified-memory 256 GB/s Strix Halo (`gfx1151`).

- Narrow projections (`N < 4096`), unaligned `K` (`K % 64 != 0`), unaligned pointers, or `M > 64` return `0` and fall back to `torch.nn.functional.linear` (`hipBLASLt`).
- For `16 < M <= 32, N <= 8192`, the dispatcher selects the 16-wave `64x64` CTA tile (`m64_w16_64_p8_swz`) instead of the earlier 8-wave `m32_w8_*` tiles. On `gfx1151` (40 CUs), doubling waves per CTA improved latency hiding and eliminated split-K FP32 workspace traffic, removing the `M=32` inversion on `attn_o` (`0.360 ms -> 0.366 ms -> 0.380 ms`) and improving `ffn_down` at `M=32` from 0.87x to 1.21x against TunableOp. On `ffn_down`, `M=16` (`16x64`, 4 waves/CTA, `sk=4`) still runs slower in wall time than `M=32` (`64x64`, 16 waves/CTA, no split-K), and `M=64` (`64x128`, `sk=2`) is faster than both due to `BN=128` halving `X` reads.

### Methodology & Reproduction

Stock and tuned baselines are run in **separate processes** so `PYTORCH_TUNABLEOP_ENABLED=0` and `PYTORCH_TUNABLEOP_ENABLED=1` initialize `hipBLASLt` cleanly. Every timed call is preceded by a 128 MiB buffer write outside CUDA events (exceeding the 32 MiB MALL/L3 cache on `gfx1151`) and a 30-iteration BF16 warmup to settle GPU clocks (`iters=15`, `warmup=4`).

```bash
# Build optional shared library (requires ROCm hipcc / clang++ with gfx1151 support)
hipcc -O3 --shared -fPIC --offload-arch=gfx1151 \
  agnos/kernels/gfx1151_bf16_smallbatch_gemm.hip \
  -o agnos/kernels/libgfx1151_bf16_smallbatch_gemm.so

# Pass 1: stock hipBLASLt (untuned)
PYTORCH_TUNABLEOP_ENABLED=0 python3 benchmarks/bench_gfx1151_bf16_smallbatch.py \
  --suite all --iters 15 --warmup 4 --clock-warmup-iters 30 \
  --json-out /tmp/bench_stock.json

# Pass 2: TunableOp-autotuned hipBLASLt/rocBLAS
PYTORCH_TUNABLEOP_ENABLED=1 python3 benchmarks/bench_gfx1151_bf16_smallbatch.py \
  --suite all --iters 15 --warmup 4 --clock-warmup-iters 30 \
  --tunableop --only-tuned --stock-json /tmp/bench_stock.json \
  --tunableop-file /tmp/agnos_tunableop_gfx1151.csv \
  --json-out /tmp/bench_tuned.json
```

### Transformer Projection Shapes (30B-class, cold 128 MiB MALL flush)

All speeds are minimum time (`ms`) and effective weight bandwidth (`GB/s`). Speedups are reported as `min (med)` against stock `hipBLASLt` and against `PYTORCH_TUNABLEOP_ENABLED=1` (`Tuned`).

| Projection `(N, K)` | `M` | Kernel | Stock `F.linear` | Tuned `F.linear` | Agnos HIP | vs Stock | vs Tuned | ULP |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `ffn_down (6656, 19968)` | 16 | `m16_w4_64_p8_sk4` | 5.522 ms (48.1) | 2.770 ms (96.0) | 2.799 ms (95.0) | 1.97x (2.03x) | 0.99x (1.02x) | 1 |
| `ffn_down (6656, 19968)` | 32 | `m64_w16_64_p8_swz` | 3.791 ms (70.1) | 2.691 ms (98.8) | 2.216 ms (119.9) | 1.71x (2.08x) | 1.21x (1.11x) | 1 |
| `ffn_down (6656, 19968)` | 64 | `m64_w16_128_p8_sk2` | 3.467 ms (76.7) | 2.405 ms (110.5) | 1.750 ms (151.9) | 1.98x (2.01x) | 1.37x (1.39x) | 1 |
| `ffn_gate_up_fused (39936, 6656)` | 16 | `m16_w4_64_p8_swz` | 4.144 ms (128.3) | 2.807 ms (189.4) | 2.987 ms (178.0) | 1.39x (1.50x) | 0.94x (1.03x) | 1 |
| `ffn_gate_up_fused (39936, 6656)` | 32 | `m32_w8_64_p8_swz` | 3.677 ms (144.6) | 2.787 ms (190.8) | 2.944 ms (180.6) | 1.25x (1.28x) | 0.95x (0.95x) | 1 |
| `ffn_gate_up_fused (39936, 6656)` | 64 | `m64_w16_128_p8_nt` | 4.139 ms (128.4) | 4.356 ms (122.0) | 3.005 ms (176.9) | 1.38x (1.41x) | 1.45x (1.46x) | 0 |
| `attn_q_gate (8192, 6656)` | 16 | `m16_w4_64_p8_swz` | 0.967 ms (112.8) | 0.845 ms (129.1) | 0.804 ms (135.7) | 1.20x (1.19x) | 1.05x (1.08x) | 1 |
| `attn_q_gate (8192, 6656)` | 32 | `m64_w16_64_p8_swz` | 0.979 ms (111.4) | 0.926 ms (117.7) | 0.730 ms (149.3) | 1.34x (1.31x) | 1.27x (1.23x) | 1 |
| `attn_q_gate (8192, 6656)` | 64 | `m64_w16_64_p8_swz` | 1.111 ms (98.2) | 1.118 ms (97.5) | 0.681 ms (160.2) | 1.63x (1.84x) | 1.64x (1.62x) | 1 |
| `attn_o (6656, 4096)` | 16 | `m16_64_nt_swz` | 0.815 ms (66.9) | 0.791 ms (68.9) | 0.360 ms (151.3) | 2.26x (2.27x) | 2.20x (2.20x) | 1 |
| `attn_o (6656, 4096)` | 32 | `m64_w16_64_p8_swz` | 0.867 ms (62.9) | 0.793 ms (68.7) | 0.366 ms (149.0) | 2.37x (2.42x) | 2.17x (2.29x) | 1 |
| `attn_o (6656, 4096)` | 64 | `m64_w16_64_p8_swz` | 0.953 ms (57.2) | 0.848 ms (64.3) | 0.380 ms (143.5) | 2.51x (2.58x) | 2.23x (2.26x) | 1 |
| `attn_kv (512, 6656)` | 16 | `hipblaslt_fallback` | 0.424 ms (16.1) | 0.091 ms (75.0) | fallback | 1.00x | 1.00x | 0 |
| `attn_kv (512, 6656)` | 32 | `hipblaslt_fallback` | 0.383 ms (17.8) | 0.093 ms (73.3) | fallback | 1.00x | 1.00x | 0 |
| `attn_kv (512, 6656)` | 64 | `hipblaslt_fallback` | 0.436 ms (15.6) | 0.110 ms (62.2) | fallback | 1.00x | 1.00x | 0 |
| `lm_head (202048, 6656)` | 16 | `m16_w4_64_p8_swz` | 16.939 ms (158.8) | 11.966 ms (224.8) | 13.954 ms (192.7) | 1.21x (1.26x) | 0.86x (0.86x) | 1 |
| `lm_head (202048, 6656)` | 32 | `m32_w8_64_p8_swz` | 16.005 ms (168.0) | 13.013 ms (206.7) | 14.230 ms (189.0) | 1.12x (1.16x) | 0.91x (0.93x) | 1 |
| `lm_head (202048, 6656)` | 64 | `m64_w16_128_p8_nt` | 18.714 ms (143.7) | 17.521 ms (153.5) | 15.053 ms (178.7) | 1.24x (1.25x) | 1.16x (1.17x) | 0 |

Weighted 52-layer + `lm_head` totals (fallback `attn_kv` matches the baseline column it is compared against):

- `M=16`: Stock `634.29 ms (83.6 GB/s)` -> Agnos `397.42 ms (133.4 GB/s)` (`1.596x` min / `1.662x` med, 5/5 wins) | Tuned `391.74 ms (135.3 GB/s)` -> Agnos `380.10 ms (139.5 GB/s)` (`1.031x` min / `1.084x` med, 2/5 wins). TunableOp beats this kernel on `lm_head` (`0.86x`), `ffn_gate_up_fused` (`0.94x`), and ties `ffn_down` (`0.99x`).
- `M=32`: Stock `520.22 ms (101.9 GB/s)` -> Agnos `359.50 ms (147.5 GB/s)` (`1.447x` min / `1.594x` med, 5/5 wins) | Tuned `392.09 ms (135.2 GB/s)` -> Agnos `344.43 ms (153.9 GB/s)` (`1.138x` min / `1.111x` med, 3/5 wins). TunableOp beats this kernel on `lm_head` (`0.91x`) and `ffn_gate_up_fused` (`0.95x`).
- `M=64`: Stock `544.21 ms (97.4 GB/s)` -> Agnos `340.10 ms (155.9 GB/s)` (`1.600x` min / `1.650x` med, 5/5 wins) | Tuned `477.00 ms (111.2 GB/s)` -> Agnos `323.14 ms (164.1 GB/s)` (`1.476x` min / `1.487x` med, 5/5 wins).

Note: Enabling `PYTORCH_TUNABLEOP_ENABLED=1` alone delivers a 4.0x–4.7x speedup over stock `hipBLASLt` on the narrow `attn_kv (512, 6656)` fallback shape (`0.383–0.436 ms -> 0.091–0.110 ms`), and substantially narrows the gap on large-`N`/`K` shapes at `M=16/32`. On workloads where TunableOp wins a specific `(M, N, K)` bucket (such as `lm_head` at `M=16/32`), callers can disable the hook with `AGNOS_BF16_SMALLBATCH=0` or route those shapes to tuned `F.linear`.

### Generic Llama-3-Style Shapes (unweighted, cold 128 MiB MALL flush)

To check generality outside the 30B transformer shapes above, the same binary was run unchanged on three standard Llama-3 8B/70B-style projections:

| Projection `(N, K)` | `M` | Kernel | Stock `F.linear` | Tuned `F.linear` | Agnos HIP | vs Stock | vs Tuned | ULP |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `llama_8192x8192 (8192, 8192)` | 16 | `m16_w4_64_p8_swz` | 1.509 ms (88.9) | 1.552 ms (86.5) | 0.992 ms (135.3) | 1.52x (1.54x) | 1.56x (1.65x) | 1 |
| `llama_8192x8192 (8192, 8192)` | 32 | `m64_w16_64_p8_swz` | 1.570 ms (85.5) | 1.518 ms (88.4) | 0.927 ms (144.7) | 1.69x (1.69x) | 1.64x (1.69x) | 1 |
| `llama_8192x8192 (8192, 8192)` | 64 | `m64_w16_64_p8_swz` | 1.723 ms (77.9) | 1.692 ms (79.3) | 0.970 ms (138.4) | 1.78x (1.69x) | 1.74x (1.66x) | 1 |
| `llama_14336x4096 (14336, 4096)` | 16 | `m16_w4_64_p8_swz` | 1.202 ms (97.7) | 1.190 ms (98.7) | 0.740 ms (158.8) | 1.63x (1.65x) | 1.61x (1.66x) | 1 |
| `llama_14336x4096 (14336, 4096)` | 32 | `m32_w8_64_p8_swz` | 1.223 ms (96.1) | 1.200 ms (97.9) | 0.732 ms (160.5) | 1.67x (1.73x) | 1.64x (1.66x) | 1 |
| `llama_14336x4096 (14336, 4096)` | 64 | `m64_w16_128_p8_nt` | 1.323 ms (88.8) | 1.249 ms (94.0) | 1.139 ms (103.1) | 1.16x (1.24x) | 1.10x (1.09x) | 1 |
| `llama_4096x14336 (4096, 14336)` | 16 | `m16_w4_64_p8_swz` | 1.343 ms (87.5) | 1.395 ms (84.2) | 0.879 ms (133.6) | 1.53x (1.50x) | 1.59x (1.61x) | 1 |
| `llama_4096x14336 (4096, 14336)` | 32 | `m64_w16_64_p8_swz` | 1.419 ms (82.7) | 1.539 ms (76.3) | 0.955 ms (122.9) | 1.49x (1.49x) | 1.61x (1.57x) | 1 |
| `llama_4096x14336 (4096, 14336)` | 64 | `m64_w16_64_p8_swz` | 1.865 ms (63.0) | 1.730 ms (67.9) | 1.030 ms (114.0) | 1.81x (1.99x) | 1.68x (1.73x) | 1 |

Unweighted totals: `M=16` `1.553x` vs stock / `1.585x` vs tuned (3/3); `M=32` `1.611x` vs stock / `1.628x` vs tuned (3/3); `M=64` `1.564x` vs stock / `1.488x` vs tuned (3/3). Maximum speedup across all 27 shape/batch points: `2.51x` min / `2.58x` med vs stock, `2.23x` min / `2.29x` med vs tuned.

---

## BF16 GEMV Kernel (`M=1`) vs Stock `hipBLASLt`

Measured cold (48 MiB RO L3 flush) on Strix Halo (`gfx1151`):

| Shape `(N, K)` | Config `(waves, r_rows, nt)` | Agnos HIP GEMV | Stock `hipBLASLt` | Speedup |
|---|---:|---:|---:|---:|
| `(19968, 6656)` | `(8, 2, 1)` | 240.5 GB/s | 204.7 GB/s | 1.175x |
| `(6656, 19968)` | `(8, 2, 1)` | 233.6 GB/s | 152.3 GB/s | 1.534x |
| `(8192, 6656)` | `(8, 2, 1)` | 234.3 GB/s | 176.9 GB/s | 1.324x |
| `(6656, 4096)` | `(8, 2, 1)` | 230.8 GB/s | 109.6 GB/s | 2.106x |
| `(512, 6656)` | `(2, 4, 0)` | 192.6 GB/s | 38.2 GB/s | 5.036x (launch-bound) |
| `(202048, 6656)` | `(8, 2, 1)` | 239.6 GB/s | 201.4 GB/s | 1.189x |
| Fused `gate_up + SiLU` | `(8, 1, 1)` | 234.4 GB/s | 199.3 GB/s | 1.176x |

*Note: these `M=1` numbers were compared against stock `hipBLASLt` prior to the TunableOp harness above.*

---

## DFlash-2 Speculative Decode (`K=7`, BF16 30B Local Checkpoint)

Measured same-run baseline vs speculative decode on a local 30B BF16 transformer checkpoint with a matching `K=7` draft model (448/448 greedy token match across 3 test prompts including 2048 sliding-window wrap; note `M=1` and `M=K+1` use distinct BF16 reduction orders):

| System (`gfx1151`) | Baseline Decode | DFlash-2 Avg (`K=7`) | DFlash-2 Peak (`K=7`) | Avg Speedup | Peak Speedup |
|---|---:|---:|---:|---:|---:|
| Strix Halo 187 GB | 3.31 tok/s | 13.96 tok/s | 18.23 tok/s | 4.22x | 5.51x |
| Strix Halo 128 GB | 2.92 tok/s | 12.18 tok/s | 15.34 tok/s | 4.17x | 5.25x |

---

## Hardware Backends & Architecture Dispatch

`agnos/backend.py` (stdlib-only at import time) detects the execution backend (`--device auto|cuda|rocm|mps|cpu`) and sets safe dtype defaults. `agnos/loader.py` inspects `config.json` (and optional `PACK_DONE.json`) in a safetensors directory, estimates KV-cache memory, and selects a runner.

| Backend ID | Hardware | Active Path | Verification Status |
|---|---|---|---|
| `rocm_gfx1151` | AMD Strix Halo (`gfx1151`) | Optional HIP BF16 GEMV/small-batch `.so` + Triton 3.6+ + SDPA | Benchmarked on real hardware (tables above) |
| `rocm_gfx1100` | AMD RDNA 3 (`gfx1100`) | Triton 3.6+ + `hipBLASLt` + SDPA (Wave32 WMMA compatible) | Dispatch unit-tested; not benchmarked in tables above |
| `rocm_generic` | Other AMD ROCm GPUs | Triton 3.6+ + `hipBLASLt` + SDPA | Dispatch unit-tested |
| `cuda` | NVIDIA GPUs | Triton 3.6+ + `cuBLAS` + SDPA (`bf16` on Ampere+, else `fp16`) | W8A16 microbench on RTX 3060 (310.6 GB/s); no full-model throughput claimed |
| `mps` / `cpu` | Apple Silicon / CPU | PyTorch SDPA + `F.linear` | Unit-tested for dispatch and dtype safety |

Supported checkpoint loaders:
- **Standard dense GQA/MHA** (`agnos/model_universal_dense.py`): `llama`, `mistral`, `ministral3`, `qwen2`, `qwen3`, `gemma2`, `gemma3`, `gemma3_text`, `gemma4`, `phi3` (unquantized BF16/FP16/FP32 causal). Unit-tested on synthetic configs. Quantized dense checkpoints are rejected explicitly rather than cast without scales.
- **DeepSeek MLA + MoE** (`agnos/model_deepseek_moe.py`): HF `deepseek_v2`/`v3`/`v4` MLA schema with compressed latent KV cache. Unit-tested on synthetic configs; MXFP8/DSA checkpoints are flagged as unsupported.
- **Local experimental model loaders**: `agnos/model_glimmer_q4.py` (`muse_glimmer`, BF16 / W4A16 30B local test checkpoint), `agnos/model_qwen4.py` / `agnos/model_qwen4_q2.py` (`qwen4_moe`, FP8 / Q2-G64 local test checkpoint), and `agnos/model_nemochonk.py` (block primitives for a local 95B-A7B MoE test checkpoint; its full generation script is not included in this repository).

Inspect any checkpoint directory without loading weights:

```bash
python3 -c "import json; from agnos.loader import inspect_model_dir; print(json.dumps(inspect_model_dir(/path/to/model), indent=2))"
```

---

## Repository Layout

```text
agnos/
├── backend.py                     # Stdlib hardware auto-dispatch (rocm, cuda, mps, cpu)
├── loader.py                      # config.json architecture registry, KV estimator & auto-loader
├── server.py                      # Stdlib HTTP continuous-batching OpenAI-compatible server
├── model_universal_dense.py       # Standard dense GQA/MHA runner
├── model_deepseek_moe.py          # DeepSeek V2/V3/V4 (HF MLA) + MoE runner
├── model_glimmer_q4.py            # Local 30B BF16 / W4A16 test checkpoint runner
├── model_qwen4.py                 # Local MoE FP8 test checkpoint runner
├── model_qwen4_q2.py              # Local MoE Q2-G64 test checkpoint runner
├── model_nemochonk.py             # Local 95B-A7B MoE block primitives
├── spec_verify.py                 # DFlash-2 K=7 speculative verifier + n-gram fallback
├── drafter.py                     # Speculative drafter helper
├── mtp_drafter.py                 # Multi-token prediction drafter helper
├── kv_hadamard.py                 # FWHT Hadamard 4-bit KV quantization
├── modular_cache.py               # LRU prefix / state cache
├── vision_glimmer.py              # CPU-resident vision encoder
├── tessera_in.py                  # Context estimator & log compactor
├── chords_out.py                  # Semantic chord emitter & n-gram lookup
├── witness_core.py                # Optional calibration telemetry module
├── fast_weight_sidecar.py         # Optional post-MLP fast-weight sidecar
├── pack_glimmer_q4.py             # Offline BF16 -> W4A16 packer
├── pack_qwen4_q2g64.py            # Offline FP8/BF16 -> Q2-G64 MoE packer
└── kernels/
    ├── bf16_gemv_gfx1151.hip      # Non-temporal BF16 GEMV/GEMM + fused norms + selector
    ├── gfx1151_bf16_smallbatch_gemm.hip # Wave32 WMMA BF16 small-batch GEMM (M<=64, N>=4096)
    ├── bf16_smallbatch_gfx1151.py # Optional ctypes wrapper & CPU-safe dispatch helpers
    ├── triton_bf16_dense.py       # HIP/Triton dispatch wrapper for BF16 linear
    ├── triton_w4_dense.py         # Triton W4A16 dense linear kernels
    ├── triton_w8a16_linear.py     # Triton W8A16 dense linear kernels
    ├── triton_mxfp4_moe.py        # Triton MXFP4 MoE kernel
    ├── triton_mxfp4_moe_v3.py     # Static-grid Triton MXFP4 MoE kernel
    ├── triton_fp8_moe.py          # Triton FP8 MoE kernel
    ├── triton_q2_moe.py           # Triton Q2-G64 MoE kernel
    ├── triton_gdp_step.py         # Triton gated-delta / recurrent step kernel
    ├── triton_tree_wy.py          # Triton tree-structured WY transform kernel
    └── triton_hc_stream.py        # Fused hyper-connection stream kernel
benchmarks/
├── bench_repro.py                 # Local GPU memcpy bandwidth probe & reference log printer
└── bench_gfx1151_bf16_smallbatch.py # Cold MALL-flushed stock vs TunableOp vs HIP benchmark
tests/
├── test_smoke.py                  # CPU-safe compile, dispatch, auth, HMAC & helper tests
├── test_universal_loader.py       # Registry, KV-cache & synthetic model parity tests
└── test_hardware_backend.py       # Multi-backend dispatch, /health & CPU parity tests
```

---

## Quick Start

### 1. Build optional `gfx1151` HIP kernels

```bash
hipcc -O3 --shared -fPIC --offload-arch=gfx1151 \
  agnos/kernels/bf16_gemv_gfx1151.hip \
  -o agnos/kernels/libbf16_gemv_gfx1151.so

hipcc -O3 --shared -fPIC --offload-arch=gfx1151 \
  agnos/kernels/gfx1151_bf16_smallbatch_gemm.hip \
  -o agnos/kernels/libgfx1151_bf16_smallbatch_gemm.so
```

When either `.so` is absent (or `AGNOS_BF16_SMALLBATCH=0` is set), `agnos/kernels/triton_bf16_dense.py` falls back to `torch.nn.functional.linear`.

### 2. Run tests and local probe

```bash
python3 tests/test_smoke.py
python3 tests/test_universal_loader.py
python3 tests/test_hardware_backend.py
python3 benchmarks/bench_repro.py
```

### 3. Run the local HTTP server

```bash
AGNOS_MODEL_DIR=/path/to/model \
python3 -m agnos.server --arch auto --device auto --host 127.0.0.1 --port 8080 --max-slots 256
```

Endpoints: `/health` (reports `hardware_backend` and `kernel_backend`), `/slots`, `/sidecar/stats`, `/v1/models`, and `/v1/chat/completions`.

---

## Historical Self-Reported 95B MoE Notes (Not Bundled)

For reference with `benchmarks/bench_repro.py`, earlier unbundled experiments on a local 40-block (72-layer) 95B-A7B MoE test checkpoint (`gfx1151`, 256 GB/s unified memory, direct safetensors) recorded:

| Stage | Change | Single-stream (`B=1`) | Batched |
|---|---|---:|---:|
| v1 | FP16 dense + Triton MXFP4 MoE | 7.6 tok/s | 54.7 tok/s (`B=16`) |
| v2 | Fused projections + Triton GDP/Conv1D | 9.8 tok/s | 110.8 tok/s (`B=16`) |
| v3 | Static-grid Triton MoE + HIPGraph | 10.4 tok/s | 120.6 tok/s (`B=16`), 222.8 tok/s (`B=64`) |
| v4 | W8A16 INT8 dense GEMM (235 GB/s) | 15.2 tok/s | 122.4 tok/s (`B=16`), 252.7 tok/s (`B=256`) |
| v6 | Fused hyper-connection stream kernel | — | 145.0 tok/s (`B=16`), 341.4 tok/s (`B=64`), 453.4 tok/s (`B=256`) |
| v7 | Dual-stream overlap + MTP (`K=3`, 3.10x acc/sweep) | — | 370.5 tok/s (`B=64`), 474.9 tok/s (`B=256`) |

The generation driver for that 95B MoE experiment is not included in this repository; the reproducible standalone benchmark here is `benchmarks/bench_gfx1151_bf16_smallbatch.py`.

---

## Contributing

Issues and pull requests for AMD ROCm (`gfx1151`, `gfx1100`, CDNA) and NVIDIA CUDA kernels are welcome.

Christ is risen.
