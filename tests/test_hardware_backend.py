"""Unit tests for the zero-dependency hardware auto-dispatch layer (`agnos/backend.py`).

CPU-only tests (multi-backend detection with mocked runtimes, graceful HIP/Triton fallback,
loader metadata, server --device CLI flag, and live /health `hardware_backend` telemetry)
always run using only the Python standard library. PyTorch dispatch, dtype guard, SDPA fallback,
and explicit CPU forward/generate/KV-cache parity tests on AgnosUniversalDense & AgnosDeepSeekMoE
run whenever `torch` is installed.
"""
from __future__ import annotations

import http.client
import inspect
import json
import pathlib
import py_compile
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import pytest  # type: ignore
except ImportError:  # pragma: no cover - direct python3 execution without pytest
    pytest = None

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from safetensors.torch import save_file as _st_save_file  # noqa: F401

    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False


def _skip(reason: str) -> None:
    if pytest is not None:
        pytest.skip(reason)


def _mock_torch(
    *,
    cuda_available: bool = False,
    hip_version: str | None = None,
    gcn_arch: str = "",
    device_name: str = "Mock GPU",
    capability: tuple[int, int] = (8, 6),
    bf16_supported: bool = True,
    mps_available: bool = False,
    has_bf16_dtype: bool = True,
) -> SimpleNamespace:
    props = SimpleNamespace(name=device_name, gcnArchName=gcn_arch)
    cuda_ns = SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_properties=lambda idx=0: props,
        get_device_name=lambda idx=0: device_name,
        get_device_capability=lambda idx=0: capability,
        is_bf16_supported=lambda: bf16_supported,
    )
    mps_ns = SimpleNamespace(is_available=lambda: mps_available)
    ns = SimpleNamespace(
        cuda=cuda_ns,
        version=SimpleNamespace(hip=hip_version),
        backends=SimpleNamespace(mps=mps_ns),
        float16="torch.float16",
        float32="torch.float32",
    )
    if has_bf16_dtype:
        ns.bfloat16 = "torch.bfloat16"
    return ns


def _assert_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> BaseException:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


# ---------------------------------------------------------------------------
# Pure stdlib / CPU-only tests (always run)
# ---------------------------------------------------------------------------

def test_backend_module_compiles_and_is_clean() -> None:
    p = ROOT / "agnos" / "backend.py"
    assert p.is_file()
    py_compile.compile(str(p), doraise=True)
    src = p.read_text(encoding="utf-8")
    assert ("weights_only" + "=False") not in src
    # Verify no top-level torch/triton imports
    top_imports = [
        line.strip()
        for line in src.splitlines()
        if line.startswith("import ") or line.startswith("from ")
    ]
    for line in top_imports:
        assert "torch" not in line and "triton" not in line, f"Unexpected hard dep: {line}"


def test_detect_rocm_backends_and_hip_fallback() -> None:
    from agnos.backend import detect_backend, format_backend_banner

    # 1. Strix Halo gfx1151 (with ROCm feature suffix) + HIP .so present + Triton present
    t_halo = _mock_torch(
        cuda_available=True,
        hip_version="6.3.42131",
        gcn_arch="gfx1151:sramecc+:xnack-",
        device_name="AMD Radeon 8060S Graphics",
        bf16_supported=True,
    )
    b_halo = detect_backend("auto", torch_mod=t_halo, env={}, has_triton=True, has_hip_bf16_so=True)
    assert b_halo.name == "rocm_gfx1151"
    assert b_halo.torch_device == "cuda"
    assert b_halo.vendor == "amd"
    assert b_halo.arch == "gfx1151"
    assert b_halo.is_rocm and b_halo.is_gpu and not b_halo.is_cpu
    assert b_halo.has_triton is True
    assert b_halo.has_hip_bf16 is True
    assert b_halo.default_dtype == "bf16"
    banner = format_backend_banner(b_halo, "bfloat16", model_name="test-bf16")
    assert "backend=rocm_gfx1151" in banner and "arch=gfx1151" in banner and "dtype=bf16" in banner

    # 2. gfx1151 graceful fallback when libbf16_gemv_gfx1151.so is NOT built
    b_no_so = detect_backend("auto", torch_mod=t_halo, env={}, has_triton=False, has_hip_bf16_so=False)
    assert b_no_so.name == "rocm_gfx1151"
    assert b_no_so.has_hip_bf16 is False
    assert b_no_so.has_triton is False

    # 3. gfx1151 with AGNOS_BF16_FAST_GEMV=0 disables custom HIP kernel cleanly
    b_off = detect_backend(
        "auto", torch_mod=t_halo, env={"AGNOS_BF16_FAST_GEMV": "0"}, has_triton=True, has_hip_bf16_so=True
    )
    assert b_off.has_hip_bf16 is False

    # 4. Explicit --device cuda on ROCm host still reports rocm_gfx1151 accurately
    b_via_cuda = detect_backend("cuda", torch_mod=t_halo, env={}, has_triton=True, has_hip_bf16_so=True)
    assert b_via_cuda.name == "rocm_gfx1151"
    assert b_via_cuda.torch_device == "cuda"

    # 5. RX 7900 XTX gfx1100
    t_7900 = _mock_torch(
        cuda_available=True,
        hip_version="6.2.41133",
        gcn_arch="gfx1100",
        device_name="AMD Radeon RX 7900 XTX",
        bf16_supported=True,
    )
    b_7900 = detect_backend("rocm", torch_mod=t_7900, env={}, has_triton=True, has_hip_bf16_so=True)
    assert b_7900.name == "rocm_gfx1100"
    assert b_7900.arch == "gfx1100"
    assert b_7900.has_hip_bf16 is False
    assert b_7900.has_triton is True

    # 6. Generic ROCm CDNA (e.g. MI300X gfx942)
    t_cdna = _mock_torch(
        cuda_available=True,
        hip_version="6.3.0",
        gcn_arch="gfx942:sramecc+:xnack-",
        device_name="AMD Instinct MI300X",
        bf16_supported=True,
    )
    b_cdna = detect_backend("auto", torch_mod=t_cdna, env={}, has_triton=True, has_hip_bf16_so=True)
    assert b_cdna.name == "rocm_generic"
    assert b_cdna.arch == "gfx942"
    assert b_cdna.has_hip_bf16 is False

    # 7. Device index preserved
    b_idx = detect_backend("rocm:1", torch_mod=t_7900, env={}, has_triton=True, has_hip_bf16_so=False)
    assert b_idx.name == "rocm_gfx1100"
    assert b_idx.torch_device == "cuda:1"


def test_detect_cuda_mps_cpu_and_error_cases() -> None:
    from agnos.backend import detect_backend

    # 1. Modern NVIDIA Ampere GPU with BF16 + Triton
    t_nv = _mock_torch(
        cuda_available=True,
        hip_version=None,
        device_name="NVIDIA GeForce RTX 3060",
        capability=(8, 6),
        bf16_supported=True,
    )
    b_nv = detect_backend("auto", torch_mod=t_nv, env={}, has_triton=True, has_hip_bf16_so=True)
    assert b_nv.name == "cuda"
    assert b_nv.vendor == "nvidia"
    assert b_nv.arch == "sm_86"
    assert b_nv.torch_device == "cuda"
    assert b_nv.is_cuda and b_nv.is_gpu and not b_nv.is_rocm
    assert b_nv.has_triton is True
    assert b_nv.has_hip_bf16 is False
    assert b_nv.default_dtype == "bf16"

    # Explicit rocm on NVIDIA host fails clearly
    _assert_raises(RuntimeError, detect_backend, "rocm", torch_mod=t_nv, env={})

    # Older NVIDIA Turing GPU: even when PyTorch >= 2.3 reports is_bf16_supported() == True
    # (due to including_emulation=True default), sm_75 MUST still guard to FP16!
    t_turing = _mock_torch(
        cuda_available=True,
        hip_version=None,
        device_name="NVIDIA GeForce RTX 2080 Ti",
        capability=(7, 5),
        bf16_supported=True,
    )
    b_turing = detect_backend("cuda:0", torch_mod=t_turing, env={}, has_triton=False, has_hip_bf16_so=False)
    assert b_turing.name == "cuda"
    assert b_turing.arch == "sm_75"
    assert b_turing.torch_device == "cuda:0"
    assert b_turing.supports_bf16 is False
    assert b_turing.default_dtype == "fp16"

    # Also verify is_bf16_supported(including_emulation=False) is passed when available on Ampere+
    seen_kwargs: list[dict] = []
    t_ampere_emul = _mock_torch(
        cuda_available=True,
        hip_version=None,
        device_name="NVIDIA A100",
        capability=(8, 0),
    )

    def _is_bf16_kw(*, including_emulation: bool = True) -> bool:
        seen_kwargs.append({"including_emulation": including_emulation})
        return including_emulation is False

    t_ampere_emul.cuda.is_bf16_supported = _is_bf16_kw
    b_amp = detect_backend("cuda", torch_mod=t_ampere_emul, env={})
    assert b_amp.supports_bf16 is True
    assert seen_kwargs == [{"including_emulation": False}]

    # 2. Apple Silicon Metal (MPS)
    t_mps = _mock_torch(cuda_available=False, mps_available=True)
    with patch("platform.mac_ver", return_value=("14.6.0", ("", "", ""), "")):
        b_mps = detect_backend("auto", torch_mod=t_mps, env={}, has_triton=True, has_hip_bf16_so=True)
        assert b_mps.name == "mps"
        assert b_mps.vendor == "apple"
        assert b_mps.torch_device == "mps"
        assert b_mps.is_mps and b_mps.is_gpu and not b_mps.is_cuda
        assert b_mps.has_triton is False
        assert b_mps.has_hip_bf16 is False
        assert b_mps.supports_fp16 is True
        assert b_mps.supports_bf16 is True
        assert b_mps.default_dtype == "fp16"

    with patch("platform.mac_ver", return_value=("13.5.0", ("", "", ""), "")):
        b_mps_old = detect_backend("mps", torch_mod=t_mps, env={})
        assert b_mps_old.supports_bf16 is False
        assert b_mps_old.default_dtype == "fp16"

    # 3. CPU fallback (no GPU) and without torch installed
    t_cpu = _mock_torch(cuda_available=False, mps_available=False)
    b_cpu = detect_backend("auto", torch_mod=t_cpu, env={}, has_triton=False, has_hip_bf16_so=False)
    assert b_cpu.name == "cpu"
    assert b_cpu.vendor == "cpu"
    assert b_cpu.torch_device == "cpu"
    assert b_cpu.is_cpu and not b_cpu.is_gpu
    assert b_cpu.has_triton is False
    assert b_cpu.has_hip_bf16 is False
    assert b_cpu.default_dtype == "fp32"

    b_no_torch = detect_backend("auto", torch_mod=False, env={}, has_triton=False, has_hip_bf16_so=False)
    assert b_no_torch.name == "cpu"
    assert b_no_torch.default_dtype == "fp32"

    # 4. Unavailable explicit GPU requests raise RuntimeError
    _assert_raises(RuntimeError, detect_backend, "cuda", torch_mod=t_cpu, env={})
    _assert_raises(RuntimeError, detect_backend, "rocm", torch_mod=t_cpu, env={})
    _assert_raises(RuntimeError, detect_backend, "mps", torch_mod=t_cpu, env={})

    # 5. Invalid device specs raise ValueError
    for bad in ("tpu", "xpu", "cuda:abc", "cuda:-1", "mps:0", "cpu:0"):
        _assert_raises(ValueError, detect_backend, bad, torch_mod=t_cpu, env={})


def test_loader_kernel_dispatch_across_backends() -> None:
    from agnos.backend import detect_backend
    from agnos.loader import RUNNER_REGISTRY, inspect_model_dir, select_kernel_backend

    spec_dense = RUNNER_REGISTRY["llama"]
    spec_glimmer = RUNNER_REGISTRY["muse_glimmer"]
    spec_ds = RUNNER_REGISTRY["deepseek_v3"]
    spec_qwen4 = RUNNER_REGISTRY["qwen4_moe"]

    hw_halo_hip = detect_backend(
        "auto",
        torch_mod=_mock_torch(cuda_available=True, hip_version="6.3", gcn_arch="gfx1151"),
        env={},
        has_triton=True,
        has_hip_bf16_so=True,
    )
    hw_halo_no_hip = detect_backend(
        "auto",
        torch_mod=_mock_torch(cuda_available=True, hip_version="6.3", gcn_arch="gfx1151"),
        env={},
        has_triton=False,
        has_hip_bf16_so=False,
    )
    hw_cuda_triton = detect_backend(
        "auto",
        torch_mod=_mock_torch(cuda_available=True, hip_version=None, capability=(8, 6)),
        env={},
        has_triton=True,
        has_hip_bf16_so=False,
    )
    hw_cuda_no_triton = detect_backend(
        "auto",
        torch_mod=_mock_torch(cuda_available=True, hip_version=None, capability=(8, 6)),
        env={},
        has_triton=False,
        has_hip_bf16_so=False,
    )
    hw_mps = detect_backend(
        "auto",
        torch_mod=_mock_torch(cuda_available=False, mps_available=True),
        env={},
        has_triton=False,
        has_hip_bf16_so=False,
    )
    hw_cpu = detect_backend("cpu", env={}, has_triton=False, has_hip_bf16_so=False)

    assert select_kernel_backend(spec_dense, "bf16", hw_backend=hw_halo_hip) == "bf16_gemv_gfx1151"
    assert select_kernel_backend(spec_dense, "bf16", hw_backend=hw_halo_no_hip) == "torch_fallback"
    assert select_kernel_backend(spec_dense, "bf16", hw_backend=hw_cuda_triton) == "torch_fallback"
    assert select_kernel_backend(spec_glimmer, "w4a16", hw_backend=hw_cuda_triton) == "triton_w4_dense"
    assert select_kernel_backend(spec_glimmer, "w4a16", hw_backend=hw_cuda_no_triton) == "torch_fallback"
    assert select_kernel_backend(spec_ds, "fp8", hw_backend=hw_cuda_triton) == "triton_fp8_moe"
    assert select_kernel_backend(spec_qwen4, "q2_g64", hw_backend=hw_halo_hip) == "triton_q2_moe"
    assert select_kernel_backend(spec_qwen4, "q2_g64", hw_backend=hw_mps) == "torch_fallback"
    assert select_kernel_backend(spec_ds, "fp8", hw_backend=hw_cpu) == "torch_fallback"
    # Indexed CUDA device (cuda:1) still selects Triton kernels cleanly
    hw_cuda1 = detect_backend(
        "cuda:1",
        torch_mod=_mock_torch(cuda_available=True, hip_version=None, capability=(8, 6)),
        env={},
        has_triton=True,
        has_hip_bf16_so=False,
    )
    assert select_kernel_backend(spec_glimmer, "w4a16", hw_backend=hw_cuda1) == "triton_w4_dense"

    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        (d / "config.json").write_text(
            json.dumps({
                "model_type": "llama",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 128,
            }),
            encoding="utf-8",
        )
        info = inspect_model_dir(d, device="cpu")
        assert info["hardware_backend"] == "cpu"
        assert info["hardware_device"] == "cpu"
        assert info["kernel_backend"] == "torch_fallback"
        assert info["default_dtype"] == "fp32"


def test_server_device_flag_and_health_hardware_backend() -> None:
    import agnos.server as srv

    sig = inspect.signature(srv.create_server)
    assert "device" in sig.parameters
    assert sig.parameters["device"].default == "auto"

    sched = srv.DynamicBatchScheduler(lambda prompts, max_new: ([[1]] * len(prompts), 0.0, 0.0))
    http_srv = srv.build_http_server(
        "127.0.0.1",
        0,
        "test-llama-fp32",
        lambda s: [1],
        lambda ids: "ok",
        sched,
        arch_family="universal_dense",
        kernel_backend="torch_fallback",
        hardware_backend="cpu",
    )
    port = http_srv.server_address[1]
    t = threading.Thread(target=http_srv.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 200
        assert body["hardware_backend"] == "cpu"
        assert body["kernel_backend"] == "torch_fallback"
        assert body["arch_family"] == "universal_dense"
    finally:
        http_srv.shutdown()
        http_srv.server_close()
        sched.stop()


# ---------------------------------------------------------------------------
# PyTorch runtime tests (run when torch is installed)
# ---------------------------------------------------------------------------

def test_dtype_guards_and_sdpa_fallback() -> None:
    if not HAS_TORCH:
        _skip("torch not installed")
        return
    from agnos.backend import (
        detect_backend,
        resolve_torch_dtype,
        sdpa_dispatch,
        _sdpa_manual_math,
    )

    hw_cpu = detect_backend("cpu")
    assert resolve_torch_dtype("auto", {}, hw_cpu) == torch.float32
    assert resolve_torch_dtype("fp16", {}, hw_cpu) == torch.float32
    assert resolve_torch_dtype("auto", {"torch_dtype": "float16"}, hw_cpu) == torch.float32
    assert resolve_torch_dtype("auto", {"torch_dtype": "bfloat16"}, hw_cpu) == torch.bfloat16

    t_mps = _mock_torch(cuda_available=False, mps_available=True)
    with patch("platform.mac_ver", return_value=("13.5.0", ("", "", ""), "")):
        hw_mps_no_bf16 = detect_backend("mps", torch_mod=t_mps, env={})
    assert resolve_torch_dtype("auto", {"torch_dtype": "bfloat16"}, hw_mps_no_bf16) == torch.float16
    assert resolve_torch_dtype("bf16", {}, hw_mps_no_bf16) == torch.float16
    assert resolve_torch_dtype("auto", {"torch_dtype": "float32"}, hw_mps_no_bf16) == torch.float32
    assert resolve_torch_dtype("auto", {}, hw_mps_no_bf16) == torch.float16

    # Even if is_bf16_supported() returns True (PyTorch >= 2.3 emulation default), sm_75 guards to FP16
    hw_turing = detect_backend(
        "cuda",
        torch_mod=_mock_torch(cuda_available=True, hip_version=None, capability=(7, 5), bf16_supported=True),
        env={},
    )
    assert resolve_torch_dtype("bf16", {}, hw_turing) == torch.float16
    assert resolve_torch_dtype("auto", {"torch_dtype": "bfloat16"}, hw_turing) == torch.float16

    hw_rocm = detect_backend(
        "auto",
        torch_mod=_mock_torch(cuda_available=True, hip_version="6.3", gcn_arch="gfx1151", bf16_supported=True),
        env={},
    )
    assert resolve_torch_dtype("auto", {}, hw_rocm) == torch.bfloat16

    # SDPA causal / non-causal / masked parity + RuntimeError fallback to manual math
    g = torch.Generator().manual_seed(42)
    q = torch.randn(1, 2, 5, 8, generator=g, dtype=torch.float32)
    k = torch.randn(1, 2, 5, 8, generator=g, dtype=torch.float32)
    v = torch.randn(1, 2, 5, 8, generator=g, dtype=torch.float32)
    ref_causal = _sdpa_manual_math(q, k, v, is_causal=True, scale=8 ** -0.5)
    got_causal = sdpa_dispatch(q, k, v, is_causal=True, scale=8 ** -0.5, backend=hw_cpu)
    assert torch.allclose(got_causal, ref_causal, atol=1e-5, rtol=1e-5)

    # Force SDPA RuntimeError to verify clean fallback
    with patch("torch.nn.functional.scaled_dot_product_attention", side_effect=RuntimeError("mock kernel unsupported")):
        got_fb = sdpa_dispatch(q, k, v, is_causal=True, scale=8 ** -0.5, backend=hw_cpu)
    assert torch.allclose(got_fb, ref_causal, atol=1e-5, rtol=1e-5)

    mask = torch.zeros((5, 5), dtype=torch.float32)
    mask[0, 1:] = torch.finfo(torch.float32).min
    ref_masked = _sdpa_manual_math(q, k, v, attn_mask=mask, scale=8 ** -0.5)
    got_masked = sdpa_dispatch(q, k, v, attn_mask=mask, scale=8 ** -0.5, backend=hw_cpu)
    assert torch.allclose(got_masked, ref_masked, atol=1e-5, rtol=1e-5)


def test_cpu_forward_generate_kv_parity_dense_and_deepseek() -> None:
    if not HAS_TORCH:
        _skip("torch not installed")
        return
    from agnos.model_deepseek_moe import AgnosDeepSeekMoE
    from agnos.model_universal_dense import AgnosUniversalDense
    from tests.test_universal_loader import (
        _assert_kv_cache_parity,
        _make_deepseek_state_dict,
        _make_dense_state_dict,
    )

    dense_cfg = {
        "model_type": "llama",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
    }
    m_dense = AgnosUniversalDense.from_state_dict(
        dense_cfg, _make_dense_state_dict(dense_cfg, seed=21), device="cpu", max_seq_len=64, dtype_mode="fp32"
    )
    assert m_dense.hardware_backend_name == "cpu"
    assert m_dense.use_hip_bf16 is False
    _assert_kv_cache_parity(m_dense, [1, 3, 7, 11], steps=4, atol=1e-4)
    _, _, _, _, meta_d = m_dense.generate([[1, 3, 7]], max_new=2, eos_id=-1)
    assert meta_d["hardware_backend"] == "cpu"

    ds_cfg = {
        "model_type": "deepseek_v3",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 40,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "kv_lora_rank": 12,
        "q_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 8,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "scoring_func": "sigmoid",
        "max_position_embeddings": 64,
    }
    m_ds = AgnosDeepSeekMoE.from_state_dict(
        ds_cfg, _make_deepseek_state_dict(ds_cfg, seed=22), device="cpu", max_seq_len=64, dtype_mode="fp32"
    )
    assert m_ds.hardware_backend_name == "cpu"
    assert m_ds.use_hip_bf16 is False
    _assert_kv_cache_parity(m_ds, [1, 4, 9, 12], steps=4, atol=1e-4)
    _, _, _, _, meta_ds = m_ds.generate([[1, 4, 9]], max_new=2, eos_id=-1)
    assert meta_ds["hardware_backend"] == "cpu"


def test_load_model_explicit_cpu_roundtrip() -> None:
    if not (HAS_TORCH and HAS_SAFETENSORS):
        _skip("torch or safetensors not installed")
        return
    from agnos.loader import load_model
    from tests.test_universal_loader import _assert_kv_cache_parity, _make_dense_state_dict

    cfg = {
        "model_type": "qwen3",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "qk_norm": True,
        "torch_dtype": "float32",
    }
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        _st_save_file(_make_dense_state_dict(cfg, seed=31), str(d / "model.safetensors"))
        model, info = load_model(d, device="cpu", max_seq_len=64, dtype_mode="fp32", print_banner=False)
        assert info["hardware_backend"] == "cpu"
        assert info["active_dtype"] == "fp32"
        _assert_kv_cache_parity(model, [2, 4, 6, 8], steps=4, atol=1e-4)


if __name__ == "__main__":
    test_backend_module_compiles_and_is_clean()
    test_detect_rocm_backends_and_hip_fallback()
    test_detect_cuda_mps_cpu_and_error_cases()
    test_loader_kernel_dispatch_across_backends()
    test_server_device_flag_and_health_hardware_backend()
    if HAS_TORCH:
        test_dtype_guards_and_sdpa_fallback()
        test_cpu_forward_generate_kv_parity_dense_and_deepseek()
        if HAS_SAFETENSORS:
            test_load_model_explicit_cpu_roundtrip()
        print("HARDWARE_BACKEND_TESTS_OK (torch=enabled)")
    else:
        print("HARDWARE_BACKEND_TESTS_OK (cpu_only; torch_tests=skipped)")
