"""Unit tests for the Universal config.json loader, dense GQA runner, and DeepSeek MLA+MoE runner.

CPU-only tests (registry dispatch, inspect_model_dir, KV-cache footprint math, backend selection,
and server CLI integration) always run without external dependencies. Real forward-pass,
4-step greedy generation, and KV-cache parity tests run whenever `torch` is installed (and
safetensors round-trip tests run when both `torch` and `safetensors` are installed); otherwise
they are cleanly skipped with zero failure so minimal CPU CI runners stay green.
"""
from __future__ import annotations

import inspect
import json
import os
import pathlib
import py_compile
import sys
import tempfile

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


def _write_cfg(tmpdir: pathlib.Path, cfg: dict, pack_meta: dict | None = None) -> pathlib.Path:
    tmpdir.mkdir(parents=True, exist_ok=True)
    (tmpdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if pack_meta is not None:
        (tmpdir / "PACK_DONE.json").write_text(json.dumps(pack_meta), encoding="utf-8")
    return tmpdir


# ---------------------------------------------------------------------------
# CPU-only tests (always run)
# ---------------------------------------------------------------------------

def test_registry_all_model_types() -> None:
    from agnos.loader import RUNNER_REGISTRY, inspect_model_dir

    expected = {
        "muse_glimmer": ("muse_glimmer", "AgnosGlimmerQ4"),
        "llama": ("universal_dense", "AgnosUniversalDense"),
        "mistral": ("universal_dense", "AgnosUniversalDense"),
        "qwen2": ("universal_dense", "AgnosUniversalDense"),
        "qwen3": ("universal_dense", "AgnosUniversalDense"),
        "gemma2": ("universal_dense", "AgnosUniversalDense"),
        "gemma3": ("universal_dense", "AgnosUniversalDense"),
        "gemma3_text": ("universal_dense", "AgnosUniversalDense"),
        "gemma4": ("universal_dense", "AgnosUniversalDense"),
        "phi3": ("universal_dense", "AgnosUniversalDense"),
        "deepseek_v2": ("deepseek_moe", "AgnosDeepSeekMoE"),
        "deepseek_v3": ("deepseek_moe", "AgnosDeepSeekMoE"),
        "deepseek_v4": ("deepseek_moe", "AgnosDeepSeekMoE"),
        "qwen4": ("qwen4", "AgnosQwen4_35B"),
        "qwen4_moe": ("qwen4", "AgnosQwen4_35B"),
    }
    assert set(expected.keys()).issubset(set(RUNNER_REGISTRY.keys()))

    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)
        for mt, (exp_family, exp_cls) in expected.items():
            cfg = {
                "model_type": mt,
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 1024,
                "torch_dtype": "bfloat16",
            }
            if mt.startswith("deepseek_"):
                cfg.update({
                    "kv_lora_rank": 32,
                    "qk_nope_head_dim": 32,
                    "qk_rope_head_dim": 16,
                    "v_head_dim": 32,
                })
            mdir = _write_cfg(base / mt, cfg)
            info = inspect_model_dir(mdir, seq_len=128, batch_size=1)
            assert info["arch_family"] == exp_family, (mt, info)
            assert info["runner_class"] == exp_cls, (mt, info)
            assert info["model_type"] == mt
            assert info["kv_cache_bytes_estimate"] > 0
            assert info["weight_precision"] == "bf16"
            assert info["kernel_backend"] in {
                "bf16_gemv_gfx1151",
                "triton_w4_dense",
                "triton_fp8_moe",
                "triton_q2_moe",
                "torch_fallback",
            }


def test_architectures_fallback_and_overrides() -> None:
    from agnos.loader import describe_registry, inspect_model_dir

    assert len(describe_registry()) >= 15

    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)

        # 1. Missing model_type resolved via architectures list
        d1 = _write_cfg(base / "arch_fb", {
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 512,
        })
        info1 = inspect_model_dir(d1)
        assert info1["arch_family"] == "universal_dense"
        assert info1["runner_class"] == "AgnosUniversalDense"

        # 2. Nested Gemma3 text_config
        d2 = _write_cfg(base / "gemma3_mm", {
            "architectures": ["Gemma3ForConditionalGeneration"],
            "model_type": "gemma3",
            "text_config": {
                "model_type": "gemma3_text",
                "hidden_size": 256,
                "num_hidden_layers": 6,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "sliding_window": 128,
                "vocab_size": 1000,
            },
        })
        info2 = inspect_model_dir(d2, seq_len=1024)
        assert info2["arch_family"] == "universal_dense"
        assert info2["num_hidden_layers"] == 6
        assert info2["hidden_size"] == 256
        assert info2["kv_compression_ratio"] > 1.0  # sliding window + GQA

        # 3. PACK_DONE.json routes Qwen4 to AgnosQwen4Q2 and Glimmer to AgnosGlimmerQ4 (w4a16)
        d3 = _write_cfg(base / "qwen4_q2", {
            "model_type": "qwen4",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
        }, pack_meta={"model_type": "qwen4", "format": "q2_g64"})
        info3 = inspect_model_dir(d3)
        assert info3["runner_class"] == "AgnosQwen4Q2"
        assert info3["weight_precision"] == "q2_g64"

        d4 = _write_cfg(base / "glimmer_q4", {
            "model_type": "muse_glimmer",
            "hidden_size": 6656,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
        }, pack_meta={"model_type": "muse_glimmer", "format": "w4a16"})
        info4 = inspect_model_dir(d4)
        assert info4["runner_class"] == "AgnosGlimmerQ4"
        assert info4["weight_precision"] == "w4a16"
        assert info4["supports_vision"] is True and info4["supports_dflash2"] is True

        # 4. Explicit arch override works; unknown raises ValueError
        info_ov = inspect_model_dir(d1, arch_override="deepseek_moe")
        assert info_ov["arch_family"] == "deepseek_moe"
        assert info_ov["runner_class"] == "AgnosDeepSeekMoE"

        d_bad = _write_cfg(base / "unknown_arch", {"model_type": "nonexistent_transformer_99"})
        try:
            inspect_model_dir(d_bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for unsupported model_type")


def test_kv_cache_footprint_and_mla_compression() -> None:
    from agnos.loader import inspect_model_dir

    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)
        # DeepSeek-V3 style MLA dimensions
        d_ds = _write_cfg(base / "ds_v3", {
            "model_type": "deepseek_v3",
            "hidden_size": 7168,
            "num_hidden_layers": 61,
            "num_attention_heads": 128,
            "num_key_value_heads": 128,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "quantization_config": {"quant_method": "fp8"},
        })
        info = inspect_model_dir(d_ds, seq_len=4096, batch_size=1, kv_dtype_bytes=2)
        assert info["kv_cache_mode"] == "mla_latent"
        assert info["weight_precision"] == "fp8"
        # 128 * (128+64+128) = 40960 vs (512+64) = 576 -> 71.11x reduction
        expected_bytes = 61 * 4096 * (512 + 64) * 2
        assert info["kv_cache_bytes_estimate"] == expected_bytes
        assert info["kv_compression_ratio"] > 70.0


def test_backend_selection_logic() -> None:
    from agnos.loader import RUNNER_REGISTRY, select_kernel_backend

    spec_dense = RUNNER_REGISTRY["llama"]
    spec_ds = RUNNER_REGISTRY["deepseek_v3"]

    old_env = os.environ.pop("AGNOS_BACKEND", None)
    try:
        assert select_kernel_backend(spec_dense, "bf16", backend_hint="torch_fallback") == "torch_fallback"
        assert select_kernel_backend(spec_dense, "bf16", backend_hint="bf16_gemv_gfx1151") == "bf16_gemv_gfx1151"
        assert select_kernel_backend(spec_ds, "fp8", backend_hint="triton_fp8_moe") == "triton_fp8_moe"
        os.environ["AGNOS_BACKEND"] = "triton_w4_dense"
        assert select_kernel_backend(spec_dense, "w4a16") == "triton_w4_dense"
        try:
            select_kernel_backend(spec_dense, "bf16", backend_hint="bogus_backend")
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for invalid backend hint")
    finally:
        if old_env is None:
            os.environ.pop("AGNOS_BACKEND", None)
        else:
            os.environ["AGNOS_BACKEND"] = old_env


def test_server_arch_flag_and_new_modules_opsec() -> None:
    import agnos.server as srv

    sig = inspect.signature(srv.create_server)
    assert "arch" in sig.parameters
    assert sig.parameters["arch"].default == "auto"

    for rel in ("agnos/loader.py", "agnos/model_universal_dense.py", "agnos/model_deepseek_moe.py"):
        p = ROOT / rel
        assert p.is_file(), f"Missing module: {rel}"
        py_compile.compile(str(p), doraise=True)
        src = p.read_text(encoding="utf-8")
        assert ("weights_only" + "=False") not in src


# ---------------------------------------------------------------------------
# Synthetic weight builders (used when torch is installed)
# ---------------------------------------------------------------------------

def _make_dense_state_dict(cfg: dict, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    mt = cfg["model_type"]
    V = cfg["vocab_size"]
    D = cfg["hidden_size"]
    I = cfg["intermediate_size"]
    L = cfg["num_hidden_layers"]
    Hq = cfg["num_attention_heads"]
    Hkv = cfg.get("num_key_value_heads", Hq)
    Dh = cfg.get("head_dim", D // Hq)
    is_gemma = mt in ("gemma2", "gemma3", "gemma3_text", "gemma4")
    has_qkv_bias = bool(cfg.get("attention_bias", mt == "qwen2"))
    has_o_bias = bool(cfg.get("o_proj_bias", False))
    has_qk_norm = bool(cfg.get("qk_norm", mt in ("qwen3", "gemma3", "gemma3_text", "gemma4")))
    fused_phi3 = (mt == "phi3")

    def _w(shape):
        return torch.randn(shape, generator=g, dtype=torch.float32) * 0.08

    def _norm(dim):
        return torch.zeros(dim, dtype=torch.float32) if is_gemma else (torch.ones(dim, dtype=torch.float32) + torch.randn(dim, generator=g) * 0.05)

    sd = {
        "model.embed_tokens.weight": _w((V, D)),
        "model.norm.weight": _norm(D),
    }
    if not cfg.get("tie_word_embeddings", is_gemma):
        sd["lm_head.weight"] = _w((V, D))

    for i in range(L):
        p = f"model.layers.{i}"
        sd[f"{p}.input_layernorm.weight"] = _norm(D)
        sd[f"{p}.post_attention_layernorm.weight"] = _norm(D)
        if is_gemma:
            sd[f"{p}.pre_feedforward_layernorm.weight"] = _norm(D)
            sd[f"{p}.post_feedforward_layernorm.weight"] = _norm(D)

        if fused_phi3:
            sd[f"{p}.self_attn.qkv_proj.weight"] = _w(((Hq + 2 * Hkv) * Dh, D))
            sd[f"{p}.mlp.gate_up_proj.weight"] = _w((2 * I, D))
        else:
            sd[f"{p}.self_attn.q_proj.weight"] = _w((Hq * Dh, D))
            sd[f"{p}.self_attn.k_proj.weight"] = _w((Hkv * Dh, D))
            sd[f"{p}.self_attn.v_proj.weight"] = _w((Hkv * Dh, D))
            if has_qkv_bias:
                sd[f"{p}.self_attn.q_proj.bias"] = _w((Hq * Dh,))
                sd[f"{p}.self_attn.k_proj.bias"] = _w((Hkv * Dh,))
                sd[f"{p}.self_attn.v_proj.bias"] = _w((Hkv * Dh,))
            sd[f"{p}.mlp.gate_proj.weight"] = _w((I, D))
            sd[f"{p}.mlp.up_proj.weight"] = _w((I, D))

        sd[f"{p}.self_attn.o_proj.weight"] = _w((D, Hq * Dh))
        if has_o_bias:
            sd[f"{p}.self_attn.o_proj.bias"] = _w((D,))
        if has_qk_norm:
            sd[f"{p}.self_attn.q_norm.weight"] = _norm(Dh)
            sd[f"{p}.self_attn.k_norm.weight"] = _norm(Dh)
        sd[f"{p}.mlp.down_proj.weight"] = _w((D, I))
    return sd


def _make_deepseek_state_dict(cfg: dict, seed: int = 7) -> dict:
    g = torch.Generator().manual_seed(seed)
    V = cfg["vocab_size"]
    D = cfg["hidden_size"]
    I_dense = cfg["intermediate_size"]
    I_moe = cfg["moe_intermediate_size"]
    L = cfg["num_hidden_layers"]
    H = cfg["num_attention_heads"]
    kv_rank = cfg["kv_lora_rank"]
    q_rank = cfg.get("q_lora_rank")
    d_nope = cfg["qk_nope_head_dim"]
    d_rope = cfg["qk_rope_head_dim"]
    d_v = cfg["v_head_dim"]
    n_exp = cfg["n_routed_experts"]
    n_shared = cfg.get("n_shared_experts") or 0
    first_dense = cfg.get("first_k_dense_replace", 0)
    use_bias = cfg.get("scoring_func") == "sigmoid"

    def _w(shape):
        return torch.randn(shape, generator=g, dtype=torch.float32) * 0.08

    sd = {
        "model.embed_tokens.weight": _w((V, D)),
        "model.norm.weight": torch.ones(D, dtype=torch.float32) + torch.randn(D, generator=g) * 0.05,
        "lm_head.weight": _w((V, D)),
    }
    for i in range(L):
        p = f"model.layers.{i}"
        sd[f"{p}.input_layernorm.weight"] = torch.ones(D, dtype=torch.float32)
        sd[f"{p}.post_attention_layernorm.weight"] = torch.ones(D, dtype=torch.float32)

        if q_rank:
            sd[f"{p}.self_attn.q_a_proj.weight"] = _w((q_rank, D))
            sd[f"{p}.self_attn.q_a_layernorm.weight"] = torch.ones(q_rank, dtype=torch.float32)
            sd[f"{p}.self_attn.q_b_proj.weight"] = _w((H * (d_nope + d_rope), q_rank))
        else:
            sd[f"{p}.self_attn.q_proj.weight"] = _w((H * (d_nope + d_rope), D))

        sd[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = _w((kv_rank + d_rope, D))
        sd[f"{p}.self_attn.kv_a_layernorm.weight"] = torch.ones(kv_rank, dtype=torch.float32)
        sd[f"{p}.self_attn.kv_b_proj.weight"] = _w((H * (d_nope + d_v), kv_rank))
        sd[f"{p}.self_attn.o_proj.weight"] = _w((D, H * d_v))

        if i < first_dense:
            sd[f"{p}.mlp.gate_proj.weight"] = _w((I_dense, D))
            sd[f"{p}.mlp.up_proj.weight"] = _w((I_dense, D))
            sd[f"{p}.mlp.down_proj.weight"] = _w((D, I_dense))
        else:
            sd[f"{p}.mlp.gate.weight"] = _w((n_exp, D))
            if use_bias:
                sd[f"{p}.mlp.gate.e_score_correction_bias"] = torch.randn(n_exp, generator=g, dtype=torch.float32) * 0.05
            for e in range(n_exp):
                ep = f"{p}.mlp.experts.{e}"
                sd[f"{ep}.gate_proj.weight"] = _w((I_moe, D))
                sd[f"{ep}.up_proj.weight"] = _w((I_moe, D))
                sd[f"{ep}.down_proj.weight"] = _w((D, I_moe))
            if n_shared > 0:
                sd[f"{p}.mlp.shared_experts.gate_proj.weight"] = _w((n_shared * I_moe, D))
                sd[f"{p}.mlp.shared_experts.up_proj.weight"] = _w((n_shared * I_moe, D))
                sd[f"{p}.mlp.shared_experts.down_proj.weight"] = _w((D, n_shared * I_moe))
    return sd


def _assert_kv_cache_parity(model, prompt: list[int], steps: int = 4, atol: float = 1e-4) -> list[int]:
    """Compare cached incremental decode against full uncached recompute across `steps` greedy tokens."""
    cache = model.init_kv_cache(1, max_seq_len=len(prompt) + steps + 2)
    inp = torch.tensor([prompt], dtype=torch.long)

    logits_cached = model.forward(inp, kv_cache=cache, start_pos=0)
    logits_full = model.forward(inp, kv_cache=None, start_pos=0)
    assert torch.allclose(logits_cached, logits_full, atol=atol, rtol=atol), (
        f"Prefill mismatch max={float((logits_cached - logits_full).abs().max()):.6e}"
    )

    seq = list(prompt)
    next_tok = int(logits_cached[0, -1].argmax().item())
    gen_cached = [next_tok]
    seq.append(next_tok)

    for _ in range(steps - 1):
        lc = model.forward(torch.tensor([[next_tok]], dtype=torch.long), kv_cache=cache, start_pos=cache[0].kv_len)
        lf = model.forward(torch.tensor([seq], dtype=torch.long), kv_cache=None, start_pos=0)
        diff = float((lc[0, -1] - lf[0, -1]).abs().max().item())
        assert diff < atol, f"KV decode step mismatch max={diff:.6e}"
        tok_c = int(lc[0, -1].argmax().item())
        tok_f = int(lf[0, -1].argmax().item())
        assert tok_c == tok_f, f"Greedy token divergence: cached={tok_c} vs full={tok_f}"
        gen_cached.append(tok_c)
        seq.append(tok_c)
        next_tok = tok_c

    # Verify generate() API matches step-by-step greedy decode
    gens, _tp, _tg, total_new, _meta = model.generate([prompt], max_new=steps, eos_id=-1)
    assert total_new == steps
    assert gens[0] == gen_cached, f"generate() mismatch: {gens[0]} vs {gen_cached}"
    return gen_cached


# ---------------------------------------------------------------------------
# Real PyTorch forward + greedy generate + KV-cache parity tests
# ---------------------------------------------------------------------------

def test_llama_dense_gqa_forward_generate_and_kv_parity() -> None:
    if not HAS_TORCH:
        _skip("torch not installed")
        return
    from agnos.model_universal_dense import AgnosUniversalDense

    cfg = {
        "model_type": "llama",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "max_position_embeddings": 64,
    }
    model = AgnosUniversalDense.from_state_dict(cfg, _make_dense_state_dict(cfg, seed=1), device="cpu", max_seq_len=64, dtype_mode="fp32")
    out = _assert_kv_cache_parity(model, [1, 5, 12, 7, 3], steps=4, atol=1e-4)
    assert len(out) == 4


def test_qwen2_and_qwen3_qknorm_kv_parity() -> None:
    if not HAS_TORCH:
        _skip("torch not installed")
        return
    from agnos.model_universal_dense import AgnosUniversalDense

    for mt, extra in (
        ("qwen2", {"attention_bias": True}),
        ("qwen3", {"qk_norm": True, "attention_bias": False}),
    ):
        cfg = {
            "model_type": mt,
            "vocab_size": 48,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 64,
            **extra,
        }
        model = AgnosUniversalDense.from_state_dict(cfg, _make_dense_state_dict(cfg, seed=2), device="cpu", max_seq_len=64, dtype_mode="fp32")
        out = _assert_kv_cache_parity(model, [2, 8, 4, 15], steps=4, atol=1e-4)
        assert len(out) == 4


def test_gemma2_centered_norm_sliding_window_kv_parity() -> None:
    if not HAS_TORCH:
        _skip("torch not installed")
        return
    from agnos.model_universal_dense import AgnosUniversalDense

    cfg = {
        "model_type": "gemma2",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "sliding_window": 3,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
        "query_pre_attn_scalar": 8,
        "tie_word_embeddings": True,
        "max_position_embeddings": 64,
    }
    model = AgnosUniversalDense.from_state_dict(cfg, _make_dense_state_dict(cfg, seed=3), device="cpu", max_seq_len=64, dtype_mode="fp32")
    assert model.cfg.centered_rmsnorm is True
    assert model.layers[0].is_sliding is True
    assert model.layers[1].is_sliding is False
    # Prompt length 5 > sliding_window=3 so sliding-window wrap is exercised on both prefill & decode
    out = _assert_kv_cache_parity(model, [1, 9, 3, 21, 14], steps=4, atol=1e-4)
    assert len(out) == 4


def test_phi3_fused_qkv_gate_up_kv_parity() -> None:
    if not HAS_TORCH:
        _skip("torch not installed")
        return
    from agnos.model_universal_dense import AgnosUniversalDense

    cfg = {
        "model_type": "phi3",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
    }
    model = AgnosUniversalDense.from_state_dict(cfg, _make_dense_state_dict(cfg, seed=4), device="cpu", max_seq_len=64, dtype_mode="fp32")
    out = _assert_kv_cache_parity(model, [3, 6, 9, 12], steps=4, atol=1e-4)
    assert len(out) == 4


def test_deepseek_v3_mla_moe_forward_generate_and_kv_parity() -> None:
    if not HAS_TORCH:
        _skip("torch not installed")
        return
    from agnos.model_deepseek_moe import AgnosDeepSeekMoE

    cfg = {
        "model_type": "deepseek_v3",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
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
        "moe_layer_freq": 1,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "n_group": 2,
        "topk_group": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "max_position_embeddings": 64,
    }
    model = AgnosDeepSeekMoE.from_state_dict(cfg, _make_deepseek_state_dict(cfg, seed=5), device="cpu", max_seq_len=64, dtype_mode="fp32")
    assert model.layers[0].is_moe is False
    assert model.layers[1].is_moe is True

    # Confirm compressed latent KV cache dimensions
    cache = model.init_kv_cache(1, max_seq_len=16)
    assert tuple(cache[0].c_kv.shape) == (1, 16, 12)
    assert tuple(cache[0].k_pe.shape) == (1, 16, 4)

    out = _assert_kv_cache_parity(model, [1, 4, 11, 20, 6], steps=4, atol=1e-4)
    assert len(out) == 4


def test_deepseek_v2_direct_q_softmax_kv_parity() -> None:
    if not HAS_TORCH:
        _skip("torch not installed")
        return
    from agnos.model_deepseek_moe import AgnosDeepSeekMoE

    cfg = {
        "model_type": "deepseek_v2",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 40,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "kv_lora_rank": 10,
        "q_lora_rank": None,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 8,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 0,
        "scoring_func": "softmax",
        "norm_topk_prob": False,
        "max_position_embeddings": 64,
    }
    model = AgnosDeepSeekMoE.from_state_dict(cfg, _make_deepseek_state_dict(cfg, seed=6), device="cpu", max_seq_len=64, dtype_mode="fp32")
    out = _assert_kv_cache_parity(model, [2, 7, 13, 9], steps=4, atol=1e-4)
    assert len(out) == 4


def test_real_world_edge_cases_from_inspection() -> None:
    """Regression tests for edge cases uncovered against real HuggingFace checkpoints."""
    from agnos.loader import inspect_model_dir

    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)

        # 1. ministral3 routes to universal_dense and preserves is_causal=False
        d_m3 = _write_cfg(base / "ministral3_dec", {
            "model_type": "ministral3",
            "architectures": ["NemotronForDecision"],
            "hidden_size": 4096,
            "num_hidden_layers": 34,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 131072,
            "is_causal": False,
            "torch_dtype": "bfloat16",
            "rope_parameters": {
                "rope_type": "yarn",
                "factor": 16.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "rope_theta": 5000000.0,
            },
        })
        info_m3 = inspect_model_dir(d_m3, seq_len=4096)
        assert info_m3["arch_family"] == "universal_dense"
        assert info_m3["runner_class"] == "AgnosUniversalDense"
        assert info_m3["is_causal"] is False
        assert info_m3["kv_compression_ratio"] == 4.0

        # 2. DFlash2DraftModel is rejected even though model_type='qwen3'
        d_df = _write_cfg(base / "dflash2", {
            "model_type": "qwen3",
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2048,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "vocab_size": 32000,
        })
        try:
            inspect_model_dir(d_df)
        except ValueError as exc:
            assert "AGNOS_DFLASH2_DIR" in str(exc)
        else:
            raise AssertionError("Expected ValueError for DFlash2DraftModel")

        # 3. PACK_DONE.json-only directory (no config.json) populates dimensions & KV bytes
        d_pack_only = base / "glimmer_pack_only"
        d_pack_only.mkdir(parents=True, exist_ok=True)
        (d_pack_only / "PACK_DONE.json").write_text(json.dumps({
            "model_type": "muse_glimmer",
            "format": "w4a16",
            "num_hidden_layers": 52,
            "hidden_size": 6656,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 202048,
            "sliding_window": 2048,
        }), encoding="utf-8")
        info_po = inspect_model_dir(d_pack_only, seq_len=4096)
        assert info_po["num_hidden_layers"] == 52
        assert info_po["hidden_size"] == 6656
        assert info_po["vocab_size"] == 202048
        assert info_po["kv_cache_bytes_estimate"] > 0

        # 4. modelopt MXFP8 DeepSeek-V4 without kv_lora_rank avoids bogus 576x estimate + sets loader_note
        d_v4 = _write_cfg(base / "ds_v4_native", {
            "model_type": "deepseek_v4",
            "architectures": ["DeepseekV4ForCausalLM"],
            "hidden_size": 4096,
            "num_hidden_layers": 43,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "vocab_size": 129280,
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "MXFP8"},
        })
        info_v4 = inspect_model_dir(d_v4, seq_len=4096)
        assert info_v4["weight_precision"] == "mxfp8"
        assert info_v4["kv_compression_ratio"] == 64.0
        assert "kv_lora_rank" in info_v4["loader_note"]

        # 5. EXL3 quantization detected and flagged via loader_note
        d_exl3 = _write_cfg(base / "qwen4_exl3", {
            "model_type": "qwen4_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "quantization_config": {"quant_method": "exl3", "bits": 3},
        })
        info_exl3 = inspect_model_dir(d_exl3, seq_len=4096)
        assert info_exl3["weight_precision"] == "exl3"
        assert "EXL3" in info_exl3["loader_note"]


def test_yarn_mscale_and_deepseek_v4_rejection_torch() -> None:
    if not HAS_TORCH:
        _skip("torch not installed")
        return
    import math
    from agnos.loader import load_model
    from agnos.model_deepseek_moe import DeepSeekMoEConfig, _build_mla_rope_tables
    from agnos.model_universal_dense import UniversalDenseConfig, _LazyWeightStore, _build_rope_tables

    # 1. Dense YaRN honors mscale/mscale_all_dim
    cos, _sin, rot_dim = _build_rope_tables(
        max_seq_len=16,
        head_dim=32,
        base=5000000.0,
        device=torch.device("cpu"),
        rope_scaling={
            "rope_type": "yarn",
            "factor": 16.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 16384,
        },
    )
    assert rot_dim == 32
    assert abs(float(cos[0, 0, 0, 0].item()) - 1.0) < 1e-6

    # 2. DeepSeek-V3 YaRN multiplies attention softmax scale by mscale_all_dim**2 (HF parity)
    ds_cos, _ds_sin, ds_mscale = _build_mla_rope_tables(
        max_seq_len=16,
        rope_dim=64,
        base=10000.0,
        device=torch.device("cpu"),
        rope_scaling={
            "rope_type": "yarn",
            "factor": 40.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 4096,
        },
    )
    expected_m = 0.1 * 1.0 * math.log(40.0) + 1.0
    assert abs(ds_mscale - expected_m) < 1e-6, (ds_mscale, expected_m)
    assert abs(ds_mscale * ds_mscale - expected_m * expected_m) < 1e-6
    assert abs(float(ds_cos[0, 0].item()) - 1.0) < 1e-6

    # 3. Gemma-3 minimal multimodal text_config defaults
    g3 = UniversalDenseConfig.from_dict({
        "model_type": "gemma3",
        "text_config": {"model_type": "gemma3_text", "num_hidden_layers": 34, "hidden_size": 2304, "intermediate_size": 9216},
    })
    assert g3.num_attention_heads == 8 and g3.num_key_value_heads == 4
    assert g3.head_dim == 256 and g3.vocab_size == 262208
    assert g3.rope_theta == 1000000.0 and g3.rope_local_base_freq == 10000.0

    # 4. Real Phi-3.5-style longrope layout: original_max_position_embeddings at top level,
    #    max_position_embeddings=131072, short_factor used when max_seq_len <= orig_max,
    #    and attn_mscale uses sqrt(1 + ln(max_pos/orig) / ln(orig)) (~1.1902 for 131072/4096)
    phi_cfg = UniversalDenseConfig.from_dict({
        "model_type": "phi3",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 128,
        "original_max_position_embeddings": 4096,
        "max_position_embeddings": 131072,
        "rope_scaling": {
            "type": "longrope",
            "short_factor": [1.0, 1.0, 1.0, 1.0],
            "long_factor": [2.0, 2.0, 2.0, 2.0],
        },
    })
    assert phi_cfg.rope_scaling["original_max_position_embeddings"] == 4096
    cos_lr, _sin_lr, _ = _build_rope_tables(
        max_seq_len=64,
        head_dim=8,
        base=10000.0,
        device=torch.device("cpu"),
        rope_scaling=phi_cfg.rope_scaling,
        max_position_embeddings=phi_cfg.max_position_embeddings,
    )
    expected_lr = math.sqrt(1.0 + math.log(131072.0 / 4096.0) / math.log(4096.0))
    assert abs(float(cos_lr[0, 0, 0, 0].item()) - expected_lr) < 1e-5, (float(cos_lr[0, 0, 0, 0].item()), expected_lr)

    try:
        _build_rope_tables(16, 8, 10000.0, torch.device("cpu"), rope_scaling={"rope_type": "mystery_rope"})
    except ValueError as exc:
        assert "mystery_rope" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unknown rope_type")

    # 5. _LazyWeightStore rejects non-float quantized tensors
    store = _LazyWeightStore(state_dict={"model.embed_tokens.weight": torch.zeros((4, 4), dtype=torch.int8)})
    try:
        store.get("embed_tokens.weight", torch.device("cpu"), torch.float32)
    except ValueError as exc:
        assert "quantized" in str(exc).lower()
    else:
        raise AssertionError("Expected ValueError for int8 tensor in AgnosUniversalDense")

    # 6. load_model refuses is_causal=False and quantized dense checkpoints
    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)
        d_nc = _write_cfg(base / "noncausal", {
            "model_type": "ministral3",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 64,
            "is_causal": False,
        })
        try:
            load_model(d_nc, device="cpu")
        except ValueError as exc:
            assert "non-causal" in str(exc).lower()
        else:
            raise AssertionError("Expected ValueError for non-causal model in load_model")

        d_q = _write_cfg(base / "dense_fp8", {
            "model_type": "mistral",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 64,
            "quantization_config": {"quant_method": "fp8"},
        })
        try:
            load_model(d_q, device="cpu")
        except ValueError as exc:
            assert "bf16/fp16/fp32" in str(exc).lower()
        else:
            raise AssertionError("Expected ValueError for quantized dense model in load_model")

    # 7. DeepSeek-V4 native config without kv_lora_rank raises clear ValueError
    try:
        DeepSeekMoEConfig.from_dict({
            "model_type": "deepseek_v4",
            "hidden_size": 4096,
            "num_hidden_layers": 43,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "vocab_size": 129280,
        })
    except ValueError as exc:
        assert "kv_lora_rank" in str(exc)
    else:
        raise AssertionError("Expected ValueError for native DeepSeek-V4 config without kv_lora_rank")


def test_safetensors_auto_load_roundtrip() -> None:
    if not (HAS_TORCH and HAS_SAFETENSORS):
        _skip("torch or safetensors not installed")
        return
    from agnos.loader import load_model

    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)

        llama_cfg = {
            "model_type": "llama",
            "vocab_size": 48,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "torch_dtype": "float32",
        }
        d_l = _write_cfg(base / "tiny_llama", llama_cfg)
        _st_save_file(_make_dense_state_dict(llama_cfg, seed=11), str(d_l / "model.safetensors"))
        m_l, info_l = load_model(d_l, device="cpu", max_seq_len=64, dtype_mode="fp32")
        assert info_l["arch_family"] == "universal_dense"
        _assert_kv_cache_parity(m_l, [1, 2, 3, 4], steps=4, atol=1e-4)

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
            "torch_dtype": "float32",
        }
        d_ds = _write_cfg(base / "tiny_ds", ds_cfg)
        _st_save_file(_make_deepseek_state_dict(ds_cfg, seed=12), str(d_ds / "model.safetensors"))
        m_ds, info_ds = load_model(d_ds, device="cpu", max_seq_len=64, dtype_mode="fp32")
        assert info_ds["arch_family"] == "deepseek_moe"
        _assert_kv_cache_parity(m_ds, [1, 5, 9, 2], steps=4, atol=1e-4)


if __name__ == "__main__":
    test_registry_all_model_types()
    test_architectures_fallback_and_overrides()
    test_kv_cache_footprint_and_mla_compression()
    test_backend_selection_logic()
    test_server_arch_flag_and_new_modules_opsec()
    test_real_world_edge_cases_from_inspection()
    ran_torch = 0
    if HAS_TORCH:
        test_llama_dense_gqa_forward_generate_and_kv_parity()
        test_qwen2_and_qwen3_qknorm_kv_parity()
        test_gemma2_centered_norm_sliding_window_kv_parity()
        test_phi3_fused_qkv_gate_up_kv_parity()
        test_deepseek_v3_mla_moe_forward_generate_and_kv_parity()
        test_deepseek_v2_direct_q_softmax_kv_parity()
        test_yarn_mscale_and_deepseek_v4_rejection_torch()
        ran_torch = 7
        if HAS_SAFETENSORS:
            test_safetensors_auto_load_roundtrip()
            ran_torch += 1
        print(f"UNIVERSAL_LOADER_TESTS_OK (torch_tests={ran_torch})")
    else:
        print("UNIVERSAL_LOADER_TESTS_OK (cpu_only; torch_tests=skipped)")
