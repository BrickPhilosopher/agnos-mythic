"""agnos/loader.py — Universal HuggingFace config.json Architecture Registry & Auto-Loader.

Reads `config.json` (and optional `PACK_DONE.json`) from any safetensors model directory,
identifies `model_type` / `architectures`, estimates KV-cache memory footprint, selects the
matching Agnos kernel backend, and dispatches cleanly to the native Agnos runner:

  - muse_glimmer                                  -> agnos.model_glimmer_q4.AgnosGlimmerQ4
  - llama, mistral, qwen2, qwen3, gemma2,
    gemma3, gemma3_text, gemma4, phi3             -> agnos.model_universal_dense.AgnosUniversalDense
  - deepseek_v2, deepseek_v3, deepseek_v4         -> agnos.model_deepseek_moe.AgnosDeepSeekMoE
  - qwen4, qwen4_moe                              -> agnos.model_qwen4 / agnos.model_qwen4_q2

This module uses only the Python standard library at import time so config inspection and
registry dispatch work in minimal CPU-only environments without torch, safetensors, or triton.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agnos.backend import (
    HardwareBackend,
    detect_backend,
    dtype_label,
    format_backend_banner,
)


@dataclass(frozen=True)
class RunnerSpec:
    model_type: str
    arch_family: str
    module_path: str
    class_name: str
    packed_module_path: Optional[str] = None
    packed_class_name: Optional[str] = None
    kv_cache_mode: str = "gqa"
    supports_vision: bool = False
    supports_dflash2: bool = False


RUNNER_REGISTRY: Dict[str, RunnerSpec] = {
    # Muse-Glimmer (BF16 / W4A16 + DFlash-2 + vision + modular cache)
    "muse_glimmer": RunnerSpec(
        model_type="muse_glimmer",
        arch_family="muse_glimmer",
        module_path="agnos.model_glimmer_q4",
        class_name="AgnosGlimmerQ4",
        packed_module_path="agnos.model_glimmer_q4",
        packed_class_name="AgnosGlimmerQ4",
        kv_cache_mode="gqa_sliding",
        supports_vision=True,
        supports_dflash2=True,
    ),
    # Universal dense GQA / MHA transformer family
    "llama": RunnerSpec(
        model_type="llama",
        arch_family="universal_dense",
        module_path="agnos.model_universal_dense",
        class_name="AgnosUniversalDense",
        kv_cache_mode="gqa",
    ),
    "mistral": RunnerSpec(
        model_type="mistral",
        arch_family="universal_dense",
        module_path="agnos.model_universal_dense",
        class_name="AgnosUniversalDense",
        kv_cache_mode="gqa_sliding",
    ),
    "ministral3": RunnerSpec(
        model_type="ministral3",
        arch_family="universal_dense",
        module_path="agnos.model_universal_dense",
        class_name="AgnosUniversalDense",
        kv_cache_mode="gqa",
    ),
    "qwen2": RunnerSpec(
        model_type="qwen2",
        arch_family="universal_dense",
        module_path="agnos.model_universal_dense",
        class_name="AgnosUniversalDense",
        kv_cache_mode="gqa",
    ),
    "qwen3": RunnerSpec(
        model_type="qwen3",
        arch_family="universal_dense",
        module_path="agnos.model_universal_dense",
        class_name="AgnosUniversalDense",
        kv_cache_mode="gqa",
    ),
    "gemma2": RunnerSpec(
        model_type="gemma2",
        arch_family="universal_dense",
        module_path="agnos.model_universal_dense",
        class_name="AgnosUniversalDense",
        kv_cache_mode="gqa_sliding",
    ),
    "gemma3": RunnerSpec(
        model_type="gemma3",
        arch_family="universal_dense",
        module_path="agnos.model_universal_dense",
        class_name="AgnosUniversalDense",
        kv_cache_mode="gqa_sliding",
    ),
    "gemma3_text": RunnerSpec(
        model_type="gemma3_text",
        arch_family="universal_dense",
        module_path="agnos.model_universal_dense",
        class_name="AgnosUniversalDense",
        kv_cache_mode="gqa_sliding",
    ),
    "gemma4": RunnerSpec(
        model_type="gemma4",
        arch_family="universal_dense",
        module_path="agnos.model_universal_dense",
        class_name="AgnosUniversalDense",
        kv_cache_mode="gqa_sliding",
    ),
    "phi3": RunnerSpec(
        model_type="phi3",
        arch_family="universal_dense",
        module_path="agnos.model_universal_dense",
        class_name="AgnosUniversalDense",
        kv_cache_mode="gqa",
    ),
    # DeepSeek MLA + Routed/Shared MoE family
    "deepseek_v2": RunnerSpec(
        model_type="deepseek_v2",
        arch_family="deepseek_moe",
        module_path="agnos.model_deepseek_moe",
        class_name="AgnosDeepSeekMoE",
        kv_cache_mode="mla_latent",
    ),
    "deepseek_v3": RunnerSpec(
        model_type="deepseek_v3",
        arch_family="deepseek_moe",
        module_path="agnos.model_deepseek_moe",
        class_name="AgnosDeepSeekMoE",
        kv_cache_mode="mla_latent",
    ),
    "deepseek_v4": RunnerSpec(
        model_type="deepseek_v4",
        arch_family="deepseek_moe",
        module_path="agnos.model_deepseek_moe",
        class_name="AgnosDeepSeekMoE",
        kv_cache_mode="mla_latent",
    ),
    # Qwen4 hybrid GDN + MoE family
    "qwen4": RunnerSpec(
        model_type="qwen4",
        arch_family="qwen4",
        module_path="agnos.model_qwen4",
        class_name="AgnosQwen4_35B",
        packed_module_path="agnos.model_qwen4_q2",
        packed_class_name="AgnosQwen4Q2",
        kv_cache_mode="hybrid_gdn_gqa",
    ),
    "qwen4_moe": RunnerSpec(
        model_type="qwen4_moe",
        arch_family="qwen4",
        module_path="agnos.model_qwen4",
        class_name="AgnosQwen4_35B",
        packed_module_path="agnos.model_qwen4_q2",
        packed_class_name="AgnosQwen4Q2",
        kv_cache_mode="hybrid_gdn_gqa",
    ),
}

ARCHITECTURE_TO_MODEL_TYPE: Dict[str, str] = {
    "MuseGlimmerForConditionalGeneration": "muse_glimmer",
    "MuseGlimmerForCausalLM": "muse_glimmer",
    "LlamaForCausalLM": "llama",
    "MistralForCausalLM": "mistral",
    "Ministral3ForCausalLM": "ministral3",
    "Qwen2ForCausalLM": "qwen2",
    "Qwen3ForCausalLM": "qwen3",
    "Gemma2ForCausalLM": "gemma2",
    "Gemma3ForCausalLM": "gemma3_text",
    "Gemma3ForConditionalGeneration": "gemma3",
    "Gemma4ForCausalLM": "gemma4",
    "Gemma4ForConditionalGeneration": "gemma4",
    "Phi3ForCausalLM": "phi3",
    "DeepseekV2ForCausalLM": "deepseek_v2",
    "DeepseekV3ForCausalLM": "deepseek_v3",
    "DeepseekV4ForCausalLM": "deepseek_v4",
    "Qwen4ForCausalLM": "qwen4",
    "Qwen4MoeForCausalLM": "qwen4_moe",
}

SUPPORTED_MODEL_TYPES: Tuple[str, ...] = tuple(RUNNER_REGISTRY.keys())
VALID_BACKENDS: Tuple[str, ...] = (
    "bf16_gemv_gfx1151",
    "triton_w4_dense",
    "triton_fp8_moe",
    "triton_q2_moe",
    "torch_fallback",
)


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def effective_text_config(raw_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Merge nested `text_config` (used by multimodal Gemma3/Qwen4 configs) over top-level defaults."""
    tc = raw_cfg.get("text_config")
    if isinstance(tc, dict) and tc:
        merged = dict(raw_cfg)
        merged.update(tc)
        return merged
    return dict(raw_cfg)


def _normalize_model_type(raw: Optional[str]) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    return raw.strip().lower().replace("-", "_")


def resolve_runner_spec(
    raw_cfg: Dict[str, Any],
    pack_meta: Optional[Dict[str, Any]] = None,
    arch_override: Optional[str] = None,
) -> RunnerSpec:
    """Resolve the RunnerSpec from an explicit override, config.json, or PACK_DONE.json."""
    if arch_override and arch_override.strip().lower() != "auto":
        key = _normalize_model_type(arch_override)
        if key in RUNNER_REGISTRY:
            return RUNNER_REGISTRY[key]
        # Allow family-level overrides
        family_aliases = {
            "universal_dense": "llama",
            "dense": "llama",
            "deepseek_moe": "deepseek_v3",
            "deepseek": "deepseek_v3",
            "glimmer": "muse_glimmer",
        }
        if key in family_aliases:
            return RUNNER_REGISTRY[family_aliases[key]]
        raise ValueError(
            f"Unsupported --arch override {arch_override!r}; expected 'auto', a family alias, "
            f"or one of {list(SUPPORTED_MODEL_TYPES)}"
        )

    tc = effective_text_config(raw_cfg)
    archs = raw_cfg.get("architectures") or tc.get("architectures") or []
    if isinstance(archs, list):
        for arch_name in archs:
            if "dflash" in str(arch_name).lower():
                raise ValueError(
                    f"Architecture {arch_name!r} is a speculative draft model, not a standalone causal LM. "
                    "Pass it via AGNOS_DFLASH2_DIR alongside a target model instead of --model-dir."
                )

    candidates: List[str] = []
    if pack_meta:
        mt_p = _normalize_model_type(pack_meta.get("model_type"))
        if mt_p:
            candidates.append(mt_p)

    for src in (raw_cfg, tc):
        mt = _normalize_model_type(src.get("model_type"))
        if mt:
            candidates.append(mt)

    for mt in candidates:
        if mt in RUNNER_REGISTRY:
            return RUNNER_REGISTRY[mt]
        if "muse_glimmer" in mt:
            return RUNNER_REGISTRY["muse_glimmer"]
        if mt.startswith("deepseek_v"):
            return RUNNER_REGISTRY["deepseek_v3"]

    if isinstance(archs, list):
        for arch_name in archs:
            mapped = ARCHITECTURE_TO_MODEL_TYPE.get(str(arch_name))
            if mapped and mapped in RUNNER_REGISTRY:
                return RUNNER_REGISTRY[mapped]

    # Packed non-glimmer directories historically represent Qwen4 Q2-G64 packs
    if pack_meta:
        return RUNNER_REGISTRY["qwen4"]

    raise ValueError(
        f"Unsupported model configuration (model_type={raw_cfg.get('model_type')!r}, "
        f"architectures={archs!r}). Supported model_types: {list(SUPPORTED_MODEL_TYPES)}"
    )


def detect_weight_precision(raw_cfg: Dict[str, Any], pack_meta: Optional[Dict[str, Any]] = None) -> str:
    """Infer model weight precision from PACK_DONE.json and config.json metadata."""
    if pack_meta:
        fmt = str(pack_meta.get("format", pack_meta.get("quant", ""))).lower()
        if "q2" in fmt:
            return "q2_g64"
        if "q4" in fmt or "w4" in fmt or "int4" in fmt:
            return "w4a16"
        mt = str(pack_meta.get("model_type", "")).lower()
        if "muse_glimmer" in mt:
            return "w4a16"
        return "q2_g64"

    tc = effective_text_config(raw_cfg)
    qcfg = tc.get("quantization_config") or raw_cfg.get("quantization_config")
    if isinstance(qcfg, dict):
        qmethod = str(qcfg.get("quant_method", "")).lower()
        qalgo = str(qcfg.get("quant_algo", "")).lower()
        if "exl3" in qmethod:
            return "exl3"
        if "mxfp8" in qalgo or "mxfp8" in qmethod:
            return "mxfp8"
        if "mxfp4" in qalgo or "mxfp4" in qmethod:
            return "mxfp4"
        if "fp8" in qmethod or "fp8" in qalgo or str(qcfg.get("fmt", "")).lower() in ("e4m3", "e4m3fn"):
            return "fp8"
        bits = qcfg.get("bits")
        if bits == 4:
            return "w4a16"
        if bits == 8:
            return "w8a16"

    dtype_str = str(tc.get("dtype") or tc.get("torch_dtype") or raw_cfg.get("torch_dtype") or "").lower()
    if "bfloat16" in dtype_str or dtype_str == "bf16":
        return "bf16"
    if "float16" in dtype_str or dtype_str == "fp16":
        return "fp16"
    if "float32" in dtype_str or dtype_str == "fp32":
        return "fp32"
    if "float8" in dtype_str or "fp8" in dtype_str:
        return "fp8"
    return "bf16"


def select_kernel_backend(
    spec: RunnerSpec,
    weight_precision: str,
    *,
    backend_hint: Optional[str] = None,
    hw_backend: Optional[HardwareBackend] = None,
) -> str:
    """Choose the best available Agnos kernel backend for the model and host hardware."""
    override = (backend_hint or os.environ.get("AGNOS_BACKEND", "")).strip().lower()
    if override and override != "auto":
        if override not in VALID_BACKENDS:
            raise ValueError(f"Unsupported backend {override!r}; expected 'auto' or one of {list(VALID_BACKENDS)}")
        return override

    hw = hw_backend if hw_backend is not None else detect_backend("auto")
    triton_gpu = hw.torch_device.startswith("cuda") and hw.has_triton
    if weight_precision == "w4a16":
        return "triton_w4_dense" if triton_gpu else "torch_fallback"
    if weight_precision == "q2_g64":
        return "triton_q2_moe" if triton_gpu else "torch_fallback"
    if weight_precision == "fp8" and spec.arch_family in ("deepseek_moe", "qwen4"):
        return "triton_fp8_moe" if triton_gpu else "torch_fallback"
    if weight_precision in ("bf16", "fp16", "fp32"):
        if os.environ.get("AGNOS_BF16_FAST_GEMV", "1") == "1" and hw.has_hip_bf16:
            return "bf16_gemv_gfx1151"
        return "torch_fallback"
    return "torch_fallback"


def estimate_kv_cache_bytes(
    raw_cfg: Dict[str, Any],
    spec: RunnerSpec,
    *,
    seq_len: int = 4096,
    batch_size: int = 1,
    kv_dtype_bytes: int = 2,
) -> Tuple[int, int]:
    """Return `(actual_kv_bytes, uncompressed_mha_kv_bytes)` for `batch_size * seq_len` tokens."""
    tc = effective_text_config(raw_cfg)
    mt = _normalize_model_type(tc.get("model_type") or raw_cfg.get("model_type")) or spec.model_type
    is_gemma3 = mt in ("gemma3", "gemma3_text")
    n_layers = int(tc.get("num_hidden_layers") or (34 if is_gemma3 else 0))
    hidden = int(tc.get("hidden_size") or (2304 if is_gemma3 else 0))
    n_heads = int(tc.get("num_attention_heads") or (8 if is_gemma3 else 1))
    n_kv = int(tc.get("num_key_value_heads") or (4 if is_gemma3 else n_heads))
    head_dim = int(tc.get("head_dim") or (256 if is_gemma3 else (hidden // max(1, n_heads))))
    sliding_window = tc.get("sliding_window") or (1024 if is_gemma3 else None)
    layer_types = tc.get("layer_types") if isinstance(tc.get("layer_types"), list) else None

    if spec.kv_cache_mode == "mla_latent":
        kv_lora_rank = int(tc.get("kv_lora_rank") or 0)
        qk_nope = int(tc.get("qk_nope_head_dim") or 0)
        qk_rope = int(tc.get("qk_rope_head_dim") or 0)
        v_head_dim = int(tc.get("v_head_dim") or head_dim)
        if kv_lora_rank > 0:
            # Compressed latent cache stores (c_kv, k_pe) per token per layer.
            actual = batch_size * n_layers * seq_len * (kv_lora_rank + qk_rope) * kv_dtype_bytes
            uncompressed = batch_size * n_layers * seq_len * n_heads * (qk_nope + qk_rope + v_head_dim) * kv_dtype_bytes
        else:
            # Native compressed-head configs without kv_lora_rank (e.g. DeepSeek-V4 MQA head_dim)
            actual = batch_size * n_layers * seq_len * n_kv * head_dim * kv_dtype_bytes
            uncompressed = batch_size * n_layers * seq_len * n_heads * head_dim * kv_dtype_bytes
        return actual, uncompressed

    if spec.kv_cache_mode == "hybrid_gdn_gqa":
        if layer_types:
            n_attn = sum(1 for lt in layer_types if "attention" in str(lt).lower() or lt == "full_attention")
        else:
            n_attn = max(1, n_layers // 4)
        actual = batch_size * n_attn * 2 * n_kv * seq_len * head_dim * kv_dtype_bytes
        uncompressed = batch_size * n_layers * 2 * n_heads * seq_len * head_dim * kv_dtype_bytes
        return actual, uncompressed

    # Standard dense GQA / sliding-window GQA
    total_tokens_per_batch = 0
    for i in range(n_layers):
        is_sliding = False
        if layer_types and i < len(layer_types):
            is_sliding = "sliding" in str(layer_types[i]).lower()
        elif sliding_window and spec.model_type in ("gemma2",):
            is_sliding = (i % 2 == 0)
        elif sliding_window and spec.model_type in ("gemma3", "gemma3_text"):
            is_sliding = ((i + 1) % 6 != 0)
        elif sliding_window and spec.model_type == "mistral":
            is_sliding = True
        eff_len = min(seq_len, int(sliding_window)) if (is_sliding and sliding_window) else seq_len
        total_tokens_per_batch += eff_len

    actual = batch_size * total_tokens_per_batch * 2 * n_kv * head_dim * kv_dtype_bytes
    uncompressed = batch_size * n_layers * seq_len * 2 * n_heads * head_dim * kv_dtype_bytes
    return actual, uncompressed


def inspect_model_dir(
    model_dir: str | Path,
    *,
    seq_len: int = 4096,
    batch_size: int = 1,
    kv_dtype_bytes: int = 2,
    arch_override: Optional[str] = None,
    backend_hint: Optional[str] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Inspect a HuggingFace safetensors directory and return its Agnos routing & memory summary."""
    mdir = Path(model_dir)
    pack_path = mdir / "PACK_DONE.json"
    cfg_path = mdir / "config.json"

    pack_meta: Optional[Dict[str, Any]] = _read_json(pack_path) if pack_path.is_file() else None
    raw_cfg: Dict[str, Any] = _read_json(cfg_path) if cfg_path.is_file() else {}
    if not raw_cfg and not pack_meta:
        raise FileNotFoundError(
            f"Neither config.json nor PACK_DONE.json found in model directory: {mdir}"
        )

    spec = resolve_runner_spec(raw_cfg, pack_meta=pack_meta, arch_override=arch_override)
    # Fall back to PACK_DONE.json dimensions when config.json is absent (e.g. packed W4A16 dirs)
    dim_cfg = dict(pack_meta) if pack_meta else {}
    dim_cfg.update(raw_cfg)
    tc = effective_text_config(dim_cfg)
    weight_precision = detect_weight_precision(raw_cfg, pack_meta=pack_meta)
    hw_backend = detect_backend(device)
    kernel_backend = select_kernel_backend(
        spec, weight_precision, backend_hint=backend_hint, hw_backend=hw_backend
    )
    kv_bytes, kv_uncomp_bytes = estimate_kv_cache_bytes(
        dim_cfg, spec, seq_len=seq_len, batch_size=batch_size, kv_dtype_bytes=kv_dtype_bytes
    )
    kv_ratio = round(kv_uncomp_bytes / kv_bytes, 2) if kv_bytes > 0 and kv_uncomp_bytes > 0 else 1.0

    use_packed = bool(pack_meta is not None and spec.packed_module_path and spec.packed_class_name)
    module_path = spec.packed_module_path if use_packed else spec.module_path
    class_name = spec.packed_class_name if use_packed else spec.class_name

    # If pack_meta indicates a packed model, reflect that in the reported backend for clarity
    if pack_meta and spec.arch_family == "muse_glimmer" and kernel_backend == "torch_fallback":
        pack_fmt = str(pack_meta.get("format", "w4a16")).lower()
    else:
        pack_fmt = str(pack_meta.get("format", "")) if pack_meta else ""

    loader_note = ""
    if spec.arch_family == "deepseek_moe" and not int(tc.get("kv_lora_rank") or 0):
        loader_note = (
            "Missing kv_lora_rank: native DeepSeek-V4 MXFP8/Hyper-Connections/DSA checkpoints "
            "are not yet supported by AgnosDeepSeekMoE (which expects HF DeepSeek-V2/V3 MLA keys)."
        )
    elif spec.arch_family == "universal_dense" and weight_precision not in ("bf16", "fp16", "fp32"):
        loader_note = (
            f"Quantized dense checkpoint ({weight_precision}) is not supported by AgnosUniversalDense; "
            "provide unquantized BF16/FP16/FP32 weights."
        )
    elif not bool(tc.get("is_causal", True)):
        loader_note = (
            "Non-causal / bidirectional checkpoint (is_causal=false); cannot be served as an "
            "autoregressive causal chat generator."
        )
    elif weight_precision == "exl3":
        loader_note = "EXL3 quantized checkpoints require an EXL3 trellis dequantizer and are not loaded by Agnos BF16/FP8/Q2 runners."

    return {
        "model_type": _normalize_model_type(tc.get("model_type") or raw_cfg.get("model_type")) or spec.model_type,
        "architectures": list(raw_cfg.get("architectures") or tc.get("architectures") or []),
        "arch_family": spec.arch_family,
        "runner_module": module_path,
        "runner_class": class_name,
        "weight_precision": weight_precision,
        "kernel_backend": kernel_backend,
        "hardware_backend": hw_backend.name,
        "hardware_arch": hw_backend.arch,
        "hardware_device": hw_backend.torch_device,
        "default_dtype": hw_backend.default_dtype,
        "num_hidden_layers": int(tc.get("num_hidden_layers") or 0),
        "hidden_size": int(tc.get("hidden_size") or 0),
        "vocab_size": int(tc.get("vocab_size") or 0),
        "is_causal": bool(tc.get("is_causal", True)),
        "kv_cache_mode": spec.kv_cache_mode,
        "kv_cache_seq_len": int(seq_len),
        "kv_cache_batch_size": int(batch_size),
        "kv_cache_bytes_estimate": int(kv_bytes),
        "kv_cache_mb_estimate": round(kv_bytes / (1024 * 1024), 4),
        "uncompressed_kv_bytes_estimate": int(kv_uncomp_bytes),
        "kv_compression_ratio": kv_ratio,
        "has_pack_done": pack_meta is not None,
        "pack_format": pack_fmt,
        "supports_vision": spec.supports_vision,
        "supports_dflash2": spec.supports_dflash2,
        "loader_note": loader_note,
    }


def load_model(
    model_dir: str | Path,
    *,
    arch: str = "auto",
    device: str = "auto",
    max_seq_len: int = 4096,
    max_batch_size: int = 16,
    dtype_mode: str = "auto",
    cpu_embed: bool = False,
    gpu_layers: int = -1,
    allow_non_causal: bool = False,
    print_banner: bool = True,
    **extra_kwargs: Any,
) -> Tuple[Any, Dict[str, Any]]:
    """Auto-load any supported model directory via config.json and return `(model, info)`."""
    hw_backend = detect_backend(device)
    info = inspect_model_dir(
        model_dir,
        seq_len=max_seq_len,
        batch_size=max_batch_size,
        arch_override=arch,
        device=device,
    )
    if not allow_non_causal and info.get("is_causal") is False:
        raise ValueError(
            f"Refusing to load non-causal / bidirectional model ({info['model_type']!r}, is_causal=false) "
            "for autoregressive causal generation. Pass allow_non_causal=True only for direct uncached forward inspection."
        )
    if info["arch_family"] == "universal_dense" and info["weight_precision"] not in ("bf16", "fp16", "fp32"):
        raise ValueError(
            f"AgnosUniversalDense supports only unquantized bf16/fp16/fp32 checkpoints; "
            f"detected weight_precision={info['weight_precision']!r}."
        )
    mod = importlib.import_module(info["runner_module"])
    cls = getattr(mod, info["runner_class"])

    resolved_dev = hw_backend.torch_device
    family = info["arch_family"]
    if family == "muse_glimmer":
        model = cls(
            str(model_dir),
            device=resolved_dev,
            cpu_embed=cpu_embed,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            dtype_mode=("q4" if info["has_pack_done"] else "bf16") if dtype_mode == "auto" else dtype_mode,
            **extra_kwargs,
        )
    elif family == "qwen4":
        if info["has_pack_done"]:
            model = cls(
                str(model_dir),
                device=resolved_dev,
                use_w8_dense=extra_kwargs.pop("use_w8_dense", True),
                cpu_embed=cpu_embed,
                gpu_layers=gpu_layers,
                **extra_kwargs,
            )
        else:
            model = cls(str(model_dir), device=resolved_dev, **extra_kwargs)
    else:
        # universal_dense / deepseek_moe
        model = cls(
            str(model_dir),
            device=resolved_dev,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            dtype_mode=dtype_mode,
            **extra_kwargs,
        )
    active_dtype = getattr(model, "dtype", None)
    info["active_dtype"] = dtype_label(active_dtype) if active_dtype is not None else hw_backend.default_dtype
    if print_banner:
        print(
            format_backend_banner(
                hw_backend,
                active_dtype,
                model_name=f"{info['model_type']}-{info['weight_precision']}",
            ),
            flush=True,
        )
    return model, info


def describe_registry() -> List[Dict[str, Any]]:
    """Return a serializable list of all registered architectures."""
    return [asdict(spec) for spec in RUNNER_REGISTRY.values()]
