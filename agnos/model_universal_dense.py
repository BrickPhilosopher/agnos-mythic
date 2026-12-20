"""agnos/model_universal_dense.py — Universal Config-Driven Dense GQA/MHA Transformer Runner.

Directly reads official HuggingFace safetensors (single or sharded) with zero GGUF conversion:
  - Supported model_types: llama, mistral, qwen2, qwen3, gemma2, gemma3, gemma3_text, gemma4, phi3
  - GQA / MHA (separate q/k/v or fused qkv_proj) with optional QKV / O biases
  - RoPE (theta, partial rotary factor, local/global base freqs, linear/dynamic/yarn/llama3 scaling)
  - RMSNorm (standard `w` and Gemma centered `1 + w`), optional per-head QK-norm
  - Optional sliding-window attention & Gemma2/Gemma3 pre/post-feedforward norms + softcapping
  - SwiGLU and GeGLU FFN (separate gate/up or fused gate_up_proj)
  - Clean dispatch through `agnos.backend` across AMD ROCm (`gfx1151` HIP BF16 GEMV, `gfx1100` /
    generic hipBLASLt), NVIDIA CUDA (cuBLAS + SDPA), Apple Silicon MPS (FP16/BF16 safe dtype guard +
    SDPA), and universal CPU (BF16/FP32 safe dtype guard + SDPA).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from agnos.backend import (
    HardwareBackend,
    detect_backend,
    gate_up_silu_dispatch,
    get_hip_bf16_ops,
    linear_dispatch,
    resolve_torch_dtype,
    rms_norm_dispatch,
    sdpa_dispatch,
)
from agnos.loader import effective_text_config


_GEMMA_TYPES = {"gemma2", "gemma3", "gemma3_text", "gemma4"}


def _resolve_torch_dtype(dtype_mode: str, raw_cfg: Dict[str, Any], device: torch.device) -> torch.dtype:
    backend = detect_backend(device.type)
    return resolve_torch_dtype(dtype_mode, raw_cfg, backend)


def _dense_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    use_hip_bf16: bool = False,
    hip_linear_fn: Optional[Any] = None,
) -> torch.Tensor:
    return linear_dispatch(x, w, bias, use_hip_bf16=use_hip_bf16, hip_linear_fn=hip_linear_fn)


def _rms_norm(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    centered: bool = False,
    use_hip_bf16: bool = False,
    hip_centered_rmsnorm_fn: Optional[Any] = None,
) -> torch.Tensor:
    return rms_norm_dispatch(
        x,
        w,
        eps,
        centered=centered,
        use_hip_bf16=use_hip_bf16,
        hip_centered_rmsnorm_fn=hip_centered_rmsnorm_fn,
    )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rot_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q: [B, Hq, T, D], k: [B, Hkv, T, D], cos/sin: [1, 1, T, rot_dim]
    if rot_dim < q.shape[-1]:
        q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
        k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
        q_out = (q_rot.float() * cos + _rotate_half(q_rot).float() * sin).to(q.dtype)
        k_out = (k_rot.float() * cos + _rotate_half(k_rot).float() * sin).to(k.dtype)
        return torch.cat((q_out, q_pass), dim=-1), torch.cat((k_out, k_pass), dim=-1)
    q_out = (q.float() * cos + _rotate_half(q).float() * sin).to(q.dtype)
    k_out = (k.float() * cos + _rotate_half(k).float() * sin).to(k.dtype)
    return q_out, k_out


def _build_rope_tables(
    max_seq_len: int,
    head_dim: int,
    base: float,
    device: torch.device,
    partial_rotary_factor: float = 1.0,
    rope_scaling: Optional[Dict[str, Any]] = None,
    max_position_embeddings: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    rot_dim = int(head_dim * float(partial_rotary_factor))
    rot_dim = max(2, (rot_dim // 2) * 2)
    rot_dim = min(rot_dim, head_dim)

    inv_freq = 1.0 / (
        float(base) ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=device) / rot_dim)
    )
    attn_mscale = 1.0

    if isinstance(rope_scaling, dict):
        rtype = str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "").lower()
        factor = float(rope_scaling.get("factor", 1.0) or 1.0)
        if rtype == "linear" and factor > 0.0:
            inv_freq = inv_freq / factor
        elif rtype == "dynamic":
            if factor > 1.0:
                orig_max = int(rope_scaling.get("original_max_position_embeddings", max_position_embeddings or max_seq_len))
                if max_seq_len > orig_max:
                    scaled_base = float(base) * (
                        (factor * max_seq_len / orig_max) - (factor - 1.0)
                    ) ** (rot_dim / max(1, rot_dim - 2))
                    inv_freq = 1.0 / (
                        scaled_base ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=device) / rot_dim)
                    )
        elif rtype == "llama3" and factor > 0.0:
            low_f = float(rope_scaling.get("low_freq_factor", 1.0))
            high_f = float(rope_scaling.get("high_freq_factor", 4.0))
            orig_max = float(rope_scaling.get("original_max_position_embeddings", 8192))
            low_wavelen = orig_max / max(1e-6, low_f)
            high_wavelen = orig_max / max(1e-6, high_f)
            wavelen = 2.0 * math.pi / inv_freq
            inv_freq_llama = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
            smooth = (orig_max / wavelen - low_f) / max(1e-6, high_f - low_f)
            smooth = smooth.clamp(0.0, 1.0)
            inv_freq = torch.where(
                (wavelen >= high_wavelen) & (wavelen <= low_wavelen),
                (1.0 - smooth) * inv_freq / factor + smooth * inv_freq,
                inv_freq_llama,
            )
        elif rtype == "yarn":
            if factor > 1.0:
                orig_max = float(rope_scaling.get("original_max_position_embeddings", max_position_embeddings or 4096))
                beta_fast = float(rope_scaling.get("beta_fast", 32.0))
                beta_slow = float(rope_scaling.get("beta_slow", 1.0))

                def _inv_dim(n_rot: float) -> float:
                    return (rot_dim * math.log(orig_max / (n_rot * 2.0 * math.pi))) / (2.0 * math.log(float(base)))

                low = max(math.floor(_inv_dim(beta_fast)), 0)
                high = min(math.ceil(_inv_dim(beta_slow)), rot_dim - 1)
                if low == high:
                    high += 0.001
                ramp = ((torch.arange(rot_dim // 2, dtype=torch.float32, device=device) - low) / (high - low)).clamp(0.0, 1.0)
                inv_freq_extrap = inv_freq
                inv_freq_interp = inv_freq / factor
                inv_freq = inv_freq_interp * ramp + inv_freq_extrap * (1.0 - ramp)

                def _yarn_mscale(scale: float, ms: float = 1.0) -> float:
                    return 1.0 if scale <= 1.0 else (0.1 * ms * math.log(scale) + 1.0)

                ms = float(rope_scaling.get("mscale", 1.0) or 1.0)
                ms_all = float(rope_scaling.get("mscale_all_dim", 0.0) or 0.0)
                attn_fac = rope_scaling.get("attention_factor")
                if attn_fac is not None:
                    attn_mscale = float(attn_fac)
                elif ms_all:
                    attn_mscale = _yarn_mscale(factor, ms) / _yarn_mscale(factor, ms_all)
                else:
                    attn_mscale = _yarn_mscale(factor, ms)
        elif rtype in ("longrope", "su"):
            orig_max = int(rope_scaling.get("original_max_position_embeddings") or max_position_embeddings or max_seq_len)
            max_pos = int(max_position_embeddings or max_seq_len)
            factors = rope_scaling.get("long_factor") if max_seq_len > orig_max else rope_scaling.get("short_factor")
            if not isinstance(factors, list) or len(factors) != rot_dim // 2:
                raise ValueError(
                    f"RoPE type {rtype!r} requires a factor list of length {rot_dim // 2}, "
                    f"got {type(factors).__name__} of length {len(factors) if isinstance(factors, list) else 'N/A'}"
                )
            ext_factors = torch.tensor(factors, dtype=torch.float32, device=device)
            inv_freq = inv_freq / ext_factors
            attn_fac = rope_scaling.get("attention_factor")
            if attn_fac is not None:
                attn_mscale = float(attn_fac)
            else:
                scale = float(max_pos) / float(max(1, orig_max))
                if scale > 1.0 and orig_max > 1:
                    attn_mscale = math.sqrt(1.0 + math.log(scale) / math.log(float(orig_max)))
        elif rtype not in ("", "default"):
            raise ValueError(
                f"Unsupported RoPE scaling type {rtype!r}. Supported: default, linear, dynamic, llama3, yarn, longrope, su."
            )

    pos = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = (emb.cos() * attn_mscale).view(1, 1, max_seq_len, rot_dim)
    sin = (emb.sin() * attn_mscale).view(1, 1, max_seq_len, rot_dim)
    return cos, sin, rot_dim


@dataclass
class UniversalDenseConfig:
    model_type: str = "llama"
    vocab_size: int = 32000
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    centered_rmsnorm: bool = False
    qk_norm: bool = False
    qkv_bias: bool = False
    o_bias: bool = False
    hidden_act: str = "silu"
    rope_theta: float = 10000.0
    rope_local_base_freq: Optional[float] = None
    rope_scaling: Optional[Dict[str, Any]] = None
    partial_rotary_factor: float = 1.0
    max_position_embeddings: int = 4096
    sliding_window: Optional[int] = None
    layer_types: List[str] = field(default_factory=list)
    attn_logit_softcapping: Optional[float] = None
    final_logit_softcapping: Optional[float] = None
    scale_embeddings: bool = False
    tie_word_embeddings: bool = False
    use_post_norms: bool = False
    is_causal: bool = True
    attention_scaling: float = 0.0
    bos_token_id: int = 1
    eos_token_id: int = 2

    @classmethod
    def from_dict(cls, raw_cfg: Dict[str, Any]) -> "UniversalDenseConfig":
        tc = effective_text_config(raw_cfg)
        mt = str(tc.get("model_type") or raw_cfg.get("model_type") or "llama").strip().lower().replace("-", "_")
        is_gemma = mt in _GEMMA_TYPES
        is_gemma3 = mt in ("gemma3", "gemma3_text")
        n_layers = int(tc.get("num_hidden_layers") if tc.get("num_hidden_layers") is not None else (34 if is_gemma3 else tc["num_hidden_layers"]))
        hidden = int(tc.get("hidden_size") if tc.get("hidden_size") is not None else (2304 if is_gemma3 else tc["hidden_size"]))
        vocab_size = int(tc.get("vocab_size") if tc.get("vocab_size") is not None else (262208 if is_gemma3 else tc["vocab_size"]))
        n_heads = int(tc.get("num_attention_heads") if tc.get("num_attention_heads") is not None else (8 if is_gemma3 else tc["num_attention_heads"]))
        n_kv = int(tc.get("num_key_value_heads") if tc.get("num_key_value_heads") is not None else (4 if is_gemma3 else n_heads))
        head_dim = int(tc.get("head_dim") if tc.get("head_dim") is not None else (256 if is_gemma3 else (hidden // n_heads)))

        rope_params = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), dict) else {}
        default_rope_theta = 1000000.0 if is_gemma3 else 10000.0
        rope_theta = float(tc.get("rope_theta") or rope_params.get("rope_theta") or default_rope_theta)
        rope_local = tc.get("rope_local_base_freq")
        rope_local_f = float(rope_local) if rope_local is not None else (10000.0 if is_gemma3 else None)
        rope_scaling = tc.get("rope_scaling")
        if rope_scaling is None and rope_params.get("rope_type"):
            rope_scaling = rope_params
        if isinstance(rope_scaling, dict):
            rope_scaling = dict(rope_scaling)
            rt = str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "").lower()
            if rt in ("longrope", "su") and rope_scaling.get("original_max_position_embeddings") is None:
                top_orig = tc.get("original_max_position_embeddings") or tc.get("max_position_embeddings")
                if top_orig is not None:
                    rope_scaling["original_max_position_embeddings"] = int(top_orig)

        sw_raw = tc.get("sliding_window")
        if sw_raw is None and is_gemma3:
            sw_raw = 1024
        sliding_window = int(sw_raw) if sw_raw is not None and int(sw_raw) > 0 else None

        raw_ltypes = tc.get("layer_types")
        if isinstance(raw_ltypes, list) and len(raw_ltypes) == n_layers:
            layer_types = [str(lt).lower() for lt in raw_ltypes]
        elif sliding_window and mt == "gemma2":
            layer_types = ["sliding_attention" if (i % 2 == 0) else "full_attention" for i in range(n_layers)]
        elif sliding_window and mt in ("gemma3", "gemma3_text"):
            layer_types = ["sliding_attention" if ((i + 1) % 6 != 0) else "full_attention" for i in range(n_layers)]
        elif sliding_window and mt == "mistral":
            layer_types = ["sliding_attention"] * n_layers
        else:
            layer_types = ["full_attention"] * n_layers

        q_pre_scalar = tc.get("query_pre_attn_scalar")
        if q_pre_scalar is None and is_gemma3:
            q_pre_scalar = 256
        if q_pre_scalar is not None and float(q_pre_scalar) > 0.0:
            attn_scale = float(q_pre_scalar) ** -0.5
        else:
            attn_scale = float(head_dim) ** -0.5

        default_eps = 1e-5 if mt == "llama" else 1e-6
        qkv_bias = bool(tc.get("attention_bias", mt == "qwen2"))
        o_bias = bool(tc.get("o_proj_bias", tc.get("attention_bias", False) if mt != "qwen2" else False))
        hidden_act = str(tc.get("hidden_act") or tc.get("hidden_activation") or ("gelu_pytorch_tanh" if is_gemma else "silu"))
        eos_raw = tc.get("eos_token_id", 2)
        if isinstance(eos_raw, list):
            eos_id = int(eos_raw[0]) if eos_raw else 2
        else:
            eos_id = int(eos_raw)
        bos_raw = tc.get("bos_token_id", 1)
        bos_id = int(bos_raw[0] if isinstance(bos_raw, list) and bos_raw else (bos_raw if bos_raw is not None else 1))

        return cls(
            model_type=mt,
            vocab_size=vocab_size,
            hidden_size=hidden,
            intermediate_size=int(tc["intermediate_size"]),
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            rms_norm_eps=float(tc.get("rms_norm_eps", default_eps)),
            centered_rmsnorm=bool(tc.get("centered_rmsnorm", is_gemma)),
            qk_norm=bool(tc.get("qk_norm", mt in ("qwen3", "gemma3", "gemma3_text", "gemma4"))),
            qkv_bias=qkv_bias,
            o_bias=o_bias,
            hidden_act=hidden_act,
            rope_theta=rope_theta,
            rope_local_base_freq=rope_local_f,
            rope_scaling=rope_scaling,
            partial_rotary_factor=float(tc.get("partial_rotary_factor", 1.0)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 4096)),
            sliding_window=sliding_window,
            layer_types=layer_types,
            attn_logit_softcapping=(
                float(tc["attn_logit_softcapping"]) if tc.get("attn_logit_softcapping") is not None else None
            ),
            final_logit_softcapping=(
                float(tc["final_logit_softcapping"]) if tc.get("final_logit_softcapping") is not None else None
            ),
            scale_embeddings=bool(tc.get("scale_embeddings", is_gemma)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", is_gemma)),
            use_post_norms=bool(tc.get("use_post_norms", is_gemma)),
            is_causal=bool(tc.get("is_causal", True)),
            attention_scaling=attn_scale,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
        )


@dataclass
class DenseLayerKVCache:
    k_cache: torch.Tensor  # [B, num_kv_heads, max_len, head_dim]
    v_cache: torch.Tensor  # [B, num_kv_heads, max_len, head_dim]
    kv_len: int = 0


@dataclass
class _DenseLayerWeights:
    is_sliding: bool
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    pre_ff_norm: Optional[torch.Tensor]
    post_ff_norm: Optional[torch.Tensor]
    q_proj: torch.Tensor
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    o_proj: torch.Tensor
    q_bias: Optional[torch.Tensor]
    k_bias: Optional[torch.Tensor]
    v_bias: Optional[torch.Tensor]
    o_bias: Optional[torch.Tensor]
    q_norm: Optional[torch.Tensor]
    k_norm: Optional[torch.Tensor]
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor
    gate_up_packed: Optional[torch.Tensor] = None  # optional stacked [2*I, D] for fused HIP SwiGLU


class _LazyWeightStore:
    """Unified lazy tensor lookup over single safetensors, sharded safetensors, or an in-memory dict."""

    def __init__(
        self,
        *,
        model_dir: Optional[Path] = None,
        state_dict: Optional[Dict[str, torch.Tensor]] = None,
    ):
        self._state_dict = state_dict
        self._handles: List[Any] = []
        self._tensor_map: Dict[str, Tuple[Any, str]] = {}
        self._prefix = ""

        if state_dict is not None:
            keys = set(state_dict.keys())
        else:
            assert model_dir is not None
            from safetensors import safe_open  # noqa: PLC0415

            idx_path = model_dir / "model.safetensors.index.json"
            if idx_path.is_file():
                wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
                by_file: Dict[str, List[str]] = {}
                for k, fname in wmap.items():
                    by_file.setdefault(fname, []).append(k)
                mdir_resolved = model_dir.resolve()
                for fname, tkeys in by_file.items():
                    fpath = (model_dir / fname).resolve()
                    if not fpath.is_relative_to(mdir_resolved):
                        raise ValueError(f"Refusing shard path outside model_dir: {fname!r}")
                    h = safe_open(str(fpath), framework="pt", device="cpu")
                    self._handles.append(h)
                    for k in tkeys:
                        self._tensor_map[k] = (h, k)
            else:
                single = model_dir / "model.safetensors"
                if not single.is_file():
                    raise FileNotFoundError(f"No model.safetensors or index found in {model_dir}")
                h = safe_open(str(single), framework="pt", device="cpu")
                self._handles.append(h)
                for k in h.keys():
                    self._tensor_map[k] = (h, k)
            keys = set(self._tensor_map.keys())

        for cand in ("model.", "language_model.model.", "model.language_model.", "language_model.", ""):
            if f"{cand}embed_tokens.weight" in keys:
                self._prefix = cand
                break

    def _candidates(self, rel_key: str) -> List[str]:
        out = [f"{self._prefix}{rel_key}", rel_key]
        if rel_key == "lm_head.weight":
            out.extend(["language_model.lm_head.weight", "model.lm_head.weight"])
        return out

    def has(self, rel_key: str) -> bool:
        keys = self._state_dict if self._state_dict is not None else self._tensor_map
        return any(c in keys for c in self._candidates(rel_key))

    @staticmethod
    def _validate_float_tensor(rel_key: str, t: torch.Tensor) -> None:
        if not t.is_floating_point() or str(t.dtype).startswith("torch.float8"):
            raise ValueError(
                f"AgnosUniversalDense received unsupported quantized tensor dtype {t.dtype} for {rel_key!r}; "
                "only unquantized BF16/FP16/FP32 dense checkpoints are supported."
            )

    def get(self, rel_key: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        for c in self._candidates(rel_key):
            if self._state_dict is not None:
                if c in self._state_dict:
                    t = self._state_dict[c]
                    self._validate_float_tensor(rel_key, t)
                    return t.to(device=device, dtype=dtype).contiguous()
            elif c in self._tensor_map:
                h, raw_k = self._tensor_map[c]
                t = h.get_tensor(raw_k)
                self._validate_float_tensor(rel_key, t)
                return t.to(device=device, dtype=dtype).contiguous()
        raise KeyError(f"Missing weight tensor {rel_key!r} (prefix={self._prefix!r})")

    def close(self) -> None:
        self._handles.clear()
        self._tensor_map.clear()


class AgnosUniversalDense:
    """Config-driven dense GQA/MHA transformer runner for Agnos Mythic."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        *,
        device: str = "auto",
        max_batch_size: int = 16,
        max_seq_len: int = 4096,
        dtype_mode: str = "auto",
        config: Optional[UniversalDenseConfig] = None,
        _state_dict: Optional[Dict[str, torch.Tensor]] = None,
        _raw_cfg: Optional[Dict[str, Any]] = None,
    ):
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.hardware_backend: HardwareBackend = detect_backend(device)
        self.hardware_backend_name = self.hardware_backend.name
        self.device = torch.device(self.hardware_backend.torch_device)
        self.max_batch_size = max(1, int(max_batch_size))

        if _raw_cfg is None:
            if self.model_dir is None:
                raise ValueError("Provide either model_dir or (_raw_cfg, _state_dict)")
            _raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.raw_config = _raw_cfg
        self.cfg = config if config is not None else UniversalDenseConfig.from_dict(_raw_cfg)
        self.dtype = resolve_torch_dtype(dtype_mode, effective_text_config(_raw_cfg), self.hardware_backend)
        self.max_seq_len = max(1, int(max_seq_len))
        self.bos_token_id = self.cfg.bos_token_id
        self.eos_token_id = self.cfg.eos_token_id
        self._hip_ops = (
            get_hip_bf16_ops(self.hardware_backend)
            if self.dtype == torch.bfloat16
            else {"linear": None, "centered_rmsnorm": None, "gate_up_silu": None}
        )
        self.use_hip_bf16 = self._hip_ops["linear"] is not None
        self.backend_name = "bf16_gemv_gfx1151" if self.use_hip_bf16 else "torch_fallback"

        # Precompute global (and optional local sliding-window) RoPE tables
        self.cos_global, self.sin_global, self.rot_dim = _build_rope_tables(
            max_seq_len=self.max_seq_len,
            head_dim=self.cfg.head_dim,
            base=self.cfg.rope_theta,
            device=self.device,
            partial_rotary_factor=self.cfg.partial_rotary_factor,
            rope_scaling=self.cfg.rope_scaling,
            max_position_embeddings=self.cfg.max_position_embeddings,
        )
        if self.cfg.rope_local_base_freq is not None and self.cfg.rope_local_base_freq != self.cfg.rope_theta:
            self.cos_local, self.sin_local, _ = _build_rope_tables(
                max_seq_len=self.max_seq_len,
                head_dim=self.cfg.head_dim,
                base=self.cfg.rope_local_base_freq,
                device=self.device,
                partial_rotary_factor=self.cfg.partial_rotary_factor,
                rope_scaling=None,
                max_position_embeddings=self.cfg.max_position_embeddings,
            )
        else:
            self.cos_local, self.sin_local = self.cos_global, self.sin_global

        store = _LazyWeightStore(model_dir=self.model_dir, state_dict=_state_dict)
        try:
            self._load_weights(store)
        finally:
            store.close()

    @classmethod
    def from_state_dict(
        cls,
        raw_cfg: Dict[str, Any],
        state_dict: Dict[str, torch.Tensor],
        *,
        device: str = "cpu",
        max_seq_len: int = 256,
        max_batch_size: int = 4,
        dtype_mode: str = "fp32",
    ) -> "AgnosUniversalDense":
        """Construct an AgnosUniversalDense runner directly from an in-memory state_dict."""
        return cls(
            model_dir=None,
            device=device,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            dtype_mode=dtype_mode,
            _state_dict=state_dict,
            _raw_cfg=raw_cfg,
        )

    def _load_weights(self, store: _LazyWeightStore) -> None:
        norm_dtype = torch.float32 if (self.cfg.centered_rmsnorm and self.use_hip_bf16) else self.dtype
        self.embed_tokens = store.get("embed_tokens.weight", self.device, self.dtype)
        self.final_norm = store.get("norm.weight", self.device, norm_dtype)
        if not self.cfg.tie_word_embeddings and store.has("lm_head.weight"):
            self.lm_head = store.get("lm_head.weight", self.device, self.dtype)
        else:
            self.lm_head = self.embed_tokens

        q_dim = self.cfg.num_attention_heads * self.cfg.head_dim
        kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim
        i_dim = self.cfg.intermediate_size

        self.layers: List[_DenseLayerWeights] = []
        for idx in range(self.cfg.num_hidden_layers):
            p = f"layers.{idx}"
            is_sliding = (
                idx < len(self.cfg.layer_types) and "sliding" in self.cfg.layer_types[idx]
            ) and (self.cfg.sliding_window is not None)

            input_norm = store.get(f"{p}.input_layernorm.weight", self.device, norm_dtype)
            post_attn_norm = store.get(f"{p}.post_attention_layernorm.weight", self.device, norm_dtype)

            pre_ff_norm = (
                store.get(f"{p}.pre_feedforward_layernorm.weight", self.device, norm_dtype)
                if store.has(f"{p}.pre_feedforward_layernorm.weight")
                else None
            )
            post_ff_norm = (
                store.get(f"{p}.post_feedforward_layernorm.weight", self.device, norm_dtype)
                if store.has(f"{p}.post_feedforward_layernorm.weight")
                else None
            )

            # Separate q/k/v OR fused qkv_proj (Phi-3 style)
            if store.has(f"{p}.self_attn.qkv_proj.weight"):
                qkv_w = store.get(f"{p}.self_attn.qkv_proj.weight", self.device, self.dtype)
                q_proj, k_proj, v_proj = qkv_w.split([q_dim, kv_dim, kv_dim], dim=0)
                q_proj, k_proj, v_proj = q_proj.contiguous(), k_proj.contiguous(), v_proj.contiguous()
                if store.has(f"{p}.self_attn.qkv_proj.bias"):
                    qkv_b = store.get(f"{p}.self_attn.qkv_proj.bias", self.device, self.dtype)
                    q_bias, k_bias, v_bias = qkv_b.split([q_dim, kv_dim, kv_dim], dim=0)
                else:
                    q_bias = k_bias = v_bias = None
            else:
                q_proj = store.get(f"{p}.self_attn.q_proj.weight", self.device, self.dtype)
                k_proj = store.get(f"{p}.self_attn.k_proj.weight", self.device, self.dtype)
                v_proj = store.get(f"{p}.self_attn.v_proj.weight", self.device, self.dtype)
                q_bias = (
                    store.get(f"{p}.self_attn.q_proj.bias", self.device, self.dtype)
                    if store.has(f"{p}.self_attn.q_proj.bias")
                    else None
                )
                k_bias = (
                    store.get(f"{p}.self_attn.k_proj.bias", self.device, self.dtype)
                    if store.has(f"{p}.self_attn.k_proj.bias")
                    else None
                )
                v_bias = (
                    store.get(f"{p}.self_attn.v_proj.bias", self.device, self.dtype)
                    if store.has(f"{p}.self_attn.v_proj.bias")
                    else None
                )

            o_proj = store.get(f"{p}.self_attn.o_proj.weight", self.device, self.dtype)
            o_bias = (
                store.get(f"{p}.self_attn.o_proj.bias", self.device, self.dtype)
                if store.has(f"{p}.self_attn.o_proj.bias")
                else None
            )

            q_norm = (
                store.get(f"{p}.self_attn.q_norm.weight", self.device, norm_dtype)
                if store.has(f"{p}.self_attn.q_norm.weight")
                else None
            )
            k_norm = (
                store.get(f"{p}.self_attn.k_norm.weight", self.device, norm_dtype)
                if store.has(f"{p}.self_attn.k_norm.weight")
                else None
            )

            # Separate gate/up OR fused gate_up_proj (Phi-3 style)
            gate_up_packed: Optional[torch.Tensor] = None
            if store.has(f"{p}.mlp.gate_up_proj.weight"):
                gu_w = store.get(f"{p}.mlp.gate_up_proj.weight", self.device, self.dtype)
                gate_proj, up_proj = gu_w.split([i_dim, i_dim], dim=0)
                gate_proj, up_proj = gate_proj.contiguous(), up_proj.contiguous()
                if self.use_hip_bf16 and self.cfg.hidden_act.lower() == "silu":
                    gate_up_packed = gu_w
            else:
                gate_proj = store.get(f"{p}.mlp.gate_proj.weight", self.device, self.dtype)
                up_proj = store.get(f"{p}.mlp.up_proj.weight", self.device, self.dtype)
                if self.use_hip_bf16 and self.cfg.hidden_act.lower() == "silu":
                    gate_up_packed = torch.cat((gate_proj, up_proj), dim=0).contiguous()
            down_proj = store.get(f"{p}.mlp.down_proj.weight", self.device, self.dtype)

            self.layers.append(
                _DenseLayerWeights(
                    is_sliding=is_sliding,
                    input_norm=input_norm,
                    post_attn_norm=post_attn_norm,
                    pre_ff_norm=pre_ff_norm,
                    post_ff_norm=post_ff_norm,
                    q_proj=q_proj,
                    k_proj=k_proj,
                    v_proj=v_proj,
                    o_proj=o_proj,
                    q_bias=q_bias,
                    k_bias=k_bias,
                    v_bias=v_bias,
                    o_bias=o_bias,
                    q_norm=q_norm,
                    k_norm=k_norm,
                    gate_proj=gate_proj,
                    up_proj=up_proj,
                    down_proj=down_proj,
                    gate_up_packed=gate_up_packed,
                )
            )
        # Compatibility alias expected by server telemetry
        self.blocks = self.layers

    def init_kv_cache(self, batch_size: int, max_seq_len: Optional[int] = None) -> List[DenseLayerKVCache]:
        cap = int(max_seq_len or self.max_seq_len)
        return [
            DenseLayerKVCache(
                k_cache=torch.zeros(
                    (batch_size, self.cfg.num_key_value_heads, cap, self.cfg.head_dim),
                    dtype=self.dtype,
                    device=self.device,
                ),
                v_cache=torch.zeros(
                    (batch_size, self.cfg.num_key_value_heads, cap, self.cfg.head_dim),
                    dtype=self.dtype,
                    device=self.device,
                ),
                kv_len=0,
            )
            for _ in self.layers
        ]

    def _attention(
        self,
        layer: _DenseLayerWeights,
        h: torch.Tensor,
        start_pos: int,
        kv_cache: Optional[DenseLayerKVCache],
    ) -> torch.Tensor:
        B, T, _ = h.shape
        H_q = self.cfg.num_attention_heads
        H_kv = self.cfg.num_key_value_heads
        D = self.cfg.head_dim
        end_pos = start_pos + T
        if end_pos > self.max_seq_len:
            raise ValueError(f"Sequence length {end_pos} exceeds max_seq_len={self.max_seq_len}")

        q = _dense_linear(h, layer.q_proj, layer.q_bias, self.use_hip_bf16, self._hip_ops["linear"]).view(B, T, H_q, D).transpose(1, 2)
        k = _dense_linear(h, layer.k_proj, layer.k_bias, self.use_hip_bf16, self._hip_ops["linear"]).view(B, T, H_kv, D).transpose(1, 2)
        v = _dense_linear(h, layer.v_proj, layer.v_bias, self.use_hip_bf16, self._hip_ops["linear"]).view(B, T, H_kv, D).transpose(1, 2)

        if layer.q_norm is not None:
            q = _rms_norm(q, layer.q_norm, self.cfg.rms_norm_eps, self.cfg.centered_rmsnorm, use_hip_bf16=False)
        if layer.k_norm is not None:
            k = _rms_norm(k, layer.k_norm, self.cfg.rms_norm_eps, self.cfg.centered_rmsnorm, use_hip_bf16=False)

        cos_tab = self.cos_local if layer.is_sliding else self.cos_global
        sin_tab = self.sin_local if layer.is_sliding else self.sin_global
        cos = cos_tab[:, :, start_pos:end_pos, :]
        sin = sin_tab[:, :, start_pos:end_pos, :]
        q, k = _apply_rope(q, k, cos, sin, self.rot_dim)

        if kv_cache is not None:
            kv_cache.k_cache[:, :, start_pos:end_pos, :] = k
            kv_cache.v_cache[:, :, start_pos:end_pos, :] = v
            kv_cache.kv_len = end_pos
            k_full = kv_cache.k_cache[:, :, :end_pos, :]
            v_full = kv_cache.v_cache[:, :, :end_pos, :]
        else:
            k_full = k
            v_full = v

        S = k_full.shape[2]
        if H_kv != H_q:
            groups = H_q // H_kv
            k_exp = k_full.repeat_interleave(groups, dim=1)
            v_exp = v_full.repeat_interleave(groups, dim=1)
        else:
            k_exp = k_full
            v_exp = v_full

        # Compute exact causal + optional sliding-window mask
        need_explicit_mask = (layer.is_sliding and self.cfg.sliding_window is not None) or (
            start_pos > 0 and T > 1
        )
        softcap = self.cfg.attn_logit_softcapping

        if softcap is not None and softcap > 0.0:
            scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * self.cfg.attention_scaling
            scores = torch.tanh(scores / softcap) * softcap
            if self.cfg.is_causal or kv_cache is not None:
                q_pos = torch.arange(start_pos, end_pos, device=h.device).unsqueeze(1)
                k_start = 0 if kv_cache is not None else start_pos
                k_pos = torch.arange(k_start, k_start + S, device=h.device).unsqueeze(0)
                allowed = k_pos <= q_pos
                if layer.is_sliding and self.cfg.sliding_window is not None:
                    allowed = allowed & ((q_pos - k_pos) < self.cfg.sliding_window)
                scores = scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn_w = torch.softmax(scores, dim=-1, dtype=torch.float32)
            out = torch.matmul(attn_w, v_exp.float()).to(h.dtype)
        elif not self.cfg.is_causal and kv_cache is None and not (layer.is_sliding and self.cfg.sliding_window is not None):
            out = sdpa_dispatch(
                q, k_exp, v_exp, is_causal=False, scale=self.cfg.attention_scaling, backend=self.hardware_backend
            )
        elif not need_explicit_mask and start_pos == 0 and T == S:
            out = sdpa_dispatch(
                q, k_exp, v_exp, is_causal=(T > 1), scale=self.cfg.attention_scaling, backend=self.hardware_backend
            )
        elif not need_explicit_mask and T == 1:
            # Single-token decode with full history attends to all [0..end_pos-1]
            out = sdpa_dispatch(
                q, k_exp, v_exp, is_causal=False, scale=self.cfg.attention_scaling, backend=self.hardware_backend
            )
        else:
            q_pos = torch.arange(start_pos, end_pos, device=h.device).unsqueeze(1)
            k_start = 0 if kv_cache is not None else start_pos
            k_pos = torch.arange(k_start, k_start + S, device=h.device).unsqueeze(0)
            allowed = k_pos <= q_pos
            if layer.is_sliding and self.cfg.sliding_window is not None:
                allowed = allowed & ((q_pos - k_pos) < self.cfg.sliding_window)
            attn_mask = torch.zeros((T, S), dtype=q.dtype, device=h.device).masked_fill(
                ~allowed, torch.finfo(q.dtype).min
            )
            out = sdpa_dispatch(
                q, k_exp, v_exp, attn_mask=attn_mask, scale=self.cfg.attention_scaling, backend=self.hardware_backend
            )

        out = out.transpose(1, 2).contiguous().view(B, T, H_q * D)
        return _dense_linear(out, layer.o_proj, layer.o_bias, self.use_hip_bf16, self._hip_ops["linear"])

    def _mlp(self, layer: _DenseLayerWeights, h: torch.Tensor) -> torch.Tensor:
        mid = gate_up_silu_dispatch(
            h,
            layer.gate_proj,
            layer.up_proj,
            gate_up_packed=layer.gate_up_packed,
            activation=self.cfg.hidden_act,
            use_hip_bf16=self.use_hip_bf16,
            hip_gate_up_silu_fn=self._hip_ops["gate_up_silu"],
            hip_linear_fn=self._hip_ops["linear"],
        )
        return _dense_linear(mid, layer.down_proj, None, self.use_hip_bf16, self._hip_ops["linear"])

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[List[DenseLayerKVCache]] = None,
        start_pos: Optional[int] = None,
    ) -> torch.Tensor:
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if start_pos is None:
            start_pos = int(kv_cache[0].kv_len) if (kv_cache is not None and kv_cache) else 0

        h = F.embedding(input_ids, self.embed_tokens)
        if self.cfg.scale_embeddings:
            h = h * math.sqrt(float(self.cfg.hidden_size))

        hip_norm_fn = self._hip_ops["centered_rmsnorm"]
        for i, layer in enumerate(self.layers):
            cache_i = kv_cache[i] if kv_cache is not None else None
            norm_in = _rms_norm(
                h, layer.input_norm, self.cfg.rms_norm_eps, self.cfg.centered_rmsnorm, self.use_hip_bf16, hip_norm_fn
            )
            attn_out = self._attention(layer, norm_in, start_pos, cache_i)
            if self.cfg.use_post_norms and layer.pre_ff_norm is not None:
                # Gemma2 / Gemma3 pre+post residual norm sandwich
                attn_out = _rms_norm(
                    attn_out, layer.post_attn_norm, self.cfg.rms_norm_eps, self.cfg.centered_rmsnorm, self.use_hip_bf16, hip_norm_fn
                )
                h = h + attn_out
                ff_in = _rms_norm(
                    h, layer.pre_ff_norm, self.cfg.rms_norm_eps, self.cfg.centered_rmsnorm, self.use_hip_bf16, hip_norm_fn
                )
                mlp_out = self._mlp(layer, ff_in)
                if layer.post_ff_norm is not None:
                    mlp_out = _rms_norm(
                        mlp_out, layer.post_ff_norm, self.cfg.rms_norm_eps, self.cfg.centered_rmsnorm, self.use_hip_bf16, hip_norm_fn
                    )
                h = h + mlp_out
            else:
                h = h + attn_out
                ff_in = _rms_norm(
                    h, layer.post_attn_norm, self.cfg.rms_norm_eps, self.cfg.centered_rmsnorm, self.use_hip_bf16, hip_norm_fn
                )
                h = h + self._mlp(layer, ff_in)

        h = _rms_norm(
            h, self.final_norm, self.cfg.rms_norm_eps, self.cfg.centered_rmsnorm, self.use_hip_bf16, hip_norm_fn
        )
        logits = _dense_linear(h, self.lm_head, None, self.use_hip_bf16, self._hip_ops["linear"])
        if self.cfg.final_logit_softcapping is not None and self.cfg.final_logit_softcapping > 0.0:
            cap = self.cfg.final_logit_softcapping
            logits = torch.tanh(logits.float() / cap) * cap
        return logits

    @staticmethod
    def _sample_next(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 1.0, generator: Optional[torch.Generator] = None) -> int:
        if temperature <= 0.0:
            return int(logits.argmax(dim=-1).item())
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_p, sorted_i = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            mask = (cum - sorted_p) > top_p
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-12)
            idx = torch.multinomial(sorted_p, 1, generator=generator)
            return int(sorted_i.gather(-1, idx).item())
        return int(torch.multinomial(probs, 1, generator=generator).item())

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: List[int] | torch.Tensor,
        max_new_tokens: int = 16,
        eos_id: Optional[int] = None,
    ) -> List[int]:
        ids = input_ids.tolist()[0] if isinstance(input_ids, torch.Tensor) and input_ids.dim() == 2 else (
            input_ids.tolist() if isinstance(input_ids, torch.Tensor) else list(input_ids)
        )
        gens, _, _, _, _ = self.generate([ids], max_new=max_new_tokens, eos_id=eos_id)
        return gens[0]

    @torch.no_grad()
    def generate(
        self,
        prompts: List[List[int]],
        max_new: int = 32,
        eos_id: Optional[int] = None,
        use_graph: bool = False,
        temperatures: Optional[List[float]] = None,
        top_ps: Optional[List[float]] = None,
        seeds: Optional[List[Optional[int]]] = None,
        **_: Any,
    ) -> Tuple[List[List[int]], float, float, int, Dict[str, Any]]:
        """Generate continuations matching the agnos.server contract."""
        _ = use_graph
        B = len(prompts)
        out_seqs: List[List[int]] = [[] for _ in range(B)]
        prefill_s = 0.0
        decode_s = 0.0
        if B == 0 or max_new <= 0:
            return out_seqs, prefill_s, decode_s, 0, {
                "backend": self.backend_name,
                "hardware_backend": self.hardware_backend_name,
            }

        eos = self.eos_token_id if eos_id is None else eos_id
        for b, prompt in enumerate(prompts):
            temp = float(temperatures[b]) if temperatures else 0.0
            top_p = float(top_ps[b]) if top_ps else 1.0
            seed = seeds[b] if seeds else None
            gen = None
            if seed is not None and temp > 0.0:
                gen = torch.Generator(device=self.device)
                gen.manual_seed(int(seed))

            max_ctx = min(self.max_seq_len, len(prompt) + max_new)
            cache = self.init_kv_cache(1, max_seq_len=max_ctx)
            inp = torch.tensor([prompt], dtype=torch.long, device=self.device)

            t0 = time.monotonic()
            logits = self.forward(inp, kv_cache=cache, start_pos=0)
            prefill_s += time.monotonic() - t0

            tok = self._sample_next(logits[0, -1], temperature=temp, top_p=top_p, generator=gen)
            out_seqs[b].append(tok)
            if eos is not None and tok == eos:
                continue

            td0 = time.monotonic()
            for _step in range(max_new - 1):
                if cache[0].kv_len >= max_ctx:
                    break
                cur = torch.tensor([[tok]], dtype=torch.long, device=self.device)
                logits = self.forward(cur, kv_cache=cache, start_pos=cache[0].kv_len)
                tok = self._sample_next(logits[0, -1], temperature=temp, top_p=top_p, generator=gen)
                out_seqs[b].append(tok)
                if eos is not None and tok == eos:
                    break
            decode_s += time.monotonic() - td0

        total_new = sum(len(s) for s in out_seqs)
        return out_seqs, prefill_s, decode_s, total_new, {
            "backend": self.backend_name,
            "hardware_backend": self.hardware_backend_name,
        }
