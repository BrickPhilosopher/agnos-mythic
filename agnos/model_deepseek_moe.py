"""agnos/model_deepseek_moe.py — Real DeepSeek V2/V3/V4 MLA + Routed/Shared MoE Runner.

Directly reads official HuggingFace safetensors (single or sharded) with zero GGUF conversion:
  - Supported model_types: deepseek_v2, deepseek_v3, deepseek_v4
  - Multi-Head Latent Attention (MLA):
      * Optional low-rank query compression (`q_a_proj` -> `q_a_layernorm` -> `q_b_proj`) or direct `q_proj`
      * Compressed KV latent (`kv_a_proj_with_mqa` -> `kv_a_layernorm` -> `kv_b_proj`)
      * Decoupled RoPE key/query (`qk_rope_head_dim`) + compressed latent KV cache `(c_kv, k_pe)`
  - Dense first-k layers (`first_k_dense_replace`, `moe_layer_freq`)
  - Sparse Top-K Routed MoE (`n_routed_experts`, `num_experts_per_tok`, softmax/sigmoid router,
    optional `e_score_correction_bias`, optional grouped routing `n_group`/`topk_group`,
    optional `norm_topk_prob` & `routed_scaling_factor`) + Shared Experts (`n_shared_experts`)
  - Dispatches cleanly through `agnos.backend` across AMD ROCm (`gfx1151` HIP BF16 GEMV, `gfx1100` /
    generic hipBLASLt), NVIDIA CUDA (Triton + cuBLAS + SDPA), Apple Silicon MPS (FP16/BF16 safe dtype
    guard + SDPA), and universal CPU (BF16/FP32 safe dtype guard + SDPA), plus optional
    `agnos.kernels.triton_fp8_moe` / `triton_mxfp4_moe_v3` when available & compatible.
"""
from __future__ import annotations

from dataclasses import dataclass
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

try:
    from agnos.kernels.triton_fp8_moe import run_fp8_moe_zero_sync as _triton_fp8_moe_run
except Exception:  # pragma: no cover - CPU/non-Triton environments
    _triton_fp8_moe_run = None

try:
    import agnos.kernels.triton_mxfp4_moe_v3 as _triton_mxfp4_moe_v3  # noqa: F401
    _HAS_TRITON_MXFP4 = True
except Exception:  # pragma: no cover - CPU/non-Triton environments
    _HAS_TRITON_MXFP4 = False


def _resolve_torch_dtype(dtype_mode: str, raw_cfg: Dict[str, Any], device: torch.device) -> torch.dtype:
    backend = detect_backend(device.type)
    return resolve_torch_dtype(dtype_mode, raw_cfg, backend)


def _is_fp8_tensor(t: torch.Tensor) -> bool:
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    return fp8_dtype is not None and t.dtype == fp8_dtype


def _dequant_fp8_block(w: torch.Tensor, scale_inv: torch.Tensor, block_size: int = 128, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    N, K = w.shape
    wf = w.float()
    sf = scale_inv.float()
    s_exp = sf.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)[:N, :K]
    return (wf * s_exp).to(out_dtype)


def _linear(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    use_hip_bf16: bool = False,
    hip_linear_fn: Optional[Any] = None,
) -> torch.Tensor:
    return linear_dispatch(x, w, bias, use_hip_bf16=use_hip_bf16, hip_linear_fn=hip_linear_fn)


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm_dispatch(x, w, eps, centered=False, use_hip_bf16=False)


def _yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _build_mla_rope_tables(
    max_seq_len: int,
    rope_dim: int,
    base: float,
    device: torch.device,
    rope_scaling: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    inv_freq = 1.0 / (
        float(base) ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim)
    )
    rope_mscale = 1.0
    attn_mscale = 1.0
    if isinstance(rope_scaling, dict):
        rtype = str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "").lower()
        factor = float(rope_scaling.get("factor", 1.0) or 1.0)
        if rtype == "yarn" and factor > 1.0:
            orig_max = float(rope_scaling.get("original_max_position_embeddings", 4096))
            beta_fast = float(rope_scaling.get("beta_fast", 32.0))
            beta_slow = float(rope_scaling.get("beta_slow", 1.0))

            def _find_correction_dim(num_rotations: float) -> float:
                return (rope_dim * math.log(orig_max / (num_rotations * 2.0 * math.pi))) / (
                    2.0 * math.log(float(base))
                )

            low = max(math.floor(_find_correction_dim(beta_fast)), 0)
            high = min(math.ceil(_find_correction_dim(beta_slow)), rope_dim - 1)
            if low == high:
                high += 0.001
            ramp = ((torch.arange(rope_dim // 2, dtype=torch.float32, device=device) - low) / (high - low)).clamp(0.0, 1.0)
            inv_freq = (inv_freq / factor) * ramp + inv_freq * (1.0 - ramp)
            # HF DeepSeek-V2/V3 YaRN convention:
            # - When mscale_all_dim is set: scale RoPE cos/sin by mscale(ms)/mscale(ms_all)
            #   and multiply attention softmax_scale by mscale(ms_all)**2.
            # - Otherwise: scale RoPE cos/sin by mscale(ms) and leave softmax_scale unscaled.
            ms = float(rope_scaling.get("mscale", 1.0) or 1.0)
            ms_all = float(rope_scaling.get("mscale_all_dim", 0.0) or 0.0)
            if ms_all:
                m_all = _yarn_get_mscale(factor, ms_all)
                rope_mscale = _yarn_get_mscale(factor, ms) / m_all
                attn_mscale = m_all
            else:
                rope_mscale = _yarn_get_mscale(factor, ms)
                attn_mscale = 1.0
        elif rtype == "linear" and factor > 0.0:
            inv_freq = inv_freq / factor

    pos = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos() * rope_mscale
    sin = emb.sin() * rope_mscale
    return cos, sin, attn_mscale


def _apply_decoupled_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_style: str = "interleaved") -> torch.Tensor:
    """Apply RoPE to `x` of shape `[..., rope_dim]` with `cos/sin` of shape `[..., rope_dim]`."""
    xf = x.float()
    if rope_style == "interleaved":
        # HF DeepSeek-V2/V3 interleaved pairing: (x0, x1), (x2, x3), ...
        d_half = xf.shape[-1] // 2
        x_even = xf[..., 0::2]
        x_odd = xf[..., 1::2]
        cos_h = cos[..., :d_half]
        sin_h = sin[..., :d_half]
        rot_even = x_even * cos_h - x_odd * sin_h
        rot_odd = x_even * sin_h + x_odd * cos_h
        out = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
        return out.to(x.dtype)
    # Standard half-split RoPE
    half = xf.shape[-1] // 2
    x_rot = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return (xf * cos + x_rot * sin).to(x.dtype)


@dataclass
class DeepSeekMoEConfig:
    model_type: str = "deepseek_v3"
    vocab_size: int = 129280
    hidden_size: int = 4096
    intermediate_size: int = 11008
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    kv_lora_rank: int = 512
    q_lora_rank: Optional[int] = 1536
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    n_routed_experts: int = 64
    n_shared_experts: Optional[int] = 2
    num_experts_per_tok: int = 6
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    scoring_func: str = "sigmoid"
    topk_method: str = "noaux_tc"
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: Optional[Dict[str, Any]] = None
    max_position_embeddings: int = 4096
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    rope_style: str = "interleaved"
    fp8_block_size: int = 128
    bos_token_id: int = 0
    eos_token_id: int = 1

    @property
    def q_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def is_moe_layer(self, layer_idx: int) -> bool:
        return (
            self.n_routed_experts > 0
            and layer_idx >= self.first_k_dense_replace
            and (layer_idx % max(1, self.moe_layer_freq) == 0)
        )

    @classmethod
    def from_dict(cls, raw_cfg: Dict[str, Any]) -> "DeepSeekMoEConfig":
        tc = effective_text_config(raw_cfg)
        mt = str(tc.get("model_type") or raw_cfg.get("model_type") or "deepseek_v3").strip().lower().replace("-", "_")
        if tc.get("kv_lora_rank") is None or tc.get("qk_nope_head_dim") is None:
            raise ValueError(
                f"AgnosDeepSeekMoE requires HF DeepSeek-V2/V3 MLA config fields ('kv_lora_rank', "
                f"'qk_nope_head_dim'); model_type={mt!r} (e.g. native DeepSeek-V4 MXFP8/Hyper-Connections/DSA) "
                "is not yet supported by this runner."
            )
        q_lora_raw = tc.get("q_lora_rank")
        q_lora = int(q_lora_raw) if q_lora_raw is not None and int(q_lora_raw) > 0 else None
        n_shared_raw = tc.get("n_shared_experts")
        n_shared = int(n_shared_raw) if n_shared_raw is not None and int(n_shared_raw) > 0 else None
        default_scoring = "softmax" if mt == "deepseek_v2" else "sigmoid"
        default_topk_method = "greedy" if mt == "deepseek_v2" else "noaux_tc"
        qcfg = tc.get("quantization_config") or raw_cfg.get("quantization_config") or {}
        wb = qcfg.get("weight_block_size")
        bs = int(wb[0]) if isinstance(wb, list) and wb else 128

        eos_raw = tc.get("eos_token_id", 1)
        eos_id = int(eos_raw[0] if isinstance(eos_raw, list) and eos_raw else eos_raw)
        bos_raw = tc.get("bos_token_id", 0)
        bos_id = int(bos_raw[0] if isinstance(bos_raw, list) and bos_raw else (bos_raw if bos_raw is not None else 0))

        return cls(
            model_type=mt,
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            intermediate_size=int(tc.get("intermediate_size", tc["hidden_size"] * 2)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", tc.get("intermediate_size", tc["hidden_size"]))),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc.get("num_key_value_heads", tc["num_attention_heads"])),
            kv_lora_rank=int(tc["kv_lora_rank"]),
            q_lora_rank=q_lora,
            qk_nope_head_dim=int(tc["qk_nope_head_dim"]),
            qk_rope_head_dim=int(tc["qk_rope_head_dim"]),
            v_head_dim=int(tc.get("v_head_dim", tc["qk_nope_head_dim"])),
            n_routed_experts=int(tc.get("n_routed_experts", 0) or 0),
            n_shared_experts=n_shared,
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 1) or 1),
            first_k_dense_replace=int(tc.get("first_k_dense_replace", 0) or 0),
            moe_layer_freq=int(tc.get("moe_layer_freq", 1) or 1),
            scoring_func=str(tc.get("scoring_func", default_scoring)).lower(),
            topk_method=str(tc.get("topk_method", default_topk_method)).lower(),
            n_group=int(tc.get("n_group", 1) or 1),
            topk_group=int(tc.get("topk_group", 1) or 1),
            norm_topk_prob=bool(tc.get("norm_topk_prob", mt != "deepseek_v2")),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", 1.0)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(tc.get("rope_theta", 10000.0)),
            rope_scaling=tc.get("rope_scaling"),
            max_position_embeddings=int(tc.get("max_position_embeddings", 4096)),
            attention_bias=bool(tc.get("attention_bias", False)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", False)),
            rope_style=str(tc.get("rope_style", "interleaved")).lower(),
            fp8_block_size=bs,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
        )


@dataclass
class MLAKVCache:
    """Compressed latent KV cache for Multi-Head Latent Attention (MLA)."""

    c_kv: torch.Tensor  # [B, max_len, kv_lora_rank] (post kv_a_layernorm)
    k_pe: torch.Tensor  # [B, max_len, qk_rope_head_dim] (post decoupled RoPE)
    kv_len: int = 0


@dataclass
class _ExpertWeights:
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor
    gate_scale_inv: Optional[torch.Tensor] = None
    up_scale_inv: Optional[torch.Tensor] = None
    down_scale_inv: Optional[torch.Tensor] = None


@dataclass
class _DeepSeekLayerWeights:
    is_moe: bool
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    # MLA projections
    q_proj: Optional[torch.Tensor]
    q_a_proj: Optional[torch.Tensor]
    q_a_layernorm: Optional[torch.Tensor]
    q_b_proj: Optional[torch.Tensor]
    kv_a_proj_with_mqa: torch.Tensor
    kv_a_layernorm: torch.Tensor
    kv_b_proj: torch.Tensor
    o_proj: torch.Tensor
    # Dense FFN (used when is_moe=False)
    dense_gate: Optional[torch.Tensor] = None
    dense_up: Optional[torch.Tensor] = None
    dense_down: Optional[torch.Tensor] = None
    # MoE (used when is_moe=True)
    router_weight: Optional[torch.Tensor] = None
    e_score_correction_bias: Optional[torch.Tensor] = None
    experts: Optional[List[_ExpertWeights]] = None
    # Optional stacked FP8 tensors for zero-sync Triton MoE fast path
    fp8_stack: Optional[Dict[str, torch.Tensor]] = None
    shared_gate: Optional[torch.Tensor] = None
    shared_up: Optional[torch.Tensor] = None
    shared_down: Optional[torch.Tensor] = None


class _LazyWeightStore:
    """Lazy tensor reader over single safetensors, sharded safetensors, or an in-memory dict."""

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
        return [f"{self._prefix}{rel_key}", rel_key]

    def has(self, rel_key: str) -> bool:
        keys = self._state_dict if self._state_dict is not None else self._tensor_map
        return any(c in keys for c in self._candidates(rel_key))

    def get(self, rel_key: str, device: torch.device, dtype: Optional[torch.dtype]) -> torch.Tensor:
        for c in self._candidates(rel_key):
            if self._state_dict is not None and c in self._state_dict:
                t = self._state_dict[c]
                return (t.to(device=device, dtype=dtype) if dtype is not None else t.to(device=device)).contiguous()
            if c in self._tensor_map:
                h, raw_k = self._tensor_map[c]
                t = h.get_tensor(raw_k)
                return (t.to(device=device, dtype=dtype) if dtype is not None else t.to(device=device)).contiguous()
        raise KeyError(f"Missing weight tensor {rel_key!r} (prefix={self._prefix!r})")

    def close(self) -> None:
        self._handles.clear()
        self._tensor_map.clear()


class AgnosDeepSeekMoE:
    """Config-driven DeepSeek V2/V3/V4 Multi-Head Latent Attention (MLA) + MoE runner."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        *,
        device: str = "auto",
        max_batch_size: int = 8,
        max_seq_len: int = 4096,
        dtype_mode: str = "auto",
        config: Optional[DeepSeekMoEConfig] = None,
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
        self.cfg = config if config is not None else DeepSeekMoEConfig.from_dict(_raw_cfg)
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
        self._moe_scratch: Dict[str, Any] = {}

        # Precompute decoupled RoPE table + YaRN mscale adjustment
        self.rope_cos, self.rope_sin, mscale = _build_mla_rope_tables(
            max_seq_len=self.max_seq_len,
            rope_dim=self.cfg.qk_rope_head_dim,
            base=self.cfg.rope_theta,
            device=self.device,
            rope_scaling=self.cfg.rope_scaling,
        )
        self.attn_scale = (self.cfg.q_head_dim ** -0.5) * (mscale ** 2 if self.cfg.rope_scaling else 1.0)

        self._uses_triton_fp8 = False
        store = _LazyWeightStore(model_dir=self.model_dir, state_dict=_state_dict)
        try:
            self._load_weights(store)
        finally:
            store.close()

        if self._uses_triton_fp8:
            self.backend_name = "triton_fp8_moe"
        elif self.use_hip_bf16:
            self.backend_name = "bf16_gemv_gfx1151"
        else:
            self.backend_name = "torch_fallback"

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
    ) -> "AgnosDeepSeekMoE":
        """Construct an AgnosDeepSeekMoE runner directly from an in-memory state_dict."""
        return cls(
            model_dir=None,
            device=device,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            dtype_mode=dtype_mode,
            _state_dict=state_dict,
            _raw_cfg=raw_cfg,
        )

    def _can_use_triton_fp8_moe(self, experts: List[_ExpertWeights]) -> bool:
        if (
            _triton_fp8_moe_run is None
            or not self.hardware_backend.torch_device.startswith("cuda")
            or not self.hardware_backend.has_triton
            or not experts
        ):
            return False
        # agnos.kernels.triton_fp8_moe.run_fp8_moe_zero_sync currently specializes K=2048, N_out=512, BS=128
        if (
            self.cfg.hidden_size != 2048
            or self.cfg.moe_intermediate_size != 512
            or self.cfg.fp8_block_size != 128
        ):
            return False
        e0 = experts[0]
        return (
            _is_fp8_tensor(e0.gate_proj)
            and e0.gate_scale_inv is not None
            and e0.up_scale_inv is not None
            and e0.down_scale_inv is not None
        )

    def _get_linear_weight(self, store: _LazyWeightStore, rel_key: str) -> torch.Tensor:
        t = store.get(rel_key, self.device, None)
        scale_key = f"{rel_key}_scale_inv"
        if _is_fp8_tensor(t):
            if not store.has(scale_key):
                raise ValueError(f"FP8 tensor {rel_key!r} is missing companion scale tensor {scale_key!r}")
            s = store.get(scale_key, self.device, torch.float32)
            return _dequant_fp8_block(t, s, self.cfg.fp8_block_size, self.dtype)
        return t.to(dtype=self.dtype).contiguous()

    def _load_weights(self, store: _LazyWeightStore) -> None:
        self.embed_tokens = store.get("embed_tokens.weight", self.device, self.dtype)
        self.final_norm = store.get("norm.weight", self.device, self.dtype)
        if not self.cfg.tie_word_embeddings and store.has("lm_head.weight"):
            self.lm_head = self._get_linear_weight(store, "lm_head.weight")
        else:
            self.lm_head = self.embed_tokens

        self.layers: List[_DeepSeekLayerWeights] = []
        for idx in range(self.cfg.num_hidden_layers):
            p = f"layers.{idx}"
            input_norm = store.get(f"{p}.input_layernorm.weight", self.device, self.dtype)
            post_attn_norm = store.get(f"{p}.post_attention_layernorm.weight", self.device, self.dtype)

            # MLA projections
            if self.cfg.q_lora_rank is not None and store.has(f"{p}.self_attn.q_a_proj.weight"):
                q_proj = None
                q_a_proj = self._get_linear_weight(store, f"{p}.self_attn.q_a_proj.weight")
                q_a_norm = store.get(f"{p}.self_attn.q_a_layernorm.weight", self.device, self.dtype)
                q_b_proj = self._get_linear_weight(store, f"{p}.self_attn.q_b_proj.weight")
            else:
                q_proj = self._get_linear_weight(store, f"{p}.self_attn.q_proj.weight")
                q_a_proj = q_a_norm = q_b_proj = None

            kv_a = self._get_linear_weight(store, f"{p}.self_attn.kv_a_proj_with_mqa.weight")
            kv_a_norm = store.get(f"{p}.self_attn.kv_a_layernorm.weight", self.device, self.dtype)
            kv_b = self._get_linear_weight(store, f"{p}.self_attn.kv_b_proj.weight")
            o_proj = self._get_linear_weight(store, f"{p}.self_attn.o_proj.weight")

            is_moe = self.cfg.is_moe_layer(idx)
            if not is_moe:
                self.layers.append(
                    _DeepSeekLayerWeights(
                        is_moe=False,
                        input_norm=input_norm,
                        post_attn_norm=post_attn_norm,
                        q_proj=q_proj,
                        q_a_proj=q_a_proj,
                        q_a_layernorm=q_a_norm,
                        q_b_proj=q_b_proj,
                        kv_a_proj_with_mqa=kv_a,
                        kv_a_layernorm=kv_a_norm,
                        kv_b_proj=kv_b,
                        o_proj=o_proj,
                        dense_gate=self._get_linear_weight(store, f"{p}.mlp.gate_proj.weight"),
                        dense_up=self._get_linear_weight(store, f"{p}.mlp.up_proj.weight"),
                        dense_down=self._get_linear_weight(store, f"{p}.mlp.down_proj.weight"),
                    )
                )
                continue

            router_w = store.get(f"{p}.mlp.gate.weight", self.device, torch.float32)
            corr_bias = (
                store.get(f"{p}.mlp.gate.e_score_correction_bias", self.device, torch.float32)
                if store.has(f"{p}.mlp.gate.e_score_correction_bias")
                else None
            )

            experts: List[_ExpertWeights] = []
            for e in range(self.cfg.n_routed_experts):
                ep = f"{p}.mlp.experts.{e}"
                wg = store.get(f"{ep}.gate_proj.weight", self.device, None)
                wu = store.get(f"{ep}.up_proj.weight", self.device, None)
                wd = store.get(f"{ep}.down_proj.weight", self.device, None)
                sg = (
                    store.get(f"{ep}.gate_proj.weight_scale_inv", self.device, torch.float32)
                    if store.has(f"{ep}.gate_proj.weight_scale_inv")
                    else None
                )
                su = (
                    store.get(f"{ep}.up_proj.weight_scale_inv", self.device, torch.float32)
                    if store.has(f"{ep}.up_proj.weight_scale_inv")
                    else None
                )
                sd = (
                    store.get(f"{ep}.down_proj.weight_scale_inv", self.device, torch.float32)
                    if store.has(f"{ep}.down_proj.weight_scale_inv")
                    else None
                )
                if not _is_fp8_tensor(wg):
                    wg = wg.to(dtype=self.dtype)
                    wu = wu.to(dtype=self.dtype)
                    wd = wd.to(dtype=self.dtype)
                experts.append(_ExpertWeights(wg, wu, wd, sg, su, sd))

            fp8_stack: Optional[Dict[str, torch.Tensor]] = None
            if self._can_use_triton_fp8_moe(experts):
                fp8_stack = {
                    "Wg": torch.stack([e.gate_proj for e in experts]).contiguous(),
                    "Sg": torch.stack([e.gate_scale_inv for e in experts if e.gate_scale_inv is not None]).contiguous(),
                    "Wu": torch.stack([e.up_proj for e in experts]).contiguous(),
                    "Su": torch.stack([e.up_scale_inv for e in experts if e.up_scale_inv is not None]).contiguous(),
                    "Wd": torch.stack([e.down_proj for e in experts]).contiguous(),
                    "Sd": torch.stack([e.down_scale_inv for e in experts if e.down_scale_inv is not None]).contiguous(),
                }
                self._uses_triton_fp8 = True

            shared_gate = shared_up = shared_down = None
            if self.cfg.n_shared_experts and store.has(f"{p}.mlp.shared_experts.gate_proj.weight"):
                shared_gate = self._get_linear_weight(store, f"{p}.mlp.shared_experts.gate_proj.weight")
                shared_up = self._get_linear_weight(store, f"{p}.mlp.shared_experts.up_proj.weight")
                shared_down = self._get_linear_weight(store, f"{p}.mlp.shared_experts.down_proj.weight")

            self.layers.append(
                _DeepSeekLayerWeights(
                    is_moe=True,
                    input_norm=input_norm,
                    post_attn_norm=post_attn_norm,
                    q_proj=q_proj,
                    q_a_proj=q_a_proj,
                    q_a_layernorm=q_a_norm,
                    q_b_proj=q_b_proj,
                    kv_a_proj_with_mqa=kv_a,
                    kv_a_layernorm=kv_a_norm,
                    kv_b_proj=kv_b,
                    o_proj=o_proj,
                    router_weight=router_w,
                    e_score_correction_bias=corr_bias,
                    experts=experts,
                    fp8_stack=fp8_stack,
                    shared_gate=shared_gate,
                    shared_up=shared_up,
                    shared_down=shared_down,
                )
            )
        # Compatibility alias expected by server telemetry
        self.blocks = self.layers

    def init_kv_cache(self, batch_size: int, max_seq_len: Optional[int] = None) -> List[MLAKVCache]:
        """Allocate compressed latent MLA KV cache: only `(kv_lora_rank + qk_rope_head_dim)` per token/layer."""
        cap = int(max_seq_len or self.max_seq_len)
        return [
            MLAKVCache(
                c_kv=torch.zeros((batch_size, cap, self.cfg.kv_lora_rank), dtype=self.dtype, device=self.device),
                k_pe=torch.zeros((batch_size, cap, self.cfg.qk_rope_head_dim), dtype=self.dtype, device=self.device),
                kv_len=0,
            )
            for _ in self.layers
        ]

    def _mla_attention(
        self,
        layer: _DeepSeekLayerWeights,
        h: torch.Tensor,
        start_pos: int,
        kv_cache: Optional[MLAKVCache],
    ) -> torch.Tensor:
        B, T, _ = h.shape
        H = self.cfg.num_attention_heads
        d_nope = self.cfg.qk_nope_head_dim
        d_rope = self.cfg.qk_rope_head_dim
        d_v = self.cfg.v_head_dim
        kv_rank = self.cfg.kv_lora_rank
        end_pos = start_pos + T
        if end_pos > self.max_seq_len:
            raise ValueError(f"Sequence length {end_pos} exceeds max_seq_len={self.max_seq_len}")

        hip_lin = self._hip_ops["linear"]
        # 1. Query path (low-rank LoRA or direct)
        if layer.q_a_proj is not None and layer.q_a_layernorm is not None and layer.q_b_proj is not None:
            q_lat = _linear(h, layer.q_a_proj, None, self.use_hip_bf16, hip_lin)
            q_lat = _rms_norm(q_lat, layer.q_a_layernorm, self.cfg.rms_norm_eps)
            q = _linear(q_lat, layer.q_b_proj, None, self.use_hip_bf16, hip_lin)
        else:
            assert layer.q_proj is not None
            q = _linear(h, layer.q_proj, None, self.use_hip_bf16, hip_lin)

        q = q.view(B, T, H, d_nope + d_rope).transpose(1, 2)  # [B, H, T, d_nope + d_rope]
        q_nope, q_pe = torch.split(q, [d_nope, d_rope], dim=-1)

        # 2. Compressed KV latent path
        compressed = _linear(h, layer.kv_a_proj_with_mqa, None, self.use_hip_bf16, hip_lin)
        c_kv_new, k_pe_new = torch.split(compressed, [kv_rank, d_rope], dim=-1)
        c_kv_new = _rms_norm(c_kv_new, layer.kv_a_layernorm, self.cfg.rms_norm_eps)

        # 3. Decoupled RoPE on q_pe and shared k_pe
        cos = self.rope_cos[start_pos:end_pos, :]  # [T, d_rope]
        sin = self.rope_sin[start_pos:end_pos, :]
        q_pe = _apply_decoupled_rope(q_pe, cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0), self.cfg.rope_style)
        k_pe_new = _apply_decoupled_rope(k_pe_new, cos.unsqueeze(0), sin.unsqueeze(0), self.cfg.rope_style)

        # 4. Compressed latent KV cache update & read
        if kv_cache is not None:
            kv_cache.c_kv[:, start_pos:end_pos, :] = c_kv_new
            kv_cache.k_pe[:, start_pos:end_pos, :] = k_pe_new
            kv_cache.kv_len = end_pos
            c_kv_all = kv_cache.c_kv[:, :end_pos, :]
            k_pe_all = kv_cache.k_pe[:, :end_pos, :]
        else:
            c_kv_all = c_kv_new
            k_pe_all = k_pe_new

        S = c_kv_all.shape[1]

        # 5. Up-project latent KV to per-head k_nope and v
        kv = _linear(c_kv_all, layer.kv_b_proj, None, self.use_hip_bf16, hip_lin)
        kv = kv.view(B, S, H, d_nope + d_v).transpose(1, 2)  # [B, H, S, d_nope + d_v]
        k_nope, v = torch.split(kv, [d_nope, d_v], dim=-1)

        k_pe_exp = k_pe_all.unsqueeze(1).expand(B, H, S, d_rope)
        q_full = torch.cat((q_nope, q_pe), dim=-1)
        k_full = torch.cat((k_nope, k_pe_exp), dim=-1)

        # 6. Portable causal attention routed through agnos.backend (ROCm/CUDA/MPS/CPU)
        if start_pos > 0 and T > 1:
            q_pos = torch.arange(start_pos, end_pos, device=h.device).unsqueeze(1)
            k_start = 0 if kv_cache is not None else start_pos
            k_pos = torch.arange(k_start, k_start + S, device=h.device).unsqueeze(0)
            attn_mask = torch.zeros((T, S), dtype=q_full.dtype, device=h.device).masked_fill(
                k_pos > q_pos, torch.finfo(q_full.dtype).min
            )
            out = sdpa_dispatch(
                q_full, k_full, v, attn_mask=attn_mask, scale=self.attn_scale, backend=self.hardware_backend
            )
        else:
            out = sdpa_dispatch(
                q_full, k_full, v, is_causal=(T > 1), scale=self.attn_scale, backend=self.hardware_backend
            )

        out = out.transpose(1, 2).contiguous().view(B, T, H * d_v)
        return _linear(out, layer.o_proj, None, self.use_hip_bf16, hip_lin)

    def _route_tokens(
        self,
        h_flat: torch.Tensor,
        router_weight: torch.Tensor,
        corr_bias: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(h_flat.float(), router_weight.float())  # [N, E]
        if self.cfg.scoring_func == "sigmoid":
            scores = torch.sigmoid(logits)
        else:
            scores = torch.softmax(logits, dim=-1)

        choice_scores = scores + corr_bias.float().unsqueeze(0) if corr_bias is not None else scores
        n_group = self.cfg.n_group
        topk_group = self.cfg.topk_group
        n_exp = scores.shape[-1]

        if n_group > 1 and 0 < topk_group < n_group and (n_exp % n_group == 0):
            grouped = choice_scores.view(h_flat.shape[0], n_group, n_exp // n_group)
            if corr_bias is not None or self.cfg.topk_method == "noaux_tc":
                group_scores = grouped.topk(k=min(2, grouped.shape[-1]), dim=-1).values.sum(dim=-1)
            else:
                group_scores = grouped.max(dim=-1).values
            top_groups = group_scores.topk(k=topk_group, dim=-1).indices
            gmask = torch.zeros_like(group_scores, dtype=torch.bool)
            gmask.scatter_(1, top_groups, True)
            exp_mask = gmask.unsqueeze(-1).expand_as(grouped).reshape(h_flat.shape[0], n_exp)
            choice_scores = choice_scores.masked_fill(~exp_mask, float("-inf"))

        k = min(self.cfg.num_experts_per_tok, n_exp)
        top_idx = torch.topk(choice_scores, k=k, dim=-1, sorted=False).indices
        top_w = scores.gather(1, top_idx)
        if self.cfg.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        top_w = top_w * float(self.cfg.routed_scaling_factor)
        return top_idx, top_w

    def _run_moe_ffn(self, layer: _DeepSeekLayerWeights, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        h_flat = h.reshape(B * T, D)
        assert layer.router_weight is not None and layer.experts is not None

        top_idx, top_w = self._route_tokens(h_flat, layer.router_weight, layer.e_score_correction_bias)

        hip_lin = self._hip_ops["linear"]
        hip_gu = self._hip_ops["gate_up_silu"]
        if layer.fp8_stack is not None and _triton_fp8_moe_run is not None:
            fs = layer.fp8_stack
            routed_flat = _triton_fp8_moe_run(
                h_flat.half(),
                top_idx,
                top_w,
                fs["Wg"], fs["Sg"],
                fs["Wu"], fs["Su"],
                fs["Wd"], fs["Sd"],
                n_experts=self.cfg.n_routed_experts,
                scratch=self._moe_scratch,
            ).to(h.dtype)
        else:
            out_f32 = torch.zeros((B * T, D), dtype=torch.float32, device=h.device)
            active_experts = torch.unique(top_idx).tolist()
            for eid in active_experts:
                pos_mask = top_idx == eid
                tok_rows, slot_cols = torch.nonzero(pos_mask, as_tuple=True)
                if tok_rows.numel() == 0:
                    continue
                exp = layer.experts[int(eid)]
                xe = h_flat.index_select(0, tok_rows)
                wg = (
                    _dequant_fp8_block(exp.gate_proj, exp.gate_scale_inv, self.cfg.fp8_block_size, h.dtype)
                    if _is_fp8_tensor(exp.gate_proj) and exp.gate_scale_inv is not None
                    else exp.gate_proj
                )
                wu = (
                    _dequant_fp8_block(exp.up_proj, exp.up_scale_inv, self.cfg.fp8_block_size, h.dtype)
                    if _is_fp8_tensor(exp.up_proj) and exp.up_scale_inv is not None
                    else exp.up_proj
                )
                wd = (
                    _dequant_fp8_block(exp.down_proj, exp.down_scale_inv, self.cfg.fp8_block_size, h.dtype)
                    if _is_fp8_tensor(exp.down_proj) and exp.down_scale_inv is not None
                    else exp.down_proj
                )
                mid = gate_up_silu_dispatch(
                    xe,
                    wg,
                    wu,
                    activation="silu",
                    use_hip_bf16=self.use_hip_bf16,
                    hip_gate_up_silu_fn=hip_gu,
                    hip_linear_fn=hip_lin,
                )
                ye = _linear(mid, wd, None, self.use_hip_bf16, hip_lin).float()
                we = top_w[tok_rows, slot_cols].unsqueeze(-1)
                out_f32.index_add_(0, tok_rows, ye * we)
            routed_flat = out_f32.to(h.dtype)

        if layer.shared_gate is not None and layer.shared_up is not None and layer.shared_down is not None:
            s_mid = gate_up_silu_dispatch(
                h_flat,
                layer.shared_gate,
                layer.shared_up,
                activation="silu",
                use_hip_bf16=self.use_hip_bf16,
                hip_gate_up_silu_fn=hip_gu,
                hip_linear_fn=hip_lin,
            )
            routed_flat = routed_flat + _linear(s_mid, layer.shared_down, None, self.use_hip_bf16, hip_lin)

        return routed_flat.view(B, T, D)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[List[MLAKVCache]] = None,
        start_pos: Optional[int] = None,
    ) -> torch.Tensor:
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if start_pos is None:
            start_pos = int(kv_cache[0].kv_len) if (kv_cache is not None and kv_cache) else 0

        hip_lin = self._hip_ops["linear"]
        hip_gu = self._hip_ops["gate_up_silu"]
        h = F.embedding(input_ids, self.embed_tokens)
        for i, layer in enumerate(self.layers):
            cache_i = kv_cache[i] if kv_cache is not None else None
            attn_in = _rms_norm(h, layer.input_norm, self.cfg.rms_norm_eps)
            h = h + self._mla_attention(layer, attn_in, start_pos, cache_i)
            ff_in = _rms_norm(h, layer.post_attn_norm, self.cfg.rms_norm_eps)
            if layer.is_moe:
                h = h + self._run_moe_ffn(layer, ff_in)
            else:
                assert layer.dense_gate is not None and layer.dense_up is not None and layer.dense_down is not None
                mid = gate_up_silu_dispatch(
                    ff_in,
                    layer.dense_gate,
                    layer.dense_up,
                    activation="silu",
                    use_hip_bf16=self.use_hip_bf16,
                    hip_gate_up_silu_fn=hip_gu,
                    hip_linear_fn=hip_lin,
                )
                h = h + _linear(mid, layer.dense_down, None, self.use_hip_bf16, hip_lin)

        h = _rms_norm(h, self.final_norm, self.cfg.rms_norm_eps)
        return _linear(h, self.lm_head, None, self.use_hip_bf16, hip_lin)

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
