# agnos/model_glimmer_q4.py
# Native ROCm 7.2 / Triton 3.6 W4A16 + HIPGraph inference engine for Muse-Glimmer-1.5-30B.

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import os
from agnos.kernels.triton_w4_dense import gqa_decode_attn, w4_linear
from agnos.kernels.triton_bf16_dense import (
    bf16_centered_rmsnorm,
    bf16_gate_up_silu,
    bf16_linear,
)


def _scaleless_rmsnorm(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * (1.0 + weight)).to(x.dtype)


def _scaled_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x.float() * cos + _rotate_half(x).float() * sin).to(x.dtype)


@dataclass
class _W4Weight:
    qw: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor


@dataclass
class _LayerWeights:
    is_sliding: bool
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    pre_ff_norm: torch.Tensor
    post_ff_norm: torch.Tensor
    q_gate_proj: Any
    kv_proj_fp16: Optional[torch.Tensor]
    kv_proj_w4: Optional[_W4Weight]
    o_proj: Any
    mlp_gate_up: Any
    mlp_down: Any



class _GlimmerKVView:
    """Lightweight adapter exposing AgnosGlimmerQ4 static KV slice to ModularStateCache."""

    def __init__(self, k_slice: Optional[torch.Tensor] = None, v_slice: Optional[torch.Tensor] = None, kv_len: int = 0):
        self.k_cache = k_slice
        self.v_cache = v_slice
        self.kv_len = int(kv_len)
        self.S = None

class AgnosGlimmerQ4:
    """
    Standalone native Triton 3.6 W4A16 + HIPGraph text engine for Muse-Glimmer-1.5-30B.
    Matches agnos/server.py contract verbatim.
    """

    def __init__(
        self,
        model_dir: str,
        device: str = "cuda",
        cpu_embed: bool = False,
        max_batch_size: int = 24,
        max_seq_len: int = 8192,
        enable_witness: bool = False,
        witness_calib_path: Optional[str] = None,
        witness_probe_layer: int = 47,
        witness_taste_threshold: Optional[float] = None,
        enable_sidecar: bool = False,
        sidecar_calib_path: Optional[str] = None,
        sidecar_tau_read: Optional[float] = None,
        sidecar_tau_merge: float = 0.84,
        sidecar_gamma_max: float = 0.09,
        sidecar_r: int = 32,
        sidecar_tap_layers: Tuple[int, ...] = (24, 28, 32, 36, 40, 44),
        dtype_mode: str = "auto",
    ):
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.cpu_embed = cpu_embed
        self.dtype = torch.bfloat16
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len

        pack_path = self.model_dir / "PACK_DONE.json"
        if dtype_mode == "auto":
            dtype_mode = "q4" if pack_path.is_file() else "bf16"
        if dtype_mode not in ("q4", "bf16"):
            raise ValueError(f"Unsupported dtype_mode={dtype_mode!r}; expected auto, q4, or bf16")
        self.dtype_mode = dtype_mode

        if self.dtype_mode == "q4":
            with open(pack_path, "r") as f:
                self.meta = json.load(f)
        else:
            from agnos.pack_glimmer_q4 import _extract_text_cfg
            with open(self.model_dir / "config.json", "r") as f:
                raw_cfg = json.load(f)
            self.meta = _extract_text_cfg(raw_cfg)
            self.meta["group_size"] = 0
            self.meta["embed_dtype"] = "bf16"
            self.meta["kv_fp16"] = True
            self.meta["vision_meta"] = {
                "present_in_source": True,
                "packed": False,
                "source_dir": str(self.model_dir),
                "vision_config": raw_cfg.get("vision_config", {}),
            }

        self.num_layers = int(self.meta["num_hidden_layers"])
        self.hidden_size = int(self.meta["hidden_size"])
        self.intermediate_size = int(self.meta["intermediate_size"])
        self.num_heads = int(self.meta["num_attention_heads"])
        self.num_kv_heads = int(self.meta["num_key_value_heads"])
        self.head_dim = int(self.meta["head_dim"])
        self.vocab_size = int(self.meta["vocab_size"])
        self.group_size = int(self.meta["group_size"])
        self.sliding_window = int(self.meta["sliding_window"])
        self.rope_theta = float(self.meta["rope_theta"])
        self.qk_scale_factor = float(self.meta["qk_scale_factor"])
        self.output_multiplier = float(self.meta["output_multiplier"])
        self.softcap = float(self.meta["final_logit_softcapping"])
        self.rms_norm_eps = float(self.meta["rms_norm_eps"])
        self.post_norm_eps = float(self.meta["post_norm_eps"])
        self.bos_token_id = int(self.meta["bos_token_id"])
        self.eos_token_id = int(self.meta["eos_token_id"])
        self.pad_token_id = int(self.meta["pad_token_id"])
        self.image_token_id = int(self.meta.get("image_token_id", 200092))
        self.layer_types: List[str] = list(self.meta["layer_types"])
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.gqa_groups = self.num_heads // self.num_kv_heads

        # Phase-2 vision placeholder (text-only boots first)
        self.vision_tower = None
        self.vision_meta = self.meta.get("vision_meta", {})

        embed_dev = torch.device("cpu") if cpu_embed else self.device
        self.layers: List[_LayerWeights] = []

        if self.dtype_mode == "q4":
            # Load top weights (W4A16 packed)
            top = load_file(str(self.model_dir / "top_weights.safetensors"), device="cpu")
            self.embed_is_int8 = "embed_tokens.qweight" in top
            if self.embed_is_int8:
                self.embed_q = top["embed_tokens.qweight"].to(embed_dev, non_blocking=True)
                self.embed_s = top["embed_tokens.scales"].to(embed_dev, non_blocking=True)
                self.embed_w = None
            else:
                self.embed_w = top["embed_tokens.weight"].to(embed_dev, dtype=self.dtype, non_blocking=True)
                self.embed_q = None
                self.embed_s = None

            self.final_norm_w = top["norm.weight"].to(self.device, dtype=torch.float32)
            self.lm_head = _W4Weight(
                qw=top["lm_head.qweight"].to(self.device),
                scales=top["lm_head.scales"].to(self.device),
                zeros=top["lm_head.zeros"].to(self.device),
            )
            del top

            # Load 52 layers straight into GPU VRAM
            for i in range(self.num_layers):
                sd = load_file(str(self.model_dir / f"layer_{i:02d}.safetensors"), device=str(self.device))
                kv_fp16 = sd.get("self_attn.kv_proj.weight", None)
                kv_w4 = None
                if kv_fp16 is None:
                    kv_w4 = _W4Weight(
                        qw=sd["self_attn.kv_proj.qweight"],
                        scales=sd["self_attn.kv_proj.scales"],
                        zeros=sd["self_attn.kv_proj.zeros"],
                    )
                else:
                    kv_fp16 = kv_fp16.to(self.dtype)

                self.layers.append(
                    _LayerWeights(
                        is_sliding=(self.layer_types[i] == "sliding_attention"),
                        input_norm=sd["input_layernorm.weight"],
                        post_attn_norm=sd["post_attention_layernorm.weight"],
                        pre_ff_norm=sd["pre_feedforward_layernorm.weight"],
                        post_ff_norm=sd["post_feedforward_layernorm.weight"],
                        q_gate_proj=_W4Weight(
                            sd["self_attn.q_gate_proj.qweight"],
                            sd["self_attn.q_gate_proj.scales"],
                            sd["self_attn.q_gate_proj.zeros"],
                        ),
                        kv_proj_fp16=kv_fp16,
                        kv_proj_w4=kv_w4,
                        o_proj=_W4Weight(
                            sd["self_attn.o_proj.qweight"],
                            sd["self_attn.o_proj.scales"],
                            sd["self_attn.o_proj.zeros"],
                        ),
                        mlp_gate_up=_W4Weight(
                            sd["mlp.gate_up_proj.qweight"],
                            sd["mlp.gate_up_proj.scales"],
                            sd["mlp.gate_up_proj.zeros"],
                        ),
                        mlp_down=_W4Weight(
                            sd["mlp.down_proj.qweight"],
                            sd["mlp.down_proj.scales"],
                            sd["mlp.down_proj.zeros"],
                        ),
                    )
                )
                del sd
        else:
            # Raw HF BF16 sharded safetensors path (zero extra quantization, exact hipBLASLt F.linear)
            from agnos.pack_glimmer_q4 import ShardedReader
            reader = ShardedReader(self.model_dir)
            self.embed_is_int8 = False
            self.embed_q = None
            self.embed_s = None
            self.embed_w = reader.get("model.language_model.embed_tokens.weight").to(
                embed_dev, dtype=self.dtype
            ).contiguous()
            self.final_norm_w = reader.get("model.language_model.norm.weight").to(
                self.device, dtype=torch.float32
            ).contiguous()
            self.lm_head = reader.get("lm_head.weight").to(
                self.device, dtype=self.dtype
            ).contiguous()

            for i in range(self.num_layers):
                pfx = f"model.language_model.layers.{i}"
                q_w = reader.get(f"{pfx}.self_attn.q_proj.weight")
                g_w = reader.get(f"{pfx}.self_attn.gate_proj.weight")
                q_gate = torch.cat([q_w, g_w], dim=0).to(self.device, dtype=self.dtype).contiguous()
                del q_w, g_w

                k_w = reader.get(f"{pfx}.self_attn.k_proj.weight")
                v_w = reader.get(f"{pfx}.self_attn.v_proj.weight")
                kv_bf16 = torch.cat([k_w, v_w], dim=0).to(self.device, dtype=self.dtype).contiguous()
                del k_w, v_w

                o_bf16 = reader.get(f"{pfx}.self_attn.o_proj.weight").to(self.device, dtype=self.dtype).contiguous()

                mg_w = reader.get(f"{pfx}.mlp.gate_proj.weight")
                mu_w = reader.get(f"{pfx}.mlp.up_proj.weight")
                mgu_bf16 = torch.cat([mg_w, mu_w], dim=0).to(self.device, dtype=self.dtype).contiguous()
                del mg_w, mu_w

                md_bf16 = reader.get(f"{pfx}.mlp.down_proj.weight").to(self.device, dtype=self.dtype).contiguous()

                self.layers.append(
                    _LayerWeights(
                        is_sliding=(self.layer_types[i] == "sliding_attention"),
                        input_norm=reader.get(f"{pfx}.input_layernorm.weight").to(self.device, dtype=torch.float32).contiguous(),
                        post_attn_norm=reader.get(f"{pfx}.post_attention_layernorm.weight").to(self.device, dtype=torch.float32).contiguous(),
                        pre_ff_norm=reader.get(f"{pfx}.pre_feedforward_layernorm.weight").to(self.device, dtype=torch.float32).contiguous(),
                        post_ff_norm=reader.get(f"{pfx}.post_feedforward_layernorm.weight").to(self.device, dtype=torch.float32).contiguous(),
                        q_gate_proj=q_gate,
                        kv_proj_fp16=kv_bf16,
                        kv_proj_w4=None,
                        o_proj=o_bf16,
                        mlp_gate_up=mgu_bf16,
                        mlp_down=md_bf16,
                    )
                )
            del reader
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        # Precompute split-half RoPE table [max_seq_len, head_dim] in FP32
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32) / self.head_dim)
        )
        t_pos = torch.arange(self.max_seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(t_pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.rope_cos = emb.cos().contiguous()
        self.rope_sin = emb.sin().contiguous()

        # Pre-allocate static KV caches (2.13 GiB total at B=24, S=8192)
        self.k_caches: List[torch.Tensor] = []
        self.v_caches: List[torch.Tensor] = []
        for lyr in self.layers:
            cap = self.sliding_window if lyr.is_sliding else self.max_seq_len
            self.k_caches.append(
                torch.zeros((max_batch_size, self.num_kv_heads, cap, self.head_dim), dtype=self.dtype, device=self.device)
            )
            self.v_caches.append(
                torch.zeros((max_batch_size, self.num_kv_heads, cap, self.head_dim), dtype=self.dtype, device=self.device)
            )

        # Static HIPGraph decode state buffers
        self._cur_tokens = torch.zeros((max_batch_size,), dtype=torch.long, device=self.device)
        self._pos_buf = torch.zeros((max_batch_size,), dtype=torch.int32, device=self.device)
        self._finished = torch.zeros((max_batch_size,), dtype=torch.bool, device=self.device)
        self._eos_buf = torch.full((1,), self.eos_token_id, dtype=torch.long, device=self.device)
        self._eos_alt_buf = torch.full((1,), self.eos_token_id, dtype=torch.long, device=self.device)
        self._has_eos_buf = torch.ones((1,), dtype=torch.bool, device=self.device)
        self._batch_idx = torch.arange(max_batch_size, dtype=torch.long, device=self.device)

        # Captured HIPGraphs keyed by (B, plasma_laps, plasma_top_m)
        self._graphs: Dict[Tuple[int, int, int], torch.cuda.CUDAGraph] = {}
        self._logits_graphs: Dict[Tuple[int, int, int], torch.cuda.CUDAGraph] = {}
        self._logits_bufs: Dict[int, torch.Tensor] = {}

        # Optional Phase 1 Witness Core (stock mode stays 100% untouched when False)
        self.witness = None
        if enable_witness:
            from agnos.witness_core import WitnessCore
            self.witness = WitnessCore(
                calib_path=witness_calib_path,
                max_seq_len=max_seq_len,
                probe_layer=witness_probe_layer,
                taste_threshold=witness_taste_threshold,
            )

        # Optional Phase 1.5 Post-MLP FastWeightSidecar (strictly gated & POST-MLP exit)
        self.sidecar = None
        if enable_sidecar:
            from agnos.fast_weight_sidecar import FastWeightSidecar
            self.sidecar = FastWeightSidecar(
                hidden_size=self.hidden_size,
                r=sidecar_r,
                tap_layers=sidecar_tap_layers,
                dtype=self.dtype,
                device=self.device,
                tau_read=sidecar_tau_read,
                tau_merge=sidecar_tau_merge,
                gamma_max=sidecar_gamma_max,
                calib_path=sidecar_calib_path or witness_calib_path,
                enabled=True,
            )

        # Optional speculative decoding (Meta's open-weight Muse-Glimmer-1.5-30B-assistant drafter)
        self.dflash2 = None
        self.ngram_drafter = None
        self.spec_k = max(1, min(15, int(os.environ.get("AGNOS_SPEC_K", "7"))))
        self.spec_enabled = (
            self.dtype_mode == "bf16"
            and os.environ.get("AGNOS_SPEC_VERIFY", "1") == "1"
        )
        self._sw_bak_k = None
        self._sw_bak_v = None
        if self.spec_enabled:
            from agnos.spec_verify import DFlash2Drafter, NGramPromptLookupDrafter
            dflash_dir_env = os.environ.get(
                "AGNOS_DFLASH2_DIR",
                "",
            ).strip()
            if dflash_dir_env and Path(dflash_dir_env, "model.safetensors").is_file() and Path(dflash_dir_env, "config.json").is_file():
                try:
                    self.dflash2 = DFlash2Drafter(
                        dflash_dir_env,
                        device=self.device,
                        max_seq_len=self.max_seq_len,
                        dtype=self.dtype,
                        tap_offset=int(os.environ.get("AGNOS_DFLASH2_TAP_OFFSET", "-1")),
                        apply_softcap=os.environ.get("AGNOS_DFLASH2_SOFTCAP", "0") == "1",
                    )
                    self.spec_k = min(self.spec_k, self.dflash2.block_size - 1)
                    n_sliding = sum(1 for l in self.layers if l.is_sliding)
                    self._sw_bak_k = torch.empty((n_sliding, self.num_kv_heads, self.spec_k + 1, self.head_dim), dtype=self.dtype, device=self.device)
                    self._sw_bak_v = torch.empty((n_sliding, self.num_kv_heads, self.spec_k + 1, self.head_dim), dtype=self.dtype, device=self.device)
                    print(f"[AGNOS-SPEC] Loaded DFlash-2 drafter from {dflash_dir_env} (K={self.spec_k}, taps={self.dflash2.tap_layer_ids})")
                except Exception as e:
                    print(f"[AGNOS-SPEC] DFlash-2 load failed, falling back to NGram lookup: {e}")
                    self.dflash2 = None
            if self.dflash2 is None:
                self.ngram_drafter = NGramPromptLookupDrafter(max_draft=min(self.spec_k, 7))
                n_sliding = sum(1 for l in self.layers if l.is_sliding)
                self._sw_bak_k = torch.empty((n_sliding, self.num_kv_heads, 8, self.head_dim), dtype=self.dtype, device=self.device)
                self._sw_bak_v = torch.empty((n_sliding, self.num_kv_heads, 8, self.head_dim), dtype=self.dtype, device=self.device)

    # ---------------- Native Glimmer 1.5 Vision Hook (CPU-resident, 0 GiB decode VRAM) ----------------
    def load_vision_tower(self, vision_dir: Optional[str] = None, device: str = "cpu") -> dict:
        """Mount Muse-Glimmer 50L vision_tower + adapter + projection (default CPU = 0 GiB VRAM cost)."""
        from agnos.vision_glimmer import GlimmerNativeVisionTower
        src_dir = vision_dir or self.vision_meta.get("source_dir") or os.environ.get("AGNOS_VISION_DIR", "")
        self.vision_tower = GlimmerNativeVisionTower(src_dir, device=device, dtype=self.dtype)
        return dict(self.vision_tower.load_report)

    def encode_vision_tokens(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        if self.vision_tower is None:
            raise RuntimeError("Call load_vision_tower() before encode_vision_tokens().")
        return self.vision_tower(pixel_values, image_grid_thw)

    @torch.inference_mode()
    def generate_with_image(
        self,
        prompt_prefix_ids: List[int],
        prompt_suffix_ids: List[int],
        image_path: str,
        max_new: int = 96,
        eos_id: Optional[int] = 200008,
        use_graph: bool = True,
        witness: Optional[bool] = None,
    ) -> Tuple[List[List[int]], float, float, int, dict]:
        """Natively ingest a Tessera PNG by injecting [N_img, 6656] vision embeddings at image_token_id=200092."""
        if self.vision_tower is None:
            self.load_vision_tower(device="cpu")
        vis_feats, _grid, vis_meta = self.vision_tower.encode_image(image_path)
        n_img = int(vis_feats.shape[0])
        full_ids = list(prompt_prefix_ids) + [self.image_token_id] * n_img + list(prompt_suffix_ids)
        T = len(full_ids)
        assert T + max_new <= self.max_seq_len, f"Multimodal len ({T}+{max_new}) > max_seq_len ({self.max_seq_len})"

        graph_enabled = bool(use_graph and not self.cpu_embed and not witness)
        graph = self._ensure_graph(1, 0, 32) if graph_enabled else None
        if eos_id is None:
            self._has_eos_buf.fill_(False)
            self._eos_buf.fill_(-1)
        else:
            self._has_eos_buf.fill_(True)
            self._eos_buf.fill_(int(eos_id))

        torch.cuda.synchronize(self.device)
        t_p0 = time.perf_counter()
        inp = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        x = self._embed_normed(inp)
        # Inject perception-normed vision embeddings directly at image_token_id=200092 slots
        p_len = len(prompt_prefix_ids)
        x[0, p_len : p_len + n_img, :] = vis_feats.to(device=self.device, dtype=self.dtype)

        cos = self.rope_cos[:T].view(1, T, 1, self.head_dim)
        sin = self.rope_sin[:T].view(1, T, 1, self.head_dim)
        for i in range(self.num_layers):
            x = self._prefill_layer(i, x, cos, sin, [T])
        first_tok = self._lm_head_logits(x[0, -1:]).argmax(dim=-1)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_p0

        out_tokens = torch.empty((1, max_new), dtype=torch.long, device=self.device)
        out_tokens[:, 0].copy_(first_tok)
        self._cur_tokens[:1].copy_(first_tok)
        self._pos_buf[:1].fill_(T)
        if eos_id is not None:
            self._finished[:1].copy_((first_tok == int(eos_id)) | (first_tok == self.eos_token_id))
        else:
            self._finished[:1].zero_()

        n_graph_hits = 0
        steps_done = 1
        t_d0 = time.perf_counter()
        for step in range(1, max_new):
            if graph is not None:
                graph.replay()
                n_graph_hits += 1
            else:
                self._decode_step_inplace(1, 0, 32)
            out_tokens[:, step].copy_(self._cur_tokens[:1])
            steps_done = step + 1
            if eos_id is not None and (step & 15) == 0 and bool(self._finished[:1].all().item()):
                break
        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_d0
        row = out_tokens[0, :steps_done].cpu().tolist()
        stop_ids = {int(eos_id), int(self.eos_token_id)} if eos_id is not None else set()
        if stop_ids:
            for idx_t, tid in enumerate(row):
                if tid in stop_ids:
                    row = row[: idx_t + 1]
                    break
        extra = {
            "model_type": self.meta["model_type"],
            "vision": vis_meta,
            "prompt_tokens": T,
            "generated_tokens": len(row),
            "decode_tok_s": round(len(row) / max(decode_s, 1e-6), 2),
            "vram_allocated_gib": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 2),
            "vram_reserved_gib": round(torch.cuda.memory_reserved(self.device) / (1024 ** 3), 2),
        }
        return [row], prefill_s, decode_s, n_graph_hits, extra

    # ---------------- Embeddings & Head ----------------
    def _embed_raw(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self.cpu_embed:
            ids_cpu = token_ids.to("cpu", non_blocking=False)
            if self.embed_is_int8:
                q = F.embedding(ids_cpu, self.embed_q).to(self.device, dtype=torch.float32)
                s = F.embedding(ids_cpu, self.embed_s.unsqueeze(-1)).to(self.device, dtype=torch.float32)
                return (q * s).to(self.dtype)
            return F.embedding(ids_cpu, self.embed_w).to(self.device, dtype=self.dtype)
        if self.embed_is_int8:
            q = F.embedding(token_ids, self.embed_q).float()
            s = F.embedding(token_ids, self.embed_s.unsqueeze(-1)).float()
            return (q * s).to(self.dtype)
        return F.embedding(token_ids, self.embed_w)

    def _embed_normed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return _scaleless_rmsnorm(self._embed_raw(token_ids), self.rms_norm_eps)

    def _linear(self, x: torch.Tensor, w: Any) -> torch.Tensor:
        if isinstance(w, torch.Tensor):
            if self.dtype_mode == "bf16":
                return bf16_linear(x, w)
            return F.linear(x, w)
        return w4_linear(x, w.qw, w.scales, w.zeros, self.group_size)

    def _c_rmsnorm(self, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        if self.dtype_mode == "bf16":
            return bf16_centered_rmsnorm(x, w, eps)
        return _centered_rmsnorm(x, w, eps)

    def _mlp_act(self, mlp_in: torch.Tensor, w_gate_up: Any) -> torch.Tensor:
        if self.dtype_mode == "bf16" and isinstance(w_gate_up, torch.Tensor):
            return bf16_gate_up_silu(mlp_in, w_gate_up)
        gu = self._linear(mlp_in, w_gate_up)
        mg, mu = gu.split(self.intermediate_size, dim=-1)
        return F.silu(mg) * mu

    def _lm_head_logits(self, h: torch.Tensor) -> torch.Tensor:
        h_norm = _scaled_rmsnorm(h, self.final_norm_w, self.rms_norm_eps)
        logits = self._linear(h_norm, self.lm_head)
        logits = logits.float() * self.output_multiplier
        return torch.tanh(logits / self.softcap) * self.softcap

    # ---------------- Prefill Forward (B, T) ----------------
    def _prefill_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        lengths_list: List[int],
        apply_sidecar: bool = True,
    ) -> torch.Tensor:
        lyr = self.layers[layer_idx]
        B, T, _ = x.shape

        residual = x
        normed = _centered_rmsnorm(x, lyr.input_norm, self.rms_norm_eps)

        q_gate = self._linear(normed, lyr.q_gate_proj)
        q, attn_gate = q_gate.split(self.q_dim, dim=-1)

        if lyr.kv_proj_fp16 is not None:
            kv = F.linear(normed, lyr.kv_proj_fp16)
        else:
            kv = self._linear(normed, lyr.kv_proj_w4)
        k, v = kv.split(self.kv_dim, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim)
        k = k.view(B, T, self.num_kv_heads, self.head_dim)
        v = v.view(B, T, self.num_kv_heads, self.head_dim)

        # Weightless FP32 QK-Norm on ALL 52 layers + qk_scale_factor=3.87
        q = (_scaleless_rmsnorm(q, self.rms_norm_eps).float() * self.qk_scale_factor).to(self.dtype)
        k = _scaleless_rmsnorm(k, self.rms_norm_eps)

        if lyr.is_sliding:
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        # Write exact non-padded prompt KV into static cache (ring buffer for sliding, linear for NoPE)
        k_t = k.transpose(1, 2)  # [B, H_kv, T, D]
        v_t = v.transpose(1, 2)
        kc = self.k_caches[layer_idx]
        vc = self.v_caches[layer_idx]
        for b, lb in enumerate(lengths_list):
            if lyr.is_sliding:
                start = max(0, lb - self.sliding_window)
                pos = torch.arange(start, lb, device=self.device)
                slots = pos & (self.sliding_window - 1)
                kc[b, :, slots, :] = k_t[b, :, start:lb, :]
                vc[b, :, slots, :] = v_t[b, :, start:lb, :]
            else:
                kc[b, :, :lb, :] = k_t[b, :, :lb, :]
                vc[b, :, :lb, :] = v_t[b, :, :lb, :]

        # Chunked GQA causal / sliding-window attention (bounded VRAM even at T=4096)
        q_t = q.transpose(1, 2)  # [B, 32, T, D]
        k_rep = k_t.repeat_interleave(self.gqa_groups, dim=1)
        v_rep = v_t.repeat_interleave(self.gqa_groups, dim=1)

        attn_chunks = []
        q_chunk = 512
        for q0 in range(0, T, q_chunk):
            q1 = min(q0 + q_chunk, T)
            k0 = max(0, q0 - (self.sliding_window - 1)) if lyr.is_sliding else 0
            k1 = q1
            qi = torch.arange(q0, q1, device=self.device)[:, None]
            kj = torch.arange(k0, k1, device=self.device)[None, :]
            mask = kj <= qi
            if lyr.is_sliding:
                mask = mask & (kj >= qi - (self.sliding_window - 1))
            out_c = F.scaled_dot_product_attention(
                q_t[:, :, q0:q1, :],
                k_rep[:, :, k0:k1, :],
                v_rep[:, :, k0:k1, :],
                attn_mask=mask,
                scale=self.attn_scale,
            )
            attn_chunks.append(out_c)
        attn_out = torch.cat(attn_chunks, dim=2).transpose(1, 2).contiguous().view(B, T, self.q_dim)

        # Elementwise sigmoid output gate BEFORE o_proj
        attn_out = attn_out * torch.sigmoid(attn_gate)
        attn_out = self._linear(attn_out, lyr.o_proj)
        x = residual + _centered_rmsnorm(attn_out, lyr.post_attn_norm, self.post_norm_eps)

        # SwiGLU MLP with pre/post CenteredRMSNorm
        residual = x
        mlp_in = _centered_rmsnorm(x, lyr.pre_ff_norm, self.rms_norm_eps)
        gu = self._linear(mlp_in, lyr.mlp_gate_up)
        mg, mu = gu.split(self.intermediate_size, dim=-1)
        mlp_out = self._linear(F.silu(mg) * mu, lyr.mlp_down)
        x = residual + _centered_rmsnorm(mlp_out, lyr.post_ff_norm, self.post_norm_eps)
        if apply_sidecar and self.sidecar is not None:
            x = self.sidecar.read(layer_idx, x, is_prefill=True)
        return x

    # ---------------- Single-Step Decode Forward (HIPGraph-safe) ----------------
    def _decode_pass(
        self,
        x: torch.Tensor,          # [B, hidden_size]
        pos_buf: torch.Tensor,    # [B] int32
        b_idx: torch.Tensor,      # [B] int64
        write_kv: bool = True,
    ) -> torch.Tensor:
        B = x.shape[0]
        cos = self.rope_cos[pos_buf].unsqueeze(1)  # [B, 1, D]
        sin = self.rope_sin[pos_buf].unsqueeze(1)
        slide_slot = (pos_buf & (self.sliding_window - 1)).to(torch.long)
        full_slot = pos_buf.clamp(max=self.max_seq_len - 1).to(torch.long)

        for i in range(self.num_layers):
            lyr = self.layers[i]
            residual = x
            normed = self._c_rmsnorm(x, lyr.input_norm, self.rms_norm_eps)

            q_gate = self._linear(normed, lyr.q_gate_proj)
            q, attn_gate = q_gate.split(self.q_dim, dim=-1)

            if lyr.kv_proj_fp16 is not None:
                kv = self._linear(normed, lyr.kv_proj_fp16)
            else:
                kv = self._linear(normed, lyr.kv_proj_w4)
            k, v = kv.split(self.kv_dim, dim=-1)

            q = q.view(B, self.num_heads, self.head_dim)
            k = k.view(B, self.num_kv_heads, self.head_dim)
            v = v.view(B, self.num_kv_heads, self.head_dim)

            q = (_scaleless_rmsnorm(q, self.rms_norm_eps).float() * self.qk_scale_factor).to(self.dtype)
            k = _scaleless_rmsnorm(k, self.rms_norm_eps)

            if lyr.is_sliding:
                q = _apply_rope(q, cos, sin)
                k = _apply_rope(k, cos, sin)

            kc = self.k_caches[i][:B]
            vc = self.v_caches[i][:B]
            if write_kv:
                slot = slide_slot if lyr.is_sliding else full_slot
                kc[b_idx, :, slot, :] = k
                vc[b_idx, :, slot, :] = v
                attn_out = gqa_decode_attn(q, kc, vc, pos_buf, self.attn_scale)
            else:
                # Strictly read-only plasma lap: KV caches & pos_buf stay untouched
                attn_out = gqa_decode_attn(q, kc, vc, pos_buf, self.attn_scale, k_cur=k, v_cur=v)

            attn_out = attn_out.reshape(B, self.q_dim) * torch.sigmoid(attn_gate)
            attn_out = self._linear(attn_out, lyr.o_proj)
            x = residual + self._c_rmsnorm(attn_out, lyr.post_attn_norm, self.post_norm_eps)

            residual = x
            mlp_in = self._c_rmsnorm(x, lyr.pre_ff_norm, self.rms_norm_eps)
            mlp_out = self._linear(self._mlp_act(mlp_in, lyr.mlp_gate_up), lyr.mlp_down)
            x = residual + self._c_rmsnorm(mlp_out, lyr.post_ff_norm, self.post_norm_eps)
            if self.sidecar is not None:
                x = self.sidecar.read(i, x, is_prefill=False)

        return self._lm_head_logits(x)

    def _decode_step_inplace(self, B: int, plasma_laps: int, plasma_top_m: int) -> None:
        cur = self._cur_tokens[:B]
        pos = self._pos_buf[:B]
        fin = self._finished[:B]
        b_idx = self._batch_idx[:B]

        x = self._embed_normed(cur)

        # Bonus read-only plasma-lap loop: x_0 = RMSNorm(sum_{m=1..M} p_m E_in[v_m])
        for _ in range(plasma_laps):
            logits_p = self._decode_pass(x, pos, b_idx, write_kv=False)
            top_v, top_i = torch.topk(logits_p, k=plasma_top_m, dim=-1)
            probs = torch.softmax(top_v, dim=-1)
            e_top = self._embed_raw(top_i)  # [B, top_m, hidden_size]
            x_mix = torch.einsum("bm,bmd->bd", probs.to(e_top.dtype), e_top)
            x = _scaleless_rmsnorm(x_mix, self.rms_norm_eps)

        # Final committing pass (writes KV & advances pos_buf)
        logits = self._decode_pass(x, pos, b_idx, write_kv=True)
        next_tok = logits.argmax(dim=-1)
        next_tok = torch.where(fin, self.pad_token_id, next_tok)

        hit_eos = ((next_tok == self._eos_buf) | (next_tok == self._eos_alt_buf)) & self._has_eos_buf
        fin.logical_or_(hit_eos)
        pos.add_((~fin).to(torch.int32))
        cur.copy_(next_tok)

    def _ensure_graph(self, B: int, plasma_laps: int, plasma_top_m: int) -> torch.cuda.CUDAGraph:
        key = (B, plasma_laps, plasma_top_m)
        if key in self._graphs:
            return self._graphs[key]

        # Capture before prefill writes live KV so warmup touches only scratch slot 0
        self._cur_tokens[:B].fill_(self.bos_token_id)
        self._pos_buf[:B].zero_()
        self._finished[:B].zero_()

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._decode_step_inplace(B, plasma_laps, plasma_top_m)
                self._pos_buf[:B].zero_()
                self._finished[:B].zero_()
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._decode_step_inplace(B, plasma_laps, plasma_top_m)

        self._graphs[key] = g
        return g


    @staticmethod
    def _sample_row(logits_row: torch.Tensor, temp: float, top_p: float, gen: Optional[torch.Generator]) -> torch.Tensor:
        if temp <= 0.0:
            return logits_row.argmax()
        l = logits_row.float() / float(temp)
        if 0.0 < top_p < 1.0:
            k = min(1024, l.numel())
            top_v, top_i = torch.topk(l, k=k, dim=-1)
            probs = torch.softmax(top_v, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            mask = cum > float(top_p)
            mask[1:] = mask[:-1].clone()
            mask[0] = False
            probs = probs.masked_fill(mask, 0.0)
            denom = probs.sum()
            if denom > 0:
                probs = probs / denom
            else:
                probs = torch.zeros_like(probs)
                probs[0] = 1.0
            pick = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
            return top_i[pick]
        probs = torch.softmax(l, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)

    def _decode_logits_inplace(self, B: int, plasma_laps: int, plasma_top_m: int) -> None:
        cur = self._cur_tokens[:B]
        pos = self._pos_buf[:B]
        b_idx = self._batch_idx[:B]
        x = self._embed_normed(cur)
        for _ in range(plasma_laps):
            logits_p = self._decode_pass(x, pos, b_idx, write_kv=False)
            top_v, top_i = torch.topk(logits_p, k=plasma_top_m, dim=-1)
            probs = torch.softmax(top_v, dim=-1)
            e_top = self._embed_raw(top_i)
            x_mix = torch.einsum("bm,bmd->bd", probs.to(e_top.dtype), e_top)
            x = _scaleless_rmsnorm(x_mix, self.rms_norm_eps)
        logits = self._decode_pass(x, pos, b_idx, write_kv=True)
        self._logits_bufs[B].copy_(logits)

    def _ensure_logits_graph(self, B: int, plasma_laps: int, plasma_top_m: int) -> torch.cuda.CUDAGraph:
        key = (B, plasma_laps, plasma_top_m)
        if key in self._logits_graphs:
            return self._logits_graphs[key]
        if B not in self._logits_bufs:
            self._logits_bufs[B] = torch.empty((B, self.vocab_size), dtype=self.dtype, device=self.device)
        self._cur_tokens[:B].fill_(self.bos_token_id)
        self._pos_buf[:B].zero_()
        self._finished[:B].zero_()
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._decode_logits_inplace(B, plasma_laps, plasma_top_m)
                self._pos_buf[:B].zero_()
                self._finished[:B].zero_()
        torch.cuda.current_stream(self.device).wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._decode_logits_inplace(B, plasma_laps, plasma_top_m)
        self._logits_graphs[key] = g
        return g

    # ---------------- Phase 1 Witness Decode Step (B=1, zero bidirectional KV surgery) ----------------
    def _decode_step_witness(
        self,
        cur_tok_id: int,
        pos_int: int,
        tel,
    ) -> Tuple[int, dict]:
        w = self.witness
        cur_t = torch.tensor([cur_tok_id], dtype=torch.long, device=self.device)
        pos_buf = self._pos_buf[:1]
        pos_buf.fill_(pos_int)
        b_idx = self._batch_idx[:1]
        cos = self.rope_cos[pos_buf].unsqueeze(1)
        sin = self.rope_sin[pos_buf].unsqueeze(1)
        slide_slot = (pos_buf & (self.sliding_window - 1)).to(torch.long)
        full_slot = pos_buf.clamp(max=self.max_seq_len - 1).to(torch.long)

        x = self._embed_normed(cur_t)
        um_set = set(w.um_layers)
        probe_l = w.probe_layer
        z_rho_max = -1e9
        l_birth = probe_l
        probe_cache = None

        for i in range(self.num_layers):
            lyr = self.layers[i]
            residual = x
            normed = self._c_rmsnorm(x, lyr.input_norm, self.rms_norm_eps)

            q_gate = self._linear(normed, lyr.q_gate_proj)
            q, attn_gate = q_gate.split(self.q_dim, dim=-1)

            if lyr.kv_proj_fp16 is not None:
                kv = self._linear(normed, lyr.kv_proj_fp16)
            else:
                kv = self._linear(normed, lyr.kv_proj_w4)
            k, v = kv.split(self.kv_dim, dim=-1)

            q = q.view(1, self.num_heads, self.head_dim)
            k = k.view(1, self.num_kv_heads, self.head_dim)
            v = v.view(1, self.num_kv_heads, self.head_dim)

            q = (_scaleless_rmsnorm(q, self.rms_norm_eps).float() * self.qk_scale_factor).to(self.dtype)
            k = _scaleless_rmsnorm(k, self.rms_norm_eps)
            if lyr.is_sliding:
                q = _apply_rope(q, cos, sin)
                k = _apply_rope(k, cos, sin)

            kc = self.k_caches[i][:1]
            vc = self.v_caches[i][:1]
            slot = slide_slot if lyr.is_sliding else full_slot
            kc[b_idx, :, slot, :] = k
            vc[b_idx, :, slot, :] = v
            attn_out = gqa_decode_attn(q, kc, vc, pos_buf, self.attn_scale)

            attn_out = attn_out.reshape(1, self.q_dim) * torch.sigmoid(attn_gate)
            attn_out = self._linear(attn_out, lyr.o_proj)
            attn_delta = self._c_rmsnorm(attn_out, lyr.post_attn_norm, self.post_norm_eps)
            x_mid = residual + attn_delta

            mlp_in = self._c_rmsnorm(x_mid, lyr.pre_ff_norm, self.rms_norm_eps)
            mlp_out = self._linear(self._mlp_act(mlp_in, lyr.mlp_gate_up), lyr.mlp_down)
            mlp_delta = self._c_rmsnorm(mlp_out, lyr.post_ff_norm, self.post_norm_eps)
            x = x_mid + mlp_delta

            if i in um_set:
                a_n = float(attn_delta.float().norm().item())
                m_n = float(mlp_delta.float().norm().item())
                zr = w.rho_z_score(i, m_n / (a_n + 1e-6))
                if zr > z_rho_max:
                    z_rho_max = zr
                    l_birth = i

            if i == probe_l:
                probe_cache = (q[0].detach(), attn_delta.detach(), x_mid.detach(), mlp_delta.detach())

            # STRICTLY POST-MLP & POST-WITNESS: Ice rules never trip false Translucency alarms
            if self.sidecar is not None:
                x = self.sidecar.read(i, x, is_prefill=False)

        logits = self._lm_head_logits(x)[0].float()
        logits = w.apply_tabu(pos_int, logits)
        probs = torch.softmax(logits, dim=-1)
        entropy = float(-(probs * torch.log(probs.clamp(min=1e-12))).sum().item())
        next_tok = int(logits.argmax().item())

        # Sink-filtered top-2 semantic Z-parents from full-attention probe layer
        if probe_cache is not None:
            q_p, ad_p, xm_p, md_p = probe_cache
            p1, p2 = w.pick_z_parents(
                q_p, self.k_caches[probe_l][0], self.v_caches[probe_l][0], self.attn_scale, pos_int
            )
        else:
            p1, p2 = max(0, pos_int - 1), max(0, pos_int - 2)

        fire, _score = w.check_taste_gate(entropy, z_rho_max)
        probe_res = None
        if fire and probe_cache is not None:
            tel.taste_fires += 1
            pl = self.layers[probe_l]
            def _mlp_probe_fn(xm_batch: torch.Tensor) -> torch.Tensor:
                m_in = _centered_rmsnorm(xm_batch, pl.pre_ff_norm, self.rms_norm_eps)
                gu_b = self._linear(m_in, pl.mlp_gate_up)
                mg_b, mu_b = gu_b.split(self.intermediate_size, dim=-1)
                mo_b = self._linear(F.silu(mg_b) * mu_b, pl.mlp_down)
                return _centered_rmsnorm(mo_b, pl.post_ff_norm, self.post_norm_eps)
            probe_res = w.probe_texture(xm_p, ad_p, md_p, _mlp_probe_fn, pos_int)

        action = w.record_step_and_decide(
            tel, pos_int, next_tok, entropy, z_rho_max, l_birth, p1, p2, probe_res
        )
        return next_tok, action


    # ---------------- Modular Prefix-KV State Cartridge Hooks ----------------
    def _prefill_layer_suffix(
        self,
        layer_idx: int,
        x: torch.Tensor,          # [1, S_suf, D]
        cos: torch.Tensor,        # [1, S_suf, 1, head_dim]
        sin: torch.Tensor,
        prefix_len: int,
    ) -> torch.Tensor:
        lyr = self.layers[layer_idx]
        B, S_suf, _ = x.shape
        T_total = prefix_len + S_suf
        residual = x
        normed = _centered_rmsnorm(x, lyr.input_norm, self.rms_norm_eps)

        q_gate = self._linear(normed, lyr.q_gate_proj)
        q, attn_gate = q_gate.split(self.q_dim, dim=-1)
        if lyr.kv_proj_fp16 is not None:
            kv = F.linear(normed, lyr.kv_proj_fp16)
        else:
            kv = self._linear(normed, lyr.kv_proj_w4)
        k, v = kv.split(self.kv_dim, dim=-1)

        q = q.view(B, S_suf, self.num_heads, self.head_dim)
        k = k.view(B, S_suf, self.num_kv_heads, self.head_dim)
        v = v.view(B, S_suf, self.num_kv_heads, self.head_dim)

        q = (_scaleless_rmsnorm(q, self.rms_norm_eps).float() * self.qk_scale_factor).to(self.dtype)
        k = _scaleless_rmsnorm(k, self.rms_norm_eps)
        if lyr.is_sliding:
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        kc = self.k_caches[layer_idx]
        vc = self.v_caches[layer_idx]
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        # Caller ensures T_total <= sliding_window so ring slot == logical position
        kc[0, :, prefix_len:T_total, :] = k_t[0]
        vc[0, :, prefix_len:T_total, :] = v_t[0]

        q_t = q.transpose(1, 2)
        k_rep = kc[0:1, :, :T_total, :].repeat_interleave(self.gqa_groups, dim=1)
        v_rep = vc[0:1, :, :T_total, :].repeat_interleave(self.gqa_groups, dim=1)

        qi = torch.arange(prefix_len, T_total, device=self.device)[:, None]
        kj = torch.arange(0, T_total, device=self.device)[None, :]
        mask = kj <= qi
        out_c = F.scaled_dot_product_attention(q_t, k_rep, v_rep, attn_mask=mask, scale=self.attn_scale)
        attn_out = out_c.transpose(1, 2).contiguous().view(B, S_suf, self.q_dim)

        attn_out = attn_out * torch.sigmoid(attn_gate)
        attn_out = self._linear(attn_out, lyr.o_proj)
        x = residual + _centered_rmsnorm(attn_out, lyr.post_attn_norm, self.post_norm_eps)

        residual = x
        mlp_in = _centered_rmsnorm(x, lyr.pre_ff_norm, self.rms_norm_eps)
        gu = self._linear(mlp_in, lyr.mlp_gate_up)
        mg, mu = gu.split(self.intermediate_size, dim=-1)
        mlp_out = self._linear(F.silu(mg) * mu, lyr.mlp_down)
        x = residual + _centered_rmsnorm(mlp_out, lyr.post_ff_norm, self.post_norm_eps)
        if self.sidecar is not None:
            x = self.sidecar.read(layer_idx, x, is_prefill=True)
        return x

    # ---------------- Phase 1.5 Post-MLP Activation Capture ----------------
    @torch.inference_mode()
    def capture_post_mlp_activations(
        self,
        token_ids: List[int],
        mean_slice: Optional[Tuple[int, int]] = None,
        apply_sidecar: bool = False,
        include_last: bool = True,
    ) -> Dict[str, dict]:
        """Run clean single-sequence forward pass and capture POST-MLP residuals at tap layers."""
        if self.sidecar is None:
            raise RuntimeError("Sidecar not enabled on this model instance.")
        ids = list(token_ids)[: max(1, min(len(token_ids), self.max_seq_len - 1))]
        T = len(ids)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        x = self._embed_normed(inp)
        cos = self.rope_cos[:T].view(1, T, 1, self.head_dim)
        sin = self.rope_sin[:T].view(1, T, 1, self.head_dim)
        tap_set = set(self.sidecar.tap_layers)
        if mean_slice is not None:
            s0 = max(0, min(T - 1, int(mean_slice[0])))
            s1 = max(s0 + 1, min(T, int(mean_slice[1])))
        else:
            s0, s1 = 0, T
        out: Dict[str, dict] = {}
        for i in range(self.num_layers):
            x = self._prefill_layer(i, x, cos, sin, [T], apply_sidecar=apply_sidecar)
            if i in tap_set:
                seg = x[0, s0:s1, :].float()
                entry = {
                    "mean": seg.mean(dim=0).detach(),
                    "count": int(s1 - s0),
                }
                if include_last:
                    entry["last"] = x[0, s1 - 1, :].float().detach()
                out[str(i)] = entry
        return out

    # ---------------- Speculative Multi-Token Verify (B=1, BF16, greedy match) ----------------
    def _spec_forward_block(
        self,
        tok_ids: List[int],
        start_pos: int,
        tap_set: set,
        save_sw_backup: bool = False,
        witness_obj=None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], dict]:
        T = len(tok_ids)
        end_pos = start_pos + T
        inp = torch.tensor([tok_ids], dtype=torch.long, device=self.device)
        x = self._embed_normed(inp)
        cos = self.rope_cos[start_pos:end_pos].view(1, T, 1, self.head_dim)
        sin = self.rope_sin[start_pos:end_pos].view(1, T, 1, self.head_dim)
        taps: Dict[int, torch.Tensor] = {}

        do_sw_bak = bool(save_sw_backup and self._sw_bak_k is not None and end_pos > self.sliding_window and T <= self._sw_bak_k.shape[2])
        sw_idx = 0
        pos_idx = torch.arange(start_pos, end_pos, device=self.device)
        sw_slots = pos_idx & (self.sliding_window - 1)
        if end_pos <= self.sliding_window:
            pos_win = None
            sl_win = None
            mask_sw = (torch.arange(0, end_pos, device=self.device)[None, :] <= pos_idx[:, None]) if T > 1 else None
        else:
            k0 = max(0, end_pos - self.sliding_window)
            pos_win = torch.arange(k0, end_pos, device=self.device)
            sl_win = pos_win & (self.sliding_window - 1)
            mask_sw = ((pos_win[None, :] <= pos_idx[:, None]) & (pos_win[None, :] >= pos_idx[:, None] - (self.sliding_window - 1))) if T > 1 else None
        mask_full = (torch.arange(0, end_pos, device=self.device)[None, :] <= pos_idx[:, None]) if T > 1 else None

        um_set = set(witness_obj.um_layers) if witness_obj is not None else set()
        probe_l = witness_obj.probe_layer if witness_obj is not None else -1
        z_rho_max = [-1e9] * T if witness_obj is not None else None
        l_birth = [probe_l] * T if witness_obj is not None else None
        probe_q = probe_ad = probe_xm = probe_md = None

        for i in range(self.num_layers):
            lyr = self.layers[i]
            res = x
            normed = self._c_rmsnorm(x, lyr.input_norm, self.rms_norm_eps)
            qg = self._linear(normed, lyr.q_gate_proj)
            q, ag = qg.split(self.q_dim, dim=-1)
            kv = self._linear(normed, lyr.kv_proj_fp16) if lyr.kv_proj_fp16 is not None else self._linear(normed, lyr.kv_proj_w4)
            k, v = kv.split(self.kv_dim, dim=-1)
            q = (_scaleless_rmsnorm(q.view(1, T, self.num_heads, self.head_dim), self.rms_norm_eps).float() * self.qk_scale_factor).to(self.dtype)
            k = _scaleless_rmsnorm(k.view(1, T, self.num_kv_heads, self.head_dim), self.rms_norm_eps)
            v = v.view(1, T, self.num_kv_heads, self.head_dim)
            if lyr.is_sliding:
                q = _apply_rope(q, cos, sin)
                k = _apply_rope(k, cos, sin)

            kc, vc = self.k_caches[i], self.v_caches[i]
            k_t, v_t = k.transpose(1, 2), v.transpose(1, 2)
            if lyr.is_sliding:
                if do_sw_bak:
                    self._sw_bak_k[sw_idx, :, :T, :].copy_(kc[0, :, sw_slots, :])
                    self._sw_bak_v[sw_idx, :, :T, :].copy_(vc[0, :, sw_slots, :])
                    sw_idx += 1
                kc[0, :, sw_slots, :] = k_t[0]
                vc[0, :, sw_slots, :] = v_t[0]
                if pos_win is None:
                    k_all = kc[0:1, :, :end_pos, :]
                    v_all = vc[0:1, :, :end_pos, :]
                else:
                    k_all = kc[0:1, :, sl_win, :]
                    v_all = vc[0:1, :, sl_win, :]
                mask_cur = mask_sw
            else:
                kc[0, :, start_pos:end_pos, :] = k_t[0]
                vc[0, :, start_pos:end_pos, :] = v_t[0]
                k_all = kc[0:1, :, :end_pos, :]
                v_all = vc[0:1, :, :end_pos, :]
                mask_cur = mask_full

            # Chunked SDPA for long prefills (bounded VRAM even at T=4096)
            if T > 512:
                attn_chunks = []
                q_t = q.transpose(1, 2)
                k_rep = k_all.repeat_interleave(self.gqa_groups, dim=1)
                v_rep = v_all.repeat_interleave(self.gqa_groups, dim=1)
                for q0 in range(0, T, 512):
                    q1 = min(q0 + 512, T)
                    k0c = max(0, q0 - (self.sliding_window - 1)) if lyr.is_sliding else 0
                    qi = torch.arange(q0, q1, device=self.device)[:, None]
                    kj = torch.arange(k0c, q1, device=self.device)[None, :]
                    mc = kj <= qi
                    if lyr.is_sliding:
                        mc = mc & (kj >= qi - (self.sliding_window - 1))
                    attn_chunks.append(F.scaled_dot_product_attention(
                        q_t[:, :, q0:q1, :], k_rep[:, :, k0c:q1, :], v_rep[:, :, k0c:q1, :],
                        attn_mask=mc, scale=self.attn_scale,
                    ))
                out_c = torch.cat(attn_chunks, dim=2)
            else:
                out_c = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k_all.repeat_interleave(self.gqa_groups, dim=1),
                    v_all.repeat_interleave(self.gqa_groups, dim=1),
                    attn_mask=mask_cur,
                    scale=self.attn_scale,
                )
            attn_out = out_c.transpose(1, 2).contiguous().view(1, T, self.q_dim) * torch.sigmoid(ag)
            ao = self._linear(attn_out, lyr.o_proj)
            attn_delta = self._c_rmsnorm(ao, lyr.post_attn_norm, self.post_norm_eps)
            x_mid = res + attn_delta

            mi = self._c_rmsnorm(x_mid, lyr.pre_ff_norm, self.rms_norm_eps)
            mo = self._linear(self._mlp_act(mi, lyr.mlp_gate_up), lyr.mlp_down)
            mlp_delta = self._c_rmsnorm(mo, lyr.post_ff_norm, self.post_norm_eps)
            x = x_mid + mlp_delta

            if witness_obj is not None:
                if i in um_set:
                    an_v = attn_delta[0].float().norm(dim=-1).tolist()
                    mn_v = mlp_delta[0].float().norm(dim=-1).tolist()
                    for s in range(T):
                        zr = witness_obj.rho_z_score(i, mn_v[s] / (an_v[s] + 1e-6))
                        if zr > z_rho_max[s]:
                            z_rho_max[s] = zr
                            l_birth[s] = i
                if i == probe_l:
                    probe_q = q[0].detach()
                    probe_ad = attn_delta[0].detach()
                    probe_xm = x_mid[0].detach()
                    probe_md = mlp_delta[0].detach()

            if i in tap_set:
                taps[i] = x[0].detach()

        logits = self._lm_head_logits(x[0])
        wit_info = {"sw_bak_valid": do_sw_bak}
        if witness_obj is not None:
            wit_info.update({
                "z_rho_max": z_rho_max,
                "l_birth": l_birth,
                "probe_q": probe_q,
                "probe_ad": probe_ad,
                "probe_xm": probe_xm,
                "probe_md": probe_md,
            })
        return logits, taps, wit_info

    def _restore_sliding_window_tail(self, start_pos: int, keep_count: int, total_written: int) -> None:
        if keep_count >= total_written or self._sw_bak_k is None:
            return
        pos_rest = torch.arange(start_pos + keep_count, start_pos + total_written, device=self.device)
        slots_rest = pos_rest & (self.sliding_window - 1)
        sw_idx = 0
        for i in range(self.num_layers):
            if self.layers[i].is_sliding:
                self.k_caches[i][0, :, slots_rest, :] = self._sw_bak_k[sw_idx, :, keep_count:total_written, :]
                self.v_caches[i][0, :, slots_rest, :] = self._sw_bak_v[sw_idx, :, keep_count:total_written, :]
                sw_idx += 1

    def _decode_speculative_b1(
        self,
        prompt_ids: List[int],
        max_new: int,
        eos_id: Optional[int],
        stop_ids: set,
        use_witness: bool,
        prefix_hit_len: int = 0,
    ) -> Tuple[List[int], float, float, dict]:
        from agnos.spec_verify import verify_greedy_match

        L = len(prompt_ids)
        use_d2 = self.dflash2 is not None
        tap_ids = self.dflash2.tap_layer_ids if use_d2 else []
        tap_set = set(tap_ids)
        K_cfg = min(self.spec_k, self.dflash2.block_size - 1) if use_d2 else min(self.spec_k, 7)

        torch.cuda.synchronize(self.device)
        t_p0 = time.perf_counter()
        if prefix_hit_len > 0:
            if use_d2:
                self.dflash2.ctx_len = prefix_hit_len
            suf_ids = prompt_ids[prefix_hit_len:]
            lg_p, taps_p, _ = self._spec_forward_block(suf_ids, prefix_hit_len, tap_set, save_sw_backup=False, witness_obj=None)
            first_id = int(lg_p[-1].argmax().item())
            if use_d2:
                feat_p = torch.cat([taps_p[i] for i in tap_ids], dim=-1)
                self.dflash2.append_context(feat_p, prefix_hit_len)
        else:
            if use_d2:
                self.dflash2.reset_context()
            lg_p, taps_p, _ = self._spec_forward_block(prompt_ids, 0, tap_set, save_sw_backup=False, witness_obj=None)
            first_id = int(lg_p[-1].argmax().item())
            if use_d2:
                feat_p = torch.cat([taps_p[i] for i in tap_ids], dim=-1)
                self.dflash2.append_context(feat_p, 0)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_p0

        gen_list = [first_id]
        history = list(prompt_ids) + [first_id]
        pos = L
        rounds = 0
        total_drafted = 0
        total_accepted = 0
        w = self.witness if use_witness else None
        tel = w.begin_turn(L) if w is not None else None
        max_iters = max_new + (w.max_rollbacks_per_turn if w is not None else 0) + 2

        t_d0 = time.perf_counter()
        while len(gen_list) < max_new and rounds < max_iters:
            if stop_ids and gen_list[-1] in stop_ids:
                break
            rem = max_new - len(gen_list)
            rem_seq = self.max_seq_len - pos - 1
            md = min(K_cfg, rem, rem_seq)
            if md <= 0:
                break

            if use_d2:
                d_ids, _ = self.dflash2.draft_block(
                    gen_list[-1], pos, self._embed_raw, self.lm_head,
                    output_multiplier=self.output_multiplier, softcap=self.softcap,
                    max_draft=md,
                )
            else:
                d_ids = self.ngram_drafter.propose(history, k=md)
            verify_in = [gen_list[-1]] + d_ids
            M_v = len(verify_in)
            total_drafted += len(d_ids)

            lg_v, taps_v, winfo = self._spec_forward_block(
                verify_in, pos, tap_set, save_sw_backup=(M_v > 1), witness_obj=w
            )
            if w is None:
                t_greedy = lg_v.argmax(dim=-1).tolist()
                acc, emitted = verify_greedy_match(d_ids, t_greedy)
                cut_idx = None
                if stop_ids:
                    for idx_e, tid in enumerate(emitted):
                        if tid in stop_ids:
                            cut_idx = idx_e + 1
                            break
                if cut_idx is not None:
                    acc = cut_idx - 1
                    emitted = emitted[:cut_idx]
                if winfo["sw_bak_valid"] and (acc + 1) < M_v:
                    self._restore_sliding_window_tail(pos, acc + 1, M_v)
                if use_d2:
                    feat_acc = torch.cat([taps_v[i][: acc + 1] for i in tap_ids], dim=-1)
                    self.dflash2.append_context(feat_acc, pos)
                gen_list.extend(emitted)
                history.extend(emitted)
                pos += acc + 1
                total_accepted += acc
                rounds += 1
            else:
                acc_used = 0
                did_rollback = False
                for s in range(M_v):
                    pos_s = pos + s
                    l_s = w.apply_tabu(pos_s, lg_v[s].float())
                    probs = torch.softmax(l_s, dim=-1)
                    entropy = float(-(probs * torch.log(probs.clamp(min=1e-12))).sum().item())
                    next_tok = int(l_s.argmax().item())
                    p1, p2 = w.pick_z_parents(
                        winfo["probe_q"][s], self.k_caches[w.probe_layer][0], self.v_caches[w.probe_layer][0], self.attn_scale, pos_s
                    )
                    fire, _score = w.check_taste_gate(entropy, winfo["z_rho_max"][s])
                    probe_res = None
                    if fire and winfo["probe_xm"] is not None:
                        tel.taste_fires += 1
                        pl = self.layers[w.probe_layer]
                        xm_p = winfo["probe_xm"][s:s+1]
                        ad_p = winfo["probe_ad"][s:s+1]
                        md_p = winfo["probe_md"][s:s+1]
                        def _mlp_probe_fn(xm_batch: torch.Tensor, _pl=pl) -> torch.Tensor:
                            m_in = self._c_rmsnorm(xm_batch, _pl.pre_ff_norm, self.rms_norm_eps)
                            mo_b = self._linear(self._mlp_act(m_in, _pl.mlp_gate_up), _pl.mlp_down)
                            return self._c_rmsnorm(mo_b, _pl.post_ff_norm, self.post_norm_eps)
                        probe_res = w.probe_texture(xm_p, ad_p, md_p, _mlp_probe_fn, pos_s)
                    action = w.record_step_and_decide(
                        tel, pos_s, next_tok, entropy, winfo["z_rho_max"][s], winfo["l_birth"][s], p1, p2, probe_res
                    )
                    if action["type"] == "OPTION_A_ROLLBACK":
                        j_root = max(L + 1, int(action["j_root"]))
                        keep = max(1, min(len(gen_list), j_root - L))
                        if winfo["sw_bak_valid"] and (s + 1) < M_v:
                            self._restore_sliding_window_tail(pos, s + 1, M_v)
                        gen_list = gen_list[:keep]
                        history = list(prompt_ids) + gen_list
                        pos = L + len(gen_list) - 1
                        if use_d2:
                            self.dflash2.rewind_context(pos)
                        did_rollback = True
                        break
                    gen_list.append(next_tok)
                    history.append(next_tok)
                    acc_used = s + 1
                    if stop_ids and next_tok in stop_ids:
                        break
                    if len(gen_list) >= max_new:
                        break
                    if s < len(d_ids) and d_ids[s] != next_tok:
                        break
                if not did_rollback:
                    if winfo["sw_bak_valid"] and acc_used < M_v:
                        self._restore_sliding_window_tail(pos, acc_used, M_v)
                    if use_d2 and acc_used > 0:
                        feat_acc = torch.cat([taps_v[i][:acc_used] for i in tap_ids], dim=-1)
                        self.dflash2.append_context(feat_acc, pos)
                    pos += acc_used
                    total_accepted += max(0, acc_used - 1)
                rounds += 1

        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_d0
        gen_list = gen_list[:max_new]
        spec_meta = {
            "spec_mode": "dflash2" if use_d2 else "ngram",
            "spec_k": K_cfg,
            "spec_rounds": rounds,
            "spec_drafted": total_drafted,
            "spec_accepted": total_accepted,
            "spec_accept_pct": round(100.0 * total_accepted / max(total_drafted, 1), 1),
            "spec_tau": round(max(0, len(gen_list) - 1) / max(rounds, 1), 2),
        }
        if tel is not None:
            spec_meta["witness"] = tel.to_dict()
        return gen_list, prefill_s, decode_s, spec_meta

    def _snapshot_prefix_to_cache(self, prompt_ids: List[int], prefix_len: int, mod_cache, namespace: str) -> None:
        if prefix_len < 32 or prefix_len > self.sliding_window:
            return
        views = [
            _GlimmerKVView(self.k_caches[i][0:1, :, :prefix_len, :], self.v_caches[i][0:1, :, :prefix_len, :], prefix_len)
            for i in range(self.num_layers)
        ]
        mod_cache.put_from_states(prompt_ids[:prefix_len], views, namespace=namespace)

    def _snapshot_bf16_dflash_prefix(self, prompt_ids: List[int], prefix_len: int, mod_cache, namespace: str) -> None:
        if prefix_len < 32 or prefix_len > self.sliding_window or self.dflash2 is None:
            return
        k_snap = [self.k_caches[i][0, :, :prefix_len, :].cpu().clone() for i in range(self.num_layers)]
        v_snap = [self.v_caches[i][0, :, :prefix_len, :].cpu().clone() for i in range(self.num_layers)]
        df_k = self.dflash2.k_ctx[:, :prefix_len].cpu().clone()
        df_v = self.dflash2.v_ctx[:, :prefix_len].cpu().clone()
        n_bytes = sum(t.nbytes for t in k_snap) + sum(t.nbytes for t in v_snap) + df_k.nbytes + df_v.nbytes
        mod_cache.put_raw_cartridge(prompt_ids[:prefix_len], {-1: ("bf16_dflash2", k_snap, v_snap, df_k, df_v)}, n_bytes, namespace=namespace)

    @torch.inference_mode()
    def generate_with_prefix_cache(
        self,
        prompt: List[int],
        max_new: int = 64,
        eos_id: Optional[int] = 200001,
        use_graph: bool = True,
        mod_cache=None,
        namespace: str = "glimmer",
        prefix_lens: Tuple[int, ...] = (1536, 1024, 768, 640, 512, 384, 256, 192, 128, 64),
        witness: Optional[bool] = None,
    ) -> Tuple[List[List[int]], float, float, int, dict]:
        L = len(prompt)
        if (
            self.spec_enabled
            and self.dflash2 is not None
            and (self.sidecar is None or not self.sidecar.has_slots)
        ):
            if self.dtype_mode != "bf16" or mod_cache is None or L < 65 or L + max_new > self.sliding_window:
                return self.generate([prompt], max_new=max_new, eos_id=eos_id, use_graph=use_graph, witness=witness)
            hit_len = 0
            for plen in prefix_lens:
                if plen < L:
                    key = mod_cache.hash_tokens(prompt[:plen], namespace=namespace)
                    cart = mod_cache._store.get(key)
                    if cart is not None and cart.recr_states.get(-1, (None,))[0] == "bf16_dflash2":
                        hit_len = plen
                        break
            if hit_len == 0:
                mod_cache.misses += 1
                res, tp, tg, ngh, meta = self.generate([prompt], max_new=max_new, eos_id=eos_id, use_graph=use_graph, witness=witness)
                save_len = max((pl for pl in prefix_lens if pl < L), default=0)
                if save_len >= 64:
                    self._snapshot_bf16_dflash_prefix(prompt, save_len, mod_cache, namespace)
                meta["prefix_cache_hit_tokens"] = 0
                meta["prefix_cache_saved_tokens"] = save_len
                return res, tp, tg, ngh, meta
            cart = mod_cache.get_raw_cartridge(prompt[:hit_len], namespace=namespace)
            if cart is None or cart.recr_states.get(-1, (None,))[0] != "bf16_dflash2":
                return self.generate([prompt], max_new=max_new, eos_id=eos_id, use_graph=use_graph, witness=witness)
            _, k_snap, v_snap, df_k, df_v = cart.recr_states[-1]
            for i in range(self.num_layers):
                self.k_caches[i][0, :, :hit_len, :].copy_(k_snap[i], non_blocking=False)
                self.v_caches[i][0, :, :hit_len, :].copy_(v_snap[i], non_blocking=False)
            self.dflash2.k_ctx[:, :hit_len].copy_(df_k, non_blocking=False)
            self.dflash2.v_ctx[:, :hit_len].copy_(df_v, non_blocking=False)
            use_witness = (self.witness is not None) if witness is None else (bool(witness) and self.witness is not None)
            stop_ids = {int(eos_id), int(self.eos_token_id)} if eos_id is not None else set()
            gen_list, prefill_s, decode_s, spec_meta = self._decode_speculative_b1(
                prompt, max_new, eos_id, stop_ids, use_witness=use_witness, prefix_hit_len=hit_len
            )
            save_len = max((pl for pl in prefix_lens if hit_len < pl < L), default=0)
            if save_len >= 64:
                self._snapshot_bf16_dflash_prefix(prompt, save_len, mod_cache, namespace)
            extra_meta = {
                "model_type": self.meta["model_type"],
                "batch_size": 1,
                "prompt_tokens": L,
                "prefix_cache_hit_tokens": hit_len,
                "prefix_cache_saved_tokens": save_len,
                "generated_tokens": len(gen_list),
                "prefill_tok_s": round(L / max(prefill_s, 1e-6), 2),
                "decode_tok_s": round(len(gen_list) / max(decode_s, 1e-6), 2),
                "group_size": self.group_size,
                "vram_allocated_gib": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 2),
            }
            extra_meta.update(spec_meta)
            return [gen_list], prefill_s, decode_s, 0, extra_meta
        if mod_cache is None or L < 65 or L + max_new > self.sliding_window:
            return self.generate([prompt], max_new=max_new, eos_id=eos_id, use_graph=use_graph, witness=witness)

        # Find longest cached prefix checkpoint strictly shorter than L
        hit_len = 0
        for plen in prefix_lens:
            if plen < L:
                key = mod_cache.hash_tokens(prompt[:plen], namespace=namespace)
                if key in mod_cache._store:
                    hit_len = plen
                    break

        if hit_len == 0:
            mod_cache.misses += 1
            res, tp, tg, ngh, meta = self.generate([prompt], max_new=max_new, eos_id=eos_id, use_graph=use_graph, witness=witness)
            # Save the longest block-aligned prefix checkpoint for future requests
            save_len = max((pl for pl in prefix_lens if pl < L), default=0)
            if save_len >= 64:
                self._snapshot_prefix_to_cache(prompt, save_len, mod_cache, namespace)
            meta["prefix_cache_hit_tokens"] = 0
            meta["prefix_cache_saved_tokens"] = save_len
            return res, tp, tg, ngh, meta

        # Mount cartridge into slot 0 and prefill ONLY the suffix prompt[hit_len:]
        views = [_GlimmerKVView(None, None, 0) for _ in range(self.num_layers)]
        mounted = mod_cache.mount_into_states(prompt[:hit_len], views, self.device, namespace=namespace, kv_cap=hit_len)
        if mounted is None or mounted != hit_len:
            return self.generate([prompt], max_new=max_new, eos_id=eos_id, use_graph=use_graph, witness=witness)

        use_witness = (
            (self.witness is not None) if witness is None else (bool(witness) and self.witness is not None)
        )
        graph_enabled = bool(use_graph and not self.cpu_embed and not use_witness)
        graph = self._ensure_graph(1, 0, 32) if graph_enabled else None

        if eos_id is None:
            self._has_eos_buf.fill_(False)
            self._eos_buf.fill_(-1)
        else:
            self._has_eos_buf.fill_(True)
            self._eos_buf.fill_(int(eos_id))

        torch.cuda.synchronize(self.device)
        t_prefill_0 = time.perf_counter()

        for i in range(self.num_layers):
            self.k_caches[i][0, :, :hit_len, :].copy_(views[i].k_cache[0, :, :hit_len, :].to(self.dtype))
            self.v_caches[i][0, :, :hit_len, :].copy_(views[i].v_cache[0, :, :hit_len, :].to(self.dtype))

        suf = prompt[hit_len:]
        inp = torch.tensor([suf], dtype=torch.long, device=self.device)
        x = self._embed_normed(inp)
        cos = self.rope_cos[hit_len:L].view(1, len(suf), 1, self.head_dim)
        sin = self.rope_sin[hit_len:L].view(1, len(suf), 1, self.head_dim)
        for i in range(self.num_layers):
            x = self._prefill_layer_suffix(i, x, cos, sin, hit_len)
        first_tok = self._lm_head_logits(x[0, -1:]).argmax(dim=-1)

        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_prefill_0

        stop_ids = {int(eos_id), int(self.eos_token_id)} if eos_id is not None else set()
        witness_meta = None
        if use_witness:
            tel = self.witness.begin_turn(L)
            first_id = int(first_tok[0].item())
            gen_list = [first_id]
            n_graph_hits = 0
            t_decode_0 = time.perf_counter()
            max_iters = max_new + self.witness.max_rollbacks_per_turn + 2
            cur_tok_id = first_id
            for _iter in range(max_iters):
                if len(gen_list) >= max_new or (stop_ids and gen_list[-1] in stop_ids):
                    break
                pos_int = L + len(gen_list) - 1
                next_tok, action = self._decode_step_witness(cur_tok_id, pos_int, tel)
                if action["type"] == "OPTION_A_ROLLBACK":
                    j_root = max(L + 1, int(action["j_root"]))
                    keep = max(1, min(len(gen_list), j_root - L))
                    gen_list = gen_list[:keep]
                    cur_tok_id = gen_list[-1]
                    continue
                gen_list.append(next_tok)
                cur_tok_id = next_tok
            torch.cuda.synchronize(self.device)
            decode_s = time.perf_counter() - t_decode_0
            results = [gen_list[:max_new]]
            total_gen_tokens = len(results[0])
            witness_meta = tel.to_dict()
        else:
            out_tokens = torch.empty((1, max_new), dtype=torch.long, device=self.device)
            out_tokens[:, 0].copy_(first_tok)
            self._cur_tokens[:1].copy_(first_tok)
            self._pos_buf[:1].fill_(L)
            if eos_id is not None:
                self._finished[:1].copy_((first_tok == int(eos_id)) | (first_tok == self.eos_token_id))
            else:
                self._finished[:1].zero_()
            n_graph_hits = 0
            steps_done = 1
            t_decode_0 = time.perf_counter()
            for step in range(1, max_new):
                if graph is not None:
                    graph.replay()
                    n_graph_hits += 1
                else:
                    self._decode_step_inplace(1, 0, 32)
                out_tokens[:, step].copy_(self._cur_tokens[:1])
                steps_done = step + 1
                if eos_id is not None and (step & 15) == 0:
                    if bool(self._finished[:1].all().item()):
                        break
            torch.cuda.synchronize(self.device)
            decode_s = time.perf_counter() - t_decode_0
            row = out_tokens[0, :steps_done].cpu().tolist()
            if stop_ids:
                for idx_t, tid in enumerate(row):
                    if tid in stop_ids:
                        row = row[: idx_t + 1]
                        break
            results = [row]
            total_gen_tokens = len(row)

        extra_meta = {
            "model_type": self.meta["model_type"],
            "batch_size": 1,
            "prompt_tokens": L,
            "prefix_cache_hit_tokens": hit_len,
            "prefix_cache_saved_tokens": 0,
            "generated_tokens": total_gen_tokens,
            "prefill_tok_s": round(L / max(prefill_s, 1e-6), 2),
            "decode_tok_s": round(total_gen_tokens / max(decode_s, 1e-6), 2),
            "group_size": self.group_size,
            "vram_allocated_gib": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 2),
        }
        if witness_meta is not None:
            extra_meta["witness"] = witness_meta
        if self.sidecar is not None:
            extra_meta["sidecar"] = self.sidecar.stats()
        return results, prefill_s, decode_s, n_graph_hits, extra_meta

    # ---------------- agnos/server.py Public Contract ----------------
    @torch.inference_mode()
    def generate(
        self,
        prompts: List[List[int]],
        max_new: int = 64,
        eos_id: Optional[int] = 200001,
        coherent_beta: float = 0.0,
        use_graph: bool = True,
        plasma_laps: int = 0,
        plasma_top_m: int = 32,
        witness: Optional[bool] = None,
        temperatures: Optional[List[float]] = None,
        top_ps: Optional[List[float]] = None,
        seeds: Optional[List[Optional[int]]] = None,
    ) -> Tuple[List[List[int]], float, float, int, dict]:
        B = len(prompts)
        assert 1 <= B <= self.max_batch_size, f"Batch size {B} outside 1..{self.max_batch_size}"
        assert max_new >= 1

        temps = [float(t) for t in temperatures] if temperatures is not None else [0.0] * B
        tps = [float(p) for p in top_ps] if top_ps is not None else [1.0] * B
        sds: List[Optional[int]] = list(seeds) if seeds is not None else [None] * B
        use_sampling = any(t > 0.0 for t in temps)
        gens_rng: List[Optional[torch.Generator]] = []
        if use_sampling:
            for sd in sds:
                g_rng = torch.Generator(device=self.device)
                if sd is not None:
                    g_rng.manual_seed(int(sd))
                else:
                    g_rng.seed()
                gens_rng.append(g_rng)

        use_witness = (
            (self.witness is not None) if witness is None else (bool(witness) and self.witness is not None)
        ) and (B == 1) and (not use_sampling)

        if (
            B == 1
            and not use_sampling
            and plasma_laps == 0
            and self.spec_enabled
            and (self.dflash2 is not None or self.ngram_drafter is not None)
            and (self.sidecar is None or not self.sidecar.has_slots)
        ):
            stop_ids = {int(eos_id), int(self.eos_token_id)} if eos_id is not None else set()
            gen_list, prefill_s, decode_s, spec_meta = self._decode_speculative_b1(
                prompts[0], max_new, eos_id, stop_ids, use_witness=use_witness
            )
            extra_meta = {
                "model_type": self.meta["model_type"],
                "batch_size": 1,
                "prompt_tokens": len(prompts[0]),
                "generated_tokens": len(gen_list),
                "prefill_tok_s": round(len(prompts[0]) / max(prefill_s, 1e-6), 2),
                "decode_tok_s": round(len(gen_list) / max(decode_s, 1e-6), 2),
                "coherent_beta": coherent_beta,
                "plasma_laps": 0,
                "plasma_top_m": 0,
                "group_size": self.group_size,
                "vram_allocated_gib": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 2),
            }
            extra_meta.update(spec_meta)
            return [gen_list], prefill_s, decode_s, 0, extra_meta
        # Can only capture HIPGraph when embed lookup stays on GPU and Witness is inactive
        graph_enabled = bool(use_graph and not self.cpu_embed and not use_witness)
        graph = None
        logits_graph = None
        if graph_enabled:
            if use_sampling:
                logits_graph = self._ensure_logits_graph(B, plasma_laps, plasma_top_m)
            else:
                graph = self._ensure_graph(B, plasma_laps, plasma_top_m)

        if eos_id is None:
            self._has_eos_buf.fill_(False)
            self._eos_buf.fill_(-1)
        else:
            self._has_eos_buf.fill_(True)
            self._eos_buf.fill_(int(eos_id))

        # 1) Mixed-length batched prefill (right-padded; causal mask isolates pad tokens)
        torch.cuda.synchronize(self.device)
        t_prefill_0 = time.perf_counter()

        lengths_list = [len(p) for p in prompts]
        T_max = max(lengths_list)
        assert T_max + max_new <= self.max_seq_len, f"Prompt+gen ({T_max}+{max_new}) > max_seq_len ({self.max_seq_len})"

        inp = torch.full((B, T_max), self.pad_token_id, dtype=torch.long, device=self.device)
        for b, p in enumerate(prompts):
            inp[b, : len(p)] = torch.tensor(p, dtype=torch.long, device=self.device)

        x = self._embed_normed(inp)
        cos = self.rope_cos[:T_max].view(1, T_max, 1, self.head_dim)
        sin = self.rope_sin[:T_max].view(1, T_max, 1, self.head_dim)

        for i in range(self.num_layers):
            x = self._prefill_layer(i, x, cos, sin, lengths_list)

        len_t = torch.tensor(lengths_list, dtype=torch.long, device=self.device)
        last_h = x[self._batch_idx[:B], len_t - 1]
        first_logits = self._lm_head_logits(last_h)
        if use_sampling:
            first_tok = torch.stack([
                self._sample_row(first_logits[b], temps[b], tps[b], gens_rng[b])
                for b in range(B)
            ])
        else:
            first_tok = first_logits.argmax(dim=-1)

        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_prefill_0

        stop_ids = {int(eos_id), int(self.eos_token_id)} if eos_id is not None else set()
        witness_meta = None
        if use_witness:
            prompt_len = lengths_list[0]
            tel = self.witness.begin_turn(prompt_len)
            first_id = int(first_tok[0].item())
            gen_list = [first_id]
            n_graph_hits = 0
            t_decode_0 = time.perf_counter()
            max_iters = max_new + self.witness.max_rollbacks_per_turn + 2
            cur_tok_id = first_id
            for _iter in range(max_iters):
                if len(gen_list) >= max_new or (stop_ids and gen_list[-1] in stop_ids):
                    break
                pos_int = prompt_len + len(gen_list) - 1
                next_tok, action = self._decode_step_witness(cur_tok_id, pos_int, tel)
                if action["type"] == "OPTION_A_ROLLBACK":
                    j_root = max(prompt_len + 1, int(action["j_root"]))
                    keep = max(1, min(len(gen_list), j_root - prompt_len))
                    gen_list = gen_list[:keep]
                    cur_tok_id = gen_list[-1]
                    continue
                gen_list.append(next_tok)
                cur_tok_id = next_tok
            torch.cuda.synchronize(self.device)
            decode_s = time.perf_counter() - t_decode_0
            results = [gen_list[:max_new]]
            total_gen_tokens = len(results[0])
            witness_meta = tel.to_dict()
        else:
            # 2) Zero-CPU-sync batched decode loop (100% stock path)
            out_tokens = torch.empty((B, max_new), dtype=torch.long, device=self.device)
            out_tokens[:, 0].copy_(first_tok)

            self._cur_tokens[:B].copy_(first_tok)
            self._pos_buf[:B].copy_(len_t.to(torch.int32))
            if eos_id is not None:
                self._finished[:B].copy_((first_tok == int(eos_id)) | (first_tok == self.eos_token_id))
            else:
                self._finished[:B].zero_()

            n_graph_hits = 0
            steps_done = 1
            t_decode_0 = time.perf_counter()
            for step in range(1, max_new):
                if use_sampling:
                    if logits_graph is not None:
                        logits_graph.replay()
                        n_graph_hits += 1
                        step_logits = self._logits_bufs[B]
                    else:
                        if B not in self._logits_bufs:
                            self._logits_bufs[B] = torch.empty((B, self.vocab_size), dtype=self.dtype, device=self.device)
                        self._decode_logits_inplace(B, plasma_laps, plasma_top_m)
                        step_logits = self._logits_bufs[B]
                    next_tok = torch.stack([
                        self._sample_row(step_logits[b], temps[b], tps[b], gens_rng[b])
                        for b in range(B)
                    ])
                    fin = self._finished[:B]
                    pos = self._pos_buf[:B]
                    cur = self._cur_tokens[:B]
                    next_tok = torch.where(fin, self.pad_token_id, next_tok)
                    hit_eos = ((next_tok == self._eos_buf) | (next_tok == self._eos_alt_buf)) & self._has_eos_buf
                    fin.logical_or_(hit_eos)
                    pos.add_((~fin).to(torch.int32))
                    cur.copy_(next_tok)
                elif graph is not None:
                    graph.replay()
                    n_graph_hits += 1
                else:
                    self._decode_step_inplace(B, plasma_laps, plasma_top_m)
                out_tokens[:, step].copy_(self._cur_tokens[:B])
                steps_done = step + 1
                if eos_id is not None and (step & 15) == 0:
                    if bool(self._finished[:B].all().item()):
                        break

            torch.cuda.synchronize(self.device)
            decode_s = time.perf_counter() - t_decode_0

            # Single host transfer after loop completes; trim cleanly at EOS (<|eot|> or <|end_of_text|>)
            raw_out = out_tokens[:, :steps_done].cpu().tolist()
            results: List[List[int]] = []
            total_gen_tokens = 0
            for row in raw_out:
                if stop_ids:
                    cut = None
                    for idx_t, tid in enumerate(row):
                        if tid in stop_ids:
                            cut = idx_t + 1
                            break
                    if cut is not None:
                        row = row[:cut]
                results.append(row)
                total_gen_tokens += len(row)

        extra_meta = {
            "model_type": self.meta["model_type"],
            "batch_size": B,
            "prompt_tokens": sum(lengths_list),
            "generated_tokens": total_gen_tokens,
            "prefill_tok_s": round(sum(lengths_list) / max(prefill_s, 1e-6), 2),
            "decode_tok_s": round(total_gen_tokens / max(decode_s, 1e-6), 2),
            "coherent_beta": coherent_beta,
            "plasma_laps": plasma_laps,
            "plasma_top_m": plasma_top_m if plasma_laps > 0 else 0,
            "group_size": self.group_size,
            "vram_allocated_gib": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 2),
        }
        if witness_meta is not None:
            extra_meta["witness"] = witness_meta
        return results, prefill_s, decode_s, n_graph_hits, extra_meta
