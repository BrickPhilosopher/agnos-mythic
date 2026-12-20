"""agnos/spec_verify.py — Speculative Multi-Token Verification (Exact Greedy Match).

Supports:
  1. DFlash2Drafter: Meta's open-weight Muse-Glimmer-1.5-30B-assistant drafter
     (5 layers, block_size=16, 5.16 GiB BF16).
     Default conventions verified empirically on active_best BF16:
       - tap_offset = -1  => target layer outputs [0, 12, 24, 36, 48] (HF hidden_states[1,13,25,37,49])
       - apply_softcap = False => raw hid @ lm_head.T logits into CandidateSelector
     Uses our verified gfx1151 cooperative NT BF16 kernels + single-launch GPU
     CandidateSelector path kernel (1 sync per draft block instead of 15).
  2. NGramPromptLookupDrafter: Zero-VRAM CPU fallback when DFlash-2 is absent.

Every drafted token is verified in ONE batched BF16 target forward pass
using greedy match (temp=0) — observed greedy parity (448/448 test tokens;
M=1 and M=K+1 use distinct BF16 reduction orders).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from agnos.kernels.triton_bf16_dense import (
    bf16_centered_rmsnorm,
    bf16_gate_up_silu,
    bf16_linear,
    get_hip_bf16_mod,
)


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_rope_bf16(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x.float() * cos + _rotate_half(x).float() * sin).to(x.dtype)


class _DFlash2Layer:
    __slots__ = (
        "input_norm",
        "post_attn_norm",
        "attn_conv_base",
        "attn_conv_proj",
        "mlp_conv_base",
        "mlp_conv_proj",
        "qkv_w",
        "kv_w",
        "q_dim",
        "kv_dim",
        "o_w",
        "q_norm",
        "k_norm",
        "mlp_gu_w",
        "inter_dim",
        "mlp_down_w",
    )

    def __init__(self, sd: Dict[str, torch.Tensor], li: int, device: torch.device, dtype: torch.dtype):
        p = f"layers.{li}."
        self.input_norm = sd[p + "input_layernorm.weight"].to(device=device, dtype=torch.float32).contiguous()
        self.post_attn_norm = sd[p + "post_attention_layernorm.weight"].to(device=device, dtype=torch.float32).contiguous()
        self.attn_conv_base = sd[p + "attention_conv.base_kernel"].to(device=device, dtype=torch.float32).contiguous()
        self.attn_conv_proj = sd[p + "attention_conv.kernel_projection.weight"].to(device=device, dtype=dtype).contiguous()
        self.mlp_conv_base = sd[p + "mlp_conv.base_kernel"].to(device=device, dtype=torch.float32).contiguous()
        self.mlp_conv_proj = sd[p + "mlp_conv.kernel_projection.weight"].to(device=device, dtype=dtype).contiguous()

        qw = sd[p + "self_attn.q_proj.weight"]
        kw = sd[p + "self_attn.k_proj.weight"]
        vw = sd[p + "self_attn.v_proj.weight"]
        self.q_dim = int(qw.shape[0])
        self.kv_dim = int(kw.shape[0])
        self.qkv_w = torch.cat([qw, kw, vw], dim=0).to(device=device, dtype=dtype).contiguous()
        self.kv_w = self.qkv_w[self.q_dim :].contiguous()
        self.o_w = sd[p + "self_attn.o_proj.weight"].to(device=device, dtype=dtype).contiguous()
        self.q_norm = sd[p + "self_attn.q_norm.weight"].to(device=device, dtype=torch.float32).contiguous()
        self.k_norm = sd[p + "self_attn.k_norm.weight"].to(device=device, dtype=torch.float32).contiguous()

        mg = sd[p + "mlp.gate_proj.weight"]
        mu = sd[p + "mlp.up_proj.weight"]
        self.inter_dim = int(mg.shape[0])
        self.mlp_gu_w = torch.cat([mg, mu], dim=0).to(device=device, dtype=dtype).contiguous()
        self.mlp_down_w = sd[p + "mlp.down_proj.weight"].to(device=device, dtype=dtype).contiguous()


class DFlash2Drafter:
    """Meta's open-weight Muse-Glimmer-1.5-30B-assistant BF16 drafter."""

    def __init__(
        self,
        drafter_dir: str,
        device: torch.device,
        max_seq_len: int = 4096,
        dtype: torch.dtype = torch.bfloat16,
        tap_offset: int = -1,
        apply_softcap: bool = False,
    ):
        self.drafter_dir = Path(drafter_dir)
        self.device = device
        self.dtype = dtype
        self.max_seq_len = int(max_seq_len)
        self.tap_offset = int(tap_offset)
        self.apply_softcap = bool(apply_softcap)

        with open(self.drafter_dir / "config.json", "r") as f:
            self.cfg = json.load(f)
        dc = self.cfg["dflash_config"]
        self.hidden_size = int(self.cfg["hidden_size"])
        self.num_layers = int(self.cfg["num_hidden_layers"])
        self.num_heads = int(self.cfg["num_attention_heads"])
        self.num_kv_heads = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg["head_dim"])
        self.gqa_groups = self.num_heads // self.num_kv_heads
        self.rms_eps = float(self.cfg["rms_norm_eps"])
        self.sliding_window = int(self.cfg.get("sliding_window", 2048))
        self.block_size = int(dc["block_size"])
        self.mask_token_id = int(dc["mask_token_id"])
        self.raw_tap_ids = [int(i) for i in dc["target_layer_ids"]]
        self.conv_k = int(dc["conv_kernel_size"])
        self.conv_g = int(dc["conv_group_size"])
        self.num_groups = self.hidden_size // self.conv_g
        self.selector_rank = int(dc["selector_rank"])
        self.selector_top_k = int(dc["selector_top_k"])
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)

        rope_params = self.cfg.get("rope_parameters", {})
        rope_theta = float(rope_params.get("rope_theta", self.cfg.get("rope_theta", 500000.0)))
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(0, self.max_seq_len + 64, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.rope_cos = emb.cos().contiguous()
        self.rope_sin = emb.sin().contiguous()

        sd = load_file(str(self.drafter_dir / "model.safetensors"), device="cpu")
        self.fc_w = sd["fc.weight"].to(device=device, dtype=dtype).contiguous()
        self.hidden_norm_w = sd["hidden_norm.weight"].to(device=device, dtype=torch.float32).contiguous()
        self.final_norm_w = sd["norm.weight"].to(device=device, dtype=torch.float32).contiguous()
        self.sel_hidden_proj = sd["candidate_selector.hidden_projection.weight"].to(device=device, dtype=dtype).contiguous()
        self.sel_pred_cb = sd["candidate_selector.predecessor_codebook"].to(device=device, dtype=dtype).contiguous()
        self.sel_succ_cb = sd["candidate_selector.successor_codebook"].to(device=device, dtype=dtype).contiguous()
        self.layers = [_DFlash2Layer(sd, li, device, dtype) for li in range(self.num_layers)]
        del sd

        # Pre-allocated context + scratch KV cache: [num_layers, max_seq_len+64, num_kv_heads, head_dim]
        cap = self.max_seq_len + 64
        self.k_ctx = torch.empty((self.num_layers, cap, self.num_kv_heads, self.head_dim), dtype=dtype, device=device)
        self.v_ctx = torch.empty((self.num_layers, cap, self.num_kv_heads, self.head_dim), dtype=dtype, device=device)
        self.ctx_len = 0

    @property
    def tap_layer_ids(self) -> List[int]:
        return [i + self.tap_offset for i in self.raw_tap_ids]

    def reset_context(self) -> None:
        self.ctx_len = 0

    def rewind_context(self, new_len: int) -> None:
        self.ctx_len = max(0, int(new_len))

    def _grouped_conv(self, x: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        L, D = x.shape
        g = self.num_groups
        gs = self.conv_g
        blocks = x.float().view(L, g, gs)
        d = dyn.float().view(L, self.conv_k, g)
        out = blocks * (base[0].view(1, g, gs) + d[:, 0].unsqueeze(-1))
        for tap in range(1, self.conv_k):
            if L > tap:
                shifted = torch.zeros_like(blocks)
                shifted[tap:] = blocks[:-tap]
                out = out + shifted * (base[tap].view(1, g, gs) + d[:, tap].unsqueeze(-1))
        return out.view(L, D).to(x.dtype)

    @torch.inference_mode()
    def append_context(self, feat_cat: torch.Tensor, start_pos: int) -> None:
        n = int(feat_cat.shape[0])
        if n <= 0:
            return
        th = _rms_norm(bf16_linear(feat_cat.to(self.dtype), self.fc_w), self.hidden_norm_w, self.rms_eps)
        cos = self.rope_cos[start_pos : start_pos + n].unsqueeze(1)
        sin = self.rope_sin[start_pos : start_pos + n].unsqueeze(1)
        end_pos = start_pos + n
        for li in range(self.num_layers):
            lyr = self.layers[li]
            kv = bf16_linear(th, lyr.kv_w)
            k, v = kv.split(lyr.kv_dim, dim=-1)
            k = _rms_norm(k.view(n, self.num_kv_heads, self.head_dim), lyr.k_norm, self.rms_eps)
            k = _apply_rope_bf16(k, cos, sin)
            v = v.view(n, self.num_kv_heads, self.head_dim)
            self.k_ctx[li, start_pos:end_pos].copy_(k)
            self.v_ctx[li, start_pos:end_pos].copy_(v)
        self.ctx_len = end_pos

    @torch.inference_mode()
    def draft_block(
        self,
        anchor_tok: int,
        start_pos: int,
        embed_fn,
        lm_head_w: torch.Tensor,
        output_multiplier: float = 1.0,
        softcap: float = 0.0,
        max_draft: Optional[int] = None,
    ) -> Tuple[List[int], torch.Tensor]:
        bs = self.block_size if max_draft is None else max(2, min(self.block_size, int(max_draft) + 1))
        K = bs - 1
        toks = torch.full((bs,), self.mask_token_id, dtype=torch.long, device=self.device)
        toks[0] = int(anchor_tok)
        h = embed_fn(toks).to(self.dtype)

        cos = self.rope_cos[start_pos : start_pos + bs].unsqueeze(1)
        sin = self.rope_sin[start_pos : start_pos + bs].unsqueeze(1)

        c_end = self.ctx_len
        c_start = max(0, start_pos - (self.sliding_window - 1))
        # Write block's transient K/V directly into pre-allocated tail slot [c_end : c_end + bs] (zero torch.cat!)
        b_end = c_end + bs

        for li in range(self.num_layers):
            lyr = self.layers[li]
            r = h
            x = _rms_norm(h, lyr.input_norm, self.rms_eps)
            dy_a = bf16_linear(x, lyr.attn_conv_proj).view(bs, 2, self.conv_k, self.num_groups)
            x = self._grouped_conv(x, dy_a[:, 0], lyr.attn_conv_base[0])

            qkv = bf16_linear(x, lyr.qkv_w)
            q, kn, vn = torch.split(qkv, [lyr.q_dim, lyr.kv_dim, lyr.kv_dim], dim=-1)
            q = _apply_rope_bf16(
                _rms_norm(q.view(bs, self.num_heads, self.head_dim), lyr.q_norm, self.rms_eps), cos, sin
            )
            kn = _apply_rope_bf16(
                _rms_norm(kn.view(bs, self.num_kv_heads, self.head_dim), lyr.k_norm, self.rms_eps), cos, sin
            )
            vn = vn.view(bs, self.num_kv_heads, self.head_dim)

            self.k_ctx[li, c_end:b_end].copy_(kn)
            self.v_ctx[li, c_end:b_end].copy_(vn)
            k_all = self.k_ctx[li, c_start:b_end]
            v_all = self.v_ctx[li, c_start:b_end]

            q_t = q.transpose(0, 1).unsqueeze(0)
            k_t = k_all.transpose(0, 1).repeat_interleave(self.gqa_groups, dim=0).unsqueeze(0)
            v_t = v_all.transpose(0, 1).repeat_interleave(self.gqa_groups, dim=0).unsqueeze(0)
            a = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False, scale=self.attn_scale)
            a = a.squeeze(0).transpose(0, 1).contiguous().view(bs, lyr.q_dim)
            a = bf16_linear(a, lyr.o_w)
            a = self._grouped_conv(a, dy_a[:, 1], lyr.attn_conv_base[1])
            h = r + a

            r = h
            x = _rms_norm(h, lyr.post_attn_norm, self.rms_eps)
            dy_m = bf16_linear(x, lyr.mlp_conv_proj).view(bs, 2, self.conv_k, self.num_groups)
            x = self._grouped_conv(x, dy_m[:, 0], lyr.mlp_conv_base[0])
            act = bf16_gate_up_silu(x, lyr.mlp_gu_w)
            m = bf16_linear(act, lyr.mlp_down_w)
            m = self._grouped_conv(m, dy_m[:, 1], lyr.mlp_conv_base[1])
            h = r + m

        hid = _rms_norm(h[1:], self.final_norm_w, self.rms_eps)
        logits = bf16_linear(hid, lm_head_w)
        logits_f = logits.float()
        if self.apply_softcap and softcap > 0.0:
            logits_f = torch.tanh((logits_f * output_multiplier) / softcap) * softcap

        unary, cand = torch.topk(logits_f, k=self.selector_top_k, dim=-1, sorted=False)
        hp = bf16_linear(hid, self.sel_hidden_proj).contiguous()
        hip_mod = get_hip_bf16_mod()
        if hip_mod is not None and hasattr(hip_mod, "dflash2_select_path"):
            out_ids = hip_mod.dflash2_select_path(
                unary.contiguous(), cand.contiguous(), hp,
                self.sel_pred_cb, self.sel_succ_cb, int(anchor_tok),
            )
            return out_ids.tolist(), logits_f

        # Pure-PyTorch fallback
        hp_f = hp.float()
        pred_id = int(anchor_tok)
        draft_ids: List[int] = []
        cand_cpu = cand.tolist()
        for j in range(K):
            pred_vec = self.sel_pred_cb[pred_id].float()
            ctx = pred_vec * hp_f[j]
            succ_vecs = self.sel_succ_cb[cand[j]].float()
            sc = unary[j] + succ_vecs @ ctx
            pick = int(sc.argmax().item())
            pred_id = int(cand_cpu[j][pick])
            draft_ids.append(pred_id)
        return draft_ids, logits_f


class NGramPromptLookupDrafter:
    """Zero-VRAM Prompt-Lookup + N-Gram drafter (CPU <0.2 ms overhead)."""

    def __init__(self, max_draft: int = 7, max_ngram: int = 5, min_ngram: int = 2):
        self.max_draft = int(max_draft)
        self.max_ngram = int(max_ngram)
        self.min_ngram = int(min_ngram)

    def propose(self, history: List[int], k: Optional[int] = None) -> List[int]:
        lim = self.max_draft if k is None else min(self.max_draft, int(k))
        n = len(history)
        if n < self.min_ngram or lim <= 0:
            return []
        for ng in range(min(self.max_ngram, n - 1), self.min_ngram - 1, -1):
            pat = history[n - ng : n]
            for i in range(n - ng - 1, -1, -1):
                if history[i : i + ng] == pat:
                    start = i + ng
                    end = min(start + lim, n)
                    if end > start:
                        return history[start:end]
        return []


def verify_greedy_match(draft_ids: List[int], target_greedy: List[int]) -> Tuple[int, List[int]]:
    """Exact greedy speculative verification.
    Returns (n_accepted_drafts, emitted_tokens); observed greedy parity (448/448 test tokens; M=1 and M=K+1 use distinct BF16 reduction orders).
    """
    acc = 0
    K = len(draft_ids)
    while acc < K and draft_ids[acc] == target_greedy[acc]:
        acc += 1
    return acc, target_greedy[: acc + 1]
