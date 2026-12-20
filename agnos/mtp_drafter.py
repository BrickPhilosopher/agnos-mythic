"""agnos/mtp_drafter.py — Native 1-Block NemoChonk MTP (Multi-Token Prediction) Speculative Drafter!
Loads Mistral's official mtp_layers.0 directly from safetensors (zero extra downloads, zero GGUF),
runs at ~1/40th the cost of the 95B trunk via our hardware-agnostic Triton 3.6 MXFP4 + W8A16 kernels,
and chains autoregressively for K=3..8 draft steps before 1-pass verification.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from agnos.kernels.triton_mxfp4_moe_v3 import run_mxfp4_moe_zero_sync
from agnos.kernels.triton_w8a16_linear import W8A16Linear
from agnos.model_nemochonk import NemoChonkLoader, relu_sqr, rms_norm


class NemoChonkMTPHead:
    def __init__(self, loader: NemoChonkLoader):
        self.device = loader.device
        self.params = loader.params
        self.n_exp = int(self.params["moe"]["num_experts"])
        self.k_exp = int(self.params["moe"]["num_experts_per_tok"])
        self.routed_scale = float(self.params["moe"].get("routed_scaling_factor", 1.0))

        self.w = {}
        self.q = {}
        dense_keys = [
            k for k in loader.weight_map
            if (k.startswith("mtp_layers.0.") or k.startswith("mtp_"))
            and ".experts." not in k and not k.endswith(".qscale_weight")
        ]
        loaded_d = loader.load_tensors(
            dense_keys,
            dtype_map=lambda k, t: (t.float() if any(s in k for s in ("norm", "router_biases", "bias")) else t.half()) if t.dtype == torch.bfloat16 else t,
        )
        for k, t in loaded_d.items():
            short = k.replace("mtp_layers.0.", "")
            if t.ndim == 2 and t.dtype == torch.float16 and not any(
                s in short for s in ("gate.weight", "indexer")
            ):
                self.q[short] = W8A16Linear(t)
            else:
                self.w[short] = t

        # Load 512 MXFP4 experts for MTP block in one batched shard scan
        exp_keys = []
        for e in range(self.n_exp):
            for suf in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                exp_keys.append(f"mtp_layers.0.experts.{e}.{suf}")
        loaded_e = loader.load_tensors(exp_keys)
        W1_p = torch.stack([loaded_e[f"mtp_layers.0.experts.{e}.w1.weight"] for e in range(self.n_exp)], dim=0).contiguous()
        W1_s = torch.stack([loaded_e[f"mtp_layers.0.experts.{e}.w1.weight_scale"] for e in range(self.n_exp)], dim=0).contiguous()
        W2_p = torch.stack([loaded_e[f"mtp_layers.0.experts.{e}.w2.weight"] for e in range(self.n_exp)], dim=0).contiguous()
        W2_s = torch.stack([loaded_e[f"mtp_layers.0.experts.{e}.w2.weight_scale"] for e in range(self.n_exp)], dim=0).contiguous()
        self.W1_p, self.W1_s, self.W2_p, self.W2_s = W1_p, W1_s, W2_p, W2_s

        # Fuse QKV for MTP MQA (same 16 Q heads, 1 KV head, head_dim=256)
        # Re-read fp16 q/k/v or keep individual W8A16Linears (already super fast!)
        self.k_cache = None
        self.v_cache = None
        self.kv_len = 0
        self.scratch = {}

    def reset_cache(self, B: int, max_len: int = 1024):
        self.k_cache = torch.empty((B, 1, max_len, 256), dtype=torch.float16, device=self.device)
        self.v_cache = torch.empty((B, 1, max_len, 256), dtype=torch.float16, device=self.device)
        self.kv_len = 0

    def rewind_cache(self, new_len: int):
        self.kv_len = new_len

    @torch.no_grad()
    def step(
        self,
        tok_embd_vec: torch.Tensor,  # [B, T, 3072] fp16
        h_prev: torch.Tensor,        # [B, T, 3072] fp16 (pre-output-norm hidden state from trunk or prior MTP)
        coherent_beta: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (out_normed [B, T, 3072], h_next [B, T, 3072])."""
        B, T, D = tok_embd_vec.shape
        if self.k_cache is None or self.k_cache.shape[0] != B or (self.kv_len + T) > self.k_cache.shape[2]:
            self.reset_cache(B, max(1024, T + 512))

        e = rms_norm(tok_embd_vec, self.w["mtp_norm_e.weight"])
        h = rms_norm(h_prev, self.w["mtp_norm_h.weight"])
        x = self.q["mtp_linear.weight"](torch.cat([e, h], dim=-1))

        # MQA attention
        cur = rms_norm(x, self.w["attention_norm.weight"])
        q = self.q["attention.wq.weight"](cur).view(B, T, 16, 256).transpose(1, 2)
        k = self.q["attention.wk.weight"](cur).view(B, T, 1, 256).transpose(1, 2)
        v = self.q["attention.wv.weight"](cur).view(B, T, 1, 256).transpose(1, 2)
        self.k_cache[:, :, self.kv_len : self.kv_len + T, :] = k
        self.v_cache[:, :, self.kv_len : self.kv_len + T, :] = v
        self.kv_len += T
        k_cur = self.k_cache[:, :, : self.kv_len, :].expand(B, 16, self.kv_len, 256)
        v_cur = self.v_cache[:, :, : self.kv_len, :].expand(B, 16, self.kv_len, 256)
        is_causal = (T > 1) and (self.kv_len == T)
        a = F.scaled_dot_product_attention(q, k_cur, v_cur, is_causal=is_causal)
        a = a.transpose(1, 2).contiguous().view(B, T, 4096)
        residual = x + self.q["attention.wo.weight"](a)

        # Shortcut MoE + shared expert
        ffn_in = rms_norm(residual, self.w["ffn_norm.weight"])
        routed_in = rms_norm(x, self.w["shortcut_moe_pre_norm.weight"]) if "shortcut_moe_pre_norm.weight" in self.w else ffn_in

        N = B * T
        r_flat = routed_in.reshape(N, D).half()
        logits = F.linear(r_flat, self.w["gate.weight"]).float()
        probs = torch.sigmoid(logits)
        scores = probs + self.w["router_biases"].unsqueeze(0)
        if coherent_beta > 0.0 and N >= 16:
            a4 = torch.topk(scores, k=4, dim=-1).indices
            mask = torch.zeros_like(scores, dtype=torch.bool)
            mask.scatter_(1, a4, True)
            heat = mask.float().mean(dim=0, keepdim=True)
            adj = scores + coherent_beta * heat
            adj = adj.masked_fill(mask, -1e9)
            t6 = torch.topk(adj, k=self.k_exp - 4, dim=-1).indices
            top_i = torch.cat([a4, t6], dim=-1)
        else:
            top_i = torch.topk(scores, k=self.k_exp, dim=-1).indices
        top_w = probs.gather(1, top_i)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)) * self.routed_scale

        lat = self.q["routed_expert_down_proj.weight"](r_flat).contiguous()
        y_lat = run_mxfp4_moe_zero_sync(
            lat, top_i, top_w, self.W1_p, self.W1_s, self.W2_p, self.W2_s,
            n_experts=self.n_exp, scratch=self.scratch,
        )
        y_lat = rms_norm(y_lat.half(), self.w["routed_expert_norm.weight"].half())
        y_routed = self.q["routed_expert_up_proj.weight"](y_lat).view(B, T, D)

        sh = relu_sqr(self.q["shared_experts.w1.weight"](ffn_in))
        y_shared = self.q["shared_experts.w2.weight"](sh)
        h_next = residual + y_shared + y_routed
        out = rms_norm(h_next, self.w["mtp_norm.weight"].half())
        return out, h_next
