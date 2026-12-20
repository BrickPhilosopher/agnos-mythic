"""agnos/model_qwen4.py — Hardware-Agnostic Native 40-Layer Qwen4-35B-A3B-FP8 Runner inside Agnos Mythic!
ZERO llama.cpp, ZERO GGUF, ZERO EXL3 conversion — reads official Qwen4-35B-A3B-FP8 safetensors directly:
  - 4-stream Qwen4 Gated Hyper-Connections (hc_count=4, lowrank=256)
  - 30 Gated DeltaNet (32v/16k heads, d=128, conv1d=4) layers -> Fused Hardware-Agnostic Triton 3.6 Kernel
  - 10 Gated Full Attention (16q/2kv heads, d=256, 25% partial RoPE) layers -> Static KV Cache + SDPA
  - 40 Sparse FP8 SwiGLU MoE (256 experts, top-8, 512 inter) -> Hardware-Agnostic Triton 3.6 Zero-Sync FP8 MoE
  - HIPGraph / CUDAGraph capture-safe end-to-end!
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

from agnos.kernels.triton_fp8_moe import run_fp8_swiglu_moe_zero_sync
from agnos.kernels.triton_w8a16_linear import W8A16Linear


@triton.jit
def _qwen4_gdn_step_kernel(
    Q_ptr, K_ptr, V_ptr, B_ptr, G_ptr, Z_ptr, NW_ptr, S_ptr, Out_ptr,
    B: tl.constexpr, H_K: tl.constexpr, H_V: tl.constexpr, D: tl.constexpr,
    EPS: tl.constexpr,
):
    """Fused 1-token Gated DeltaNet step + L2-norm + State Update + RMSNormGated!
    100% hardware-agnostic Triton 3.6 (AMD ROCm + NVIDIA CUDA), HIPGraph/CUDAGraph safe.
    Grid: (B * H_V,) — each program owns one [D, D] recurrent state matrix S[b, hv, :, :].
    """
    pid = tl.program_id(0)
    b = pid // H_V
    hv = pid % H_V
    hk = hv // (H_V // H_K)

    offs = tl.arange(0, D)
    q = tl.load(Q_ptr + (b * H_K + hk) * D + offs).to(tl.float32)
    k = tl.load(K_ptr + (b * H_K + hk) * D + offs).to(tl.float32)
    v = tl.load(V_ptr + (b * H_V + hv) * D + offs).to(tl.float32)
    z = tl.load(Z_ptr + (b * H_V + hv) * D + offs).to(tl.float32)
    nw = tl.load(NW_ptr + offs).to(tl.float32)

    beta = tl.load(B_ptr + b * H_V + hv).to(tl.float32)
    g = tl.load(G_ptr + b * H_V + hv).to(tl.float32)
    decay = tl.exp(g)

    # L2-normalize q and k (eps=1e-6) and scale q by 1/sqrt(D)
    q_inv = tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * (1.0 / 11.313708498984761)
    k_inv = tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
    q = q * q_inv
    k = k * k_inv

    # Load S[b, hv, D, D] (row=dk, col=dv) in 2D tile
    s_base = S_ptr + (b * H_V + hv) * D * D
    offs_r = offs[:, None]
    offs_c = offs[None, :]
    S = tl.load(s_base + offs_r * D + offs_c).to(tl.float32)

    S = S * decay
    kv_mem = tl.sum(S * k[:, None], axis=0)
    delta = (v - kv_mem) * beta
    S = S + k[:, None] * delta[None, :]
    tl.store(s_base + offs_r * D + offs_c, S)

    o = tl.sum(S * q[:, None], axis=0)
    # RMSNormGated: (o * rsqrt(mean(o^2)+eps)) * nw * silu(z)
    o_norm = o * tl.rsqrt(tl.sum(o * o, axis=0) * (1.0 / D) + EPS) * nw
    o_gated = o_norm * (z * tl.sigmoid(z))
    tl.store(Out_ptr + (b * H_V + hv) * D + offs, o_gated.to(tl.float16))


def qwen4_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6, group_size: Optional[int] = None) -> torch.Tensor:
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        out = out.flatten(-2)
    else:
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + w.float())).to(x.dtype)


def apply_partial_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q: [B, Hq, T, D], k: [B, Hkv, T, D], cos/sin: [1, 1, T, rot_dim]
    q_r, q_p = q[..., :rot_dim], q[..., rot_dim:]
    k_r, k_p = k[..., :rot_dim], k[..., rot_dim:]
    half = rot_dim // 2
    q_rot = torch.cat((-q_r[..., half:], q_r[..., :half]), dim=-1)
    k_rot = torch.cat((-k_r[..., half:], k_r[..., :half]), dim=-1)
    q_out = torch.cat(((q_r * cos) + (q_rot * sin), q_p), dim=-1)
    k_out = torch.cat(((k_r * cos) + (k_rot * sin), k_p), dim=-1)
    return q_out.to(q.dtype), k_out.to(k.dtype)


@dataclass
class Qwen4LayerState:
    is_linear: bool
    conv_state: Optional[torch.Tensor] = None  # [B, 8192, 4]
    S: Optional[torch.Tensor] = None           # [B, 32, 128, 128] fp32
    k_cache: Optional[torch.Tensor] = None     # [B, 2, max_len, 256] fp16
    v_cache: Optional[torch.Tensor] = None     # [B, 2, max_len, 256] fp16
    kv_len: int = 0


class Qwen4GatedResidual:
    def __init__(self, w: Dict[str, torch.Tensor], pfx: str, hc_count: int, hidden_size: int, eps: float):
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.eps = eps
        self.hc_norm = w[f"{pfx}.hc_norm.weight"].float()
        self.down = w[f"{pfx}.input_mix_weight_down.weight"].half()
        self.up = w[f"{pfx}.input_mix_weight_up.weight"].half()
        inj_k = f"{pfx}.block_inject_weight.weight"
        self.inject = w[inj_k].half() if inj_k in w else None

    def forward(self, hyper_input: torch.Tensor):
        h_norm = qwen4_rmsnorm(hyper_input, self.hc_norm, self.eps, group_size=self.hidden_size)
        mix = F.silu(F.linear(h_norm, self.down) * (1.0 / self.hc_count))
        mix = torch.sigmoid(F.linear(mix, self.up)).unflatten(-1, (self.hc_count, self.hidden_size))
        mixed = (mix * h_norm.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        if self.inject is None:
            return mixed
        inj = 2.0 * torch.sigmoid(F.linear(h_norm, self.inject) * (1.0 / self.hc_count))
        return mixed, inj


class Qwen4Block:
    def __init__(self, lid: int, ltype: str, tc: dict, loader, use_w8_dense: bool = True):
        self.lid = lid
        self.is_linear = (ltype == "linear_attention")
        self.D = int(tc["hidden_size"])
        self.hc_count = int(tc.get("hc_count", 4))
        self.eps = float(tc.get("rms_norm_eps", 1e-6))
        self.n_exp = int(tc["num_experts"])
        self.k_exp = int(tc["num_experts_per_tok"])
        self.norm_topk_prob = bool(tc.get("norm_topk_prob", True) if tc.get("norm_topk_prob") is not None else True)
        self.n_heads = int(tc["num_attention_heads"])
        self.n_kv = int(tc["num_key_value_heads"])
        self.head_dim = int(tc["head_dim"])
        self.rot_dim = int(self.head_dim * float(tc.get("partial_rotary_factor", 0.25)))
        self.hk = int(tc["linear_num_key_heads"])
        self.hv = int(tc["linear_num_value_heads"])
        self.dk = int(tc["linear_key_head_dim"])
        self.dv = int(tc["linear_value_head_dim"])

        pfx = f"model.language_model.layers.{lid}"
        keys = [k for k in loader.weight_map if k.startswith(pfx + ".") and ".experts." not in k and ".indexer." not in k]
        w = loader.load_tensors(keys)

        self.attn_hc = Qwen4GatedResidual(w, f"{pfx}.attn_hyper_connection", self.hc_count, self.D, self.eps)
        self.mlp_hc = Qwen4GatedResidual(w, f"{pfx}.mlp_hyper_connection", self.hc_count, self.D, self.eps)

        def _lin(t):
            th = t.half()
            if use_w8_dense and th.shape[0] % 64 == 0 and th.shape[1] % 64 == 0 and th.numel() >= 1024 * 1024:
                return W8A16Linear.from_fp16(th)
            return th

        if self.is_linear:
            # Fuse QKV + Z + B + A into ONE dense linear projection for minimal launches!
            qkv_w = w[f"{pfx}.linear_attn.in_proj_qkv.weight"].half()
            z_w = w[f"{pfx}.linear_attn.in_proj_z.weight"].half()
            b_w = w[f"{pfx}.linear_attn.in_proj_b.weight"].half()
            a_w = w[f"{pfx}.linear_attn.in_proj_a.weight"].half()
            self.lin_qkvz = _lin(torch.cat([qkv_w, z_w], dim=0))
            self.w_ba = torch.cat([b_w, a_w], dim=0).contiguous()
            self.conv_w = w[f"{pfx}.linear_attn.conv1d.weight"].squeeze(1).half().contiguous()  # [8192, 4]
            self.a_neg = -w[f"{pfx}.linear_attn.A_log"].float().exp().contiguous()
            self.dt_bias = w[f"{pfx}.linear_attn.dt_bias"].float().contiguous()
            self.gdn_norm_w = w[f"{pfx}.linear_attn.norm.weight"].float().contiguous()
            self.lin_out = _lin(w[f"{pfx}.linear_attn.out_proj.weight"])
        else:
            q_w = w[f"{pfx}.self_attn.q_proj.weight"].half()
            k_w = w[f"{pfx}.self_attn.k_proj.weight"].half()
            v_w = w[f"{pfx}.self_attn.v_proj.weight"].half()
            self.lin_qkv = _lin(torch.cat([q_w, k_w, v_w], dim=0))
            self.q_norm_w = w[f"{pfx}.self_attn.q_norm.weight"].float().contiguous()
            self.k_norm_w = w[f"{pfx}.self_attn.k_norm.weight"].float().contiguous()
            self.lin_o = _lin(w[f"{pfx}.self_attn.o_proj.weight"])

        # Shared expert + router
        self.router_w = w[f"{pfx}.mlp.gate.weight"].half().contiguous()
        self.shared_gate_w = w[f"{pfx}.mlp.shared_expert_gate.weight"].half().contiguous()
        self.shared_gu = torch.cat([
            w[f"{pfx}.mlp.shared_expert.gate_proj.weight"].half(),
            w[f"{pfx}.mlp.shared_expert.up_proj.weight"].half(),
        ], dim=0).contiguous()
        self.shared_down = w[f"{pfx}.mlp.shared_expert.down_proj.weight"].half().contiguous()

        # Load all 256 FP8 E4M3 experts straight from safetensors (zero conversion!)
        I = int(tc["moe_intermediate_size"])
        self.w_gate_u8 = torch.empty((self.n_exp, I, self.D), dtype=torch.uint8, device=loader.device)
        self.s_gate = torch.empty((self.n_exp, I // 128, self.D // 128), dtype=torch.float32, device=loader.device)
        self.w_up_u8 = torch.empty((self.n_exp, I, self.D), dtype=torch.uint8, device=loader.device)
        self.s_up = torch.empty((self.n_exp, I // 128, self.D // 128), dtype=torch.float32, device=loader.device)
        self.w_down_u8 = torch.empty((self.n_exp, self.D, I), dtype=torch.uint8, device=loader.device)
        self.s_down = torch.empty((self.n_exp, self.D // 128, I // 128), dtype=torch.float32, device=loader.device)

        exp_pfx = f"{pfx}.mlp.experts."
        by_shard: Dict[str, List[Tuple[int, str, str]]] = {}
        for e in range(self.n_exp):
            for suf in ("gate_proj.weight", "gate_proj.weight_scale_inv", "up_proj.weight", "up_proj.weight_scale_inv", "down_proj.weight", "down_proj.weight_scale_inv"):
                k = f"{exp_pfx}{e}.{suf}"
                by_shard.setdefault(loader.weight_map[k], []).append((e, suf, k))
        for shard, items in by_shard.items():
            with safe_open(str(loader.root / shard), framework="pt", device=str(loader.device)) as f:
                for e, suf, k in items:
                    t = f.get_tensor(k)
                    if suf == "gate_proj.weight":
                        self.w_gate_u8[e].copy_(t.view(torch.uint8))
                    elif suf == "gate_proj.weight_scale_inv":
                        self.s_gate[e].copy_(t.float())
                    elif suf == "up_proj.weight":
                        self.w_up_u8[e].copy_(t.view(torch.uint8))
                    elif suf == "up_proj.weight_scale_inv":
                        self.s_up[e].copy_(t.float())
                    elif suf == "down_proj.weight":
                        self.w_down_u8[e].copy_(t.view(torch.uint8))
                    elif suf == "down_proj.weight_scale_inv":
                        self.s_down[e].copy_(t.float())

    @staticmethod
    def _apply_lin(x: torch.Tensor, lin) -> torch.Tensor:
        if isinstance(lin, W8A16Linear):
            return lin(x)
        return F.linear(x, lin)

    def forward_linear(self, x: torch.Tensor, st: Qwen4LayerState) -> torch.Tensor:
        B, T, D = x.shape
        qkvz = self._apply_lin(x, self.lin_qkvz)
        qkv_raw = qkvz[..., :8192]
        z = qkvz[..., 8192:]
        ba = F.linear(x, self.w_ba)
        b_raw = ba[..., :self.hv]
        a_raw = ba[..., self.hv:]

        if st.conv_state is None:
            st.conv_state = torch.zeros((B, 8192, 4), dtype=x.dtype, device=x.device)
            st.S = torch.zeros((B, self.hv, self.dk, self.dv), dtype=torch.float32, device=x.device)

        if T == 1:
            # HIPGraph-safe in-place rolling conv1d + fused Triton GDN step!
            st.conv_state[:, :, :3].copy_(st.conv_state[:, :, 1:].clone())
            st.conv_state[:, :, 3].copy_(qkv_raw[:, 0, :])
            conv_out = F.silu((st.conv_state * self.conv_w.unsqueeze(0)).sum(dim=-1))  # [B, 8192]
            q = conv_out[:, :2048].contiguous()
            k = conv_out[:, 2048:4096].contiguous()
            v = conv_out[:, 4096:8192].contiguous()
            beta = torch.sigmoid(b_raw[:, 0, :].float()).contiguous()
            g = (self.a_neg * F.softplus(a_raw[:, 0, :].float() + self.dt_bias)).contiguous()
            out = torch.empty((B, self.hv, self.dv), dtype=x.dtype, device=x.device)
            _qwen4_gdn_step_kernel[(B * self.hv,)](
                q, k, v, beta, g, z[:, 0, :].contiguous(), self.gdn_norm_w, st.S, out,
                B=B, H_K=self.hk, H_V=self.hv, D=self.dv, EPS=self.eps,
            )
            return self._apply_lin(out.view(B, 1, 4096), self.lin_out)

        # Prefill T > 1: exact causal conv1d + recurrent loop (clean & fast for prompt lengths)
        qkv_t = qkv_raw.transpose(1, 2)  # [B, 8192, T]
        padded = torch.cat([st.conv_state[:, :, 1:], qkv_t], dim=-1)  # [B, 8192, T+3]
        st.conv_state.copy_(padded[:, :, -4:])
        conv_out = F.silu(F.conv1d(padded, self.conv_w.unsqueeze(1), groups=8192)).transpose(1, 2)
        q = conv_out[..., :2048].view(B, T, self.hk, self.dk)
        k = conv_out[..., 2048:4096].view(B, T, self.hk, self.dk)
        v = conv_out[..., 4096:8192].view(B, T, self.hv, self.dv)
        beta = torch.sigmoid(b_raw.float())
        g = self.a_neg.view(1, 1, -1) * F.softplus(a_raw.float() + self.dt_bias.view(1, 1, -1))
        out_seq = torch.empty((B, T, self.hv, self.dv), dtype=x.dtype, device=x.device)
        for t in range(T):
            o_t = torch.empty((B, self.hv, self.dv), dtype=x.dtype, device=x.device)
            _qwen4_gdn_step_kernel[(B * self.hv,)](
                q[:, t].contiguous(), k[:, t].contiguous(), v[:, t].contiguous(),
                beta[:, t].contiguous(), g[:, t].contiguous(), z[:, t].contiguous(),
                self.gdn_norm_w, st.S, o_t,
                B=B, H_K=self.hk, H_V=self.hv, D=self.dv, EPS=self.eps,
            )
            out_seq[:, t] = o_t
        return self._apply_lin(out_seq.view(B, T, 4096), self.lin_out)

    def forward_full_attn(self, x: torch.Tensor, st: Qwen4LayerState, cos: torch.Tensor, sin: torch.Tensor, pos_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self._apply_lin(x, self.lin_qkv)
        qg = qkv[..., :8192].view(B, T, self.n_heads, self.head_dim * 2)
        q, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(B, T, -1)
        k = qkv[..., 8192:8704].view(B, T, self.n_kv, self.head_dim)
        v = qkv[..., 8704:9216].view(B, T, self.n_kv, self.head_dim)

        q = qwen4_rmsnorm(q, self.q_norm_w, self.eps).transpose(1, 2)  # [B, 16, T, 256]
        k = qwen4_rmsnorm(k, self.k_norm_w, self.eps).transpose(1, 2)  # [B, 2, T, 256]
        v = v.transpose(1, 2)
        q, k = apply_partial_rope(q, k, cos, sin, self.rot_dim)

        if st.k_cache is None:
            max_len = max(1024, T + 512)
            st.k_cache = torch.zeros((B, self.n_kv, max_len, self.head_dim), dtype=x.dtype, device=x.device)
            st.v_cache = torch.zeros((B, self.n_kv, max_len, self.head_dim), dtype=x.dtype, device=x.device)
            st.kv_len = 0

        if pos_idx is not None and T == 1:
            st.k_cache.index_copy_(2, pos_idx, k)
            st.v_cache.index_copy_(2, pos_idx, v)
            max_len = st.k_cache.shape[2]
            kv_pos = torch.arange(max_len, device=x.device).view(1, 1, 1, max_len)
            attn_mask = kv_pos <= pos_idx.view(1, 1, 1, 1)
            k_cur = st.k_cache.repeat_interleave(self.n_heads // self.n_kv, dim=1)
            v_cur = st.v_cache.repeat_interleave(self.n_heads // self.n_kv, dim=1)
            a = F.scaled_dot_product_attention(q, k_cur, v_cur, attn_mask=attn_mask)
        else:
            st.k_cache[:, :, st.kv_len : st.kv_len + T, :] = k
            st.v_cache[:, :, st.kv_len : st.kv_len + T, :] = v
            st.kv_len += T
            k_cur = st.k_cache[:, :, : st.kv_len, :].repeat_interleave(self.n_heads // self.n_kv, dim=1)
            v_cur = st.v_cache[:, :, : st.kv_len, :].repeat_interleave(self.n_heads // self.n_kv, dim=1)
            a = F.scaled_dot_product_attention(q, k_cur, v_cur, is_causal=(T > 1))

        a = a.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate)
        return self._apply_lin(a, self.lin_o)

    def forward_moe(self, x: torch.Tensor, coherent_beta: float = 0.0) -> torch.Tensor:
        B, T, D = x.shape
        N = B * T
        xf = x.reshape(N, D)
        logits = F.linear(xf, self.router_w).float()
        probs = F.softmax(logits, dim=-1)

        if coherent_beta > 0.0 and N >= 8:
            a4 = torch.topk(probs, k=4, dim=-1).indices
            hot = probs.mean(dim=0, keepdim=True)
            nudged = (probs + coherent_beta * hot).scatter(1, a4, -1e9)
            t4 = torch.topk(nudged, k=self.k_exp - 4, dim=-1).indices
            top_i = torch.cat([a4, t4], dim=-1)
            top_w = probs.gather(1, top_i)
        else:
            top_w, top_i = torch.topk(probs, k=self.k_exp, dim=-1)

        if self.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        # Routed FP8 SwiGLU MoE via our zero-sync Triton 3.6 kernel!
        routed = run_fp8_swiglu_moe_zero_sync(
            xf, top_i, top_w,
            self.w_gate_u8, self.s_gate,
            self.w_up_u8, self.s_up,
            self.w_down_u8, self.s_down,
            block_m=16 if N <= 128 else 32,
        )

        # Shared expert
        gu = F.linear(xf, self.shared_gu)
        sh = F.linear(F.silu(gu[:, :512]) * gu[:, 512:], self.shared_down)
        sh = torch.sigmoid(F.linear(xf, self.shared_gate_w)) * sh
        return (routed + sh).view(B, T, D)

    def forward(self, hyper_input: torch.Tensor, st: Qwen4LayerState, cos: torch.Tensor, sin: torch.Tensor, coherent_beta: float = 0.0, pos_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_in, inj = self.attn_hc.forward(hyper_input)
        mix_out = self.forward_linear(x_in, st) if self.is_linear else self.forward_full_attn(x_in, st, cos, sin, pos_idx=pos_idx)
        hyper_input = hyper_input + (mix_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        x_mlp, inj_m = self.mlp_hc.forward(hyper_input)
        mlp_out = self.forward_moe(x_mlp, coherent_beta=coherent_beta)
        return hyper_input + (mlp_out.unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)


class Qwen4Loader:
    def __init__(self, root: str, device: str = "cuda"):
        self.root = Path(root)
        self.device = torch.device(device)
        cfg = json.loads((self.root / "config.json").read_text())
        self.tc = cfg.get("text_config", cfg)
        self.weight_map: Dict[str, str] = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]

    def load_tensors(self, keys: List[str]) -> Dict[str, torch.Tensor]:
        by_shard: Dict[str, List[str]] = {}
        for k in keys:
            if k in self.weight_map:
                by_shard.setdefault(self.weight_map[k], []).append(k)
        out: Dict[str, torch.Tensor] = {}
        for shard, ks in by_shard.items():
            with safe_open(str(self.root / shard), framework="pt", device=str(self.device)) as f:
                for k in ks:
                    out[k] = f.get_tensor(k)
        return out


class AgnosQwen4_35B:
    def __init__(self, model_dir: str, device: str = "cuda", use_w8_dense: bool = True):
        t0 = time.monotonic()
        self.loader = Qwen4Loader(model_dir, device=device)
        self.tc = self.loader.tc
        self.device = torch.device(device)
        self.D = int(self.tc["hidden_size"])
        self.hc_count = int(self.tc.get("hc_count", 4))
        self.eps = float(self.tc.get("rms_norm_eps", 1e-6))
        self.rot_dim = int(int(self.tc["head_dim"]) * float(self.tc.get("partial_rotary_factor", 0.25)))
        rp = self.tc.get("rope_parameters") or {}
        self.rope_theta = float(rp.get("rope_theta") or self.tc.get("rope_theta") or 10000000.0)

        top_keys = [
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        ]
        top = self.loader.load_tensors(top_keys)
        self.embed = top["model.language_model.embed_tokens.weight"].half()
        self.lm_head = W8A16Linear.from_fp16(top["lm_head.weight"].half()) if use_w8_dense else top["lm_head.weight"].half()
        self.final_hc = Qwen4GatedResidual(top, "model.language_model.hyper_connection_mixer", self.hc_count, self.D, self.eps)

        # Precompute partial RoPE cos/sin table up to 4096 positions
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.rot_dim, 2, device=self.device, dtype=torch.float32) / self.rot_dim))
        pos = torch.arange(4096, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.rope_cos = emb.cos().half().view(1, 1, 4096, self.rot_dim)
        self.rope_sin = emb.sin().half().view(1, 1, 4096, self.rot_dim)

        ltypes = self.tc["layer_types"]
        self.blocks: List[Qwen4Block] = []
        for i, lt in enumerate(ltypes):
            self.blocks.append(Qwen4Block(i, lt, self.tc, self.loader, use_w8_dense=use_w8_dense))
            if (i + 1) % 10 == 0:
                print(f"[AGNOS-QWEN4] loaded {i+1}/{len(ltypes)} layers ({time.monotonic()-t0:.1f}s)", flush=True)
        print(f"[AGNOS-QWEN4] FULL 40L QWEN4-35B-A3B-FP8 READY ON {device} in {time.monotonic()-t0:.1f}s (ZERO GGUF, ZERO EXL3!)", flush=True)

    def init_states(self, B: int, max_len: int = 1024) -> List[Qwen4LayerState]:
        states = []
        for blk in self.blocks:
            if blk.is_linear:
                states.append(Qwen4LayerState(
                    is_linear=True,
                    conv_state=torch.zeros((B, 8192, 4), dtype=torch.float16, device=self.device),
                    S=torch.zeros((B, blk.hv, blk.dk, blk.dv), dtype=torch.float32, device=self.device),
                ))
            else:
                states.append(Qwen4LayerState(
                    is_linear=False,
                    k_cache=torch.zeros((B, blk.n_kv, max_len, blk.head_dim), dtype=torch.float16, device=self.device),
                    v_cache=torch.zeros((B, blk.n_kv, max_len, blk.head_dim), dtype=torch.float16, device=self.device),
                    kv_len=0,
                ))
        return states

    @torch.no_grad()
    def forward_step(self, token_ids: torch.Tensor, states: List[Qwen4LayerState], pos_start: int = 0, coherent_beta: float = 0.0, pos_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T = token_ids.shape
        x = self.embed[token_ids]  # [B, T, 2048]
        h = x.repeat(1, 1, self.hc_count).contiguous()  # [B, T, 8192]
        if pos_idx is not None and T == 1:
            cos = self.rope_cos[:, :, pos_idx, :]
            sin = self.rope_sin[:, :, pos_idx, :]
        else:
            cos = self.rope_cos[:, :, pos_start : pos_start + T, :]
            sin = self.rope_sin[:, :, pos_start : pos_start + T, :]
        for blk, st in zip(self.blocks, states):
            h = blk.forward(h, st, cos, sin, coherent_beta=coherent_beta, pos_idx=pos_idx)
        out = self.final_hc.forward(h[:, -1:, :])
        if isinstance(self.lm_head, W8A16Linear):
            return self.lm_head(out)[:, 0, :]
        return F.linear(out, self.lm_head)[:, 0, :]

    @torch.no_grad()
    def generate_hipgraph(self, prompts: List[List[int]], max_new: int = 64, coherent_beta: float = 0.0) -> Tuple[List[List[int]], float, float, float, int]:
        B = len(prompts)
        T0 = len(prompts[0])
        states = self.init_states(B, max_len=max(512, T0 + max_new + 16))
        inp = torch.tensor(prompts, dtype=torch.long, device=self.device)

        torch.cuda.synchronize()
        tp0 = time.monotonic()
        logits = self.forward_step(inp, states, pos_start=0, coherent_beta=coherent_beta)
        torch.cuda.synchronize()
        tp = time.monotonic() - tp0

        next_tok = logits.argmax(dim=-1, keepdim=True)  # [B, 1]
        out_ids = [[int(next_tok[b, 0].item())] for b in range(B)]

        # Warmup 1 step at T0 before HIPGraph capture
        pos_buf = torch.tensor([T0], dtype=torch.long, device=self.device)
        tok_buf = next_tok.clone()
        logits_w = self.forward_step(tok_buf, states, coherent_beta=coherent_beta, pos_idx=pos_buf)
        next_tok = logits_w.argmax(dim=-1, keepdim=True)
        for b in range(B):
            out_ids[b].append(int(next_tok[b, 0].item()))

        # Capture full 40-layer HIPGraph / CUDAGraph!
        torch.cuda.synchronize()
        tc0 = time.monotonic()
        tok_buf.copy_(next_tok)
        pos_buf.fill_(T0 + 1)
        g = torch.cuda.CUDAGraph()
        out_logits_buf = None
        with torch.cuda.graph(g):
            out_logits_buf = self.forward_step(tok_buf, states, coherent_beta=coherent_beta, pos_idx=pos_buf)
            next_tok_buf = out_logits_buf.argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        t_cap = time.monotonic() - tc0

        torch.cuda.synchronize()
        tg0 = time.monotonic()
        steps = max(1, max_new - 2)
        for s in range(steps):
            pos_buf.fill_(T0 + 1 + s)
            g.replay()
            tok_buf.copy_(next_tok_buf)
            if B == 1 or s == steps - 1:
                nt = next_tok_buf[:, 0].tolist()
                if B == 1:
                    out_ids[0].append(nt[0])
        torch.cuda.synchronize()
        tg = time.monotonic() - tg0
        return out_ids, tp, t_cap, tg, B * steps


if __name__ == "__main__":
    from transformers import AutoTokenizer
    root = os.environ.get("AGNOS_QWEN4_DIR", "./models/qwen4-35b-a3b-fp8-hf")
    tok = AutoTokenizer.from_pretrained(root, trust_remote_code=True)
    msgs = [{"role": "user", "content": "Write a concise Python function `def fib(n: int) -> int:` returning the n-th Fibonacci number."}]
    prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok.encode(prompt_str, add_special_tokens=False)

    model = AgnosQwen4_35B(root, device="cuda", use_w8_dense=True)
    for B, max_new, beta in [(1, 64, 0.0), (16, 48, 0.0), (64, 32, 0.0), (128, 24, 0.0), (256, 20, 0.0)]:
        ids, tp, tcap, tg, ntok = model.generate_hipgraph([enc] * B, max_new=max_new, coherent_beta=beta)
        kts = (ntok / max(1e-6, tg)) / 1000.0
        tpm = (ntok / max(1e-6, tg)) * 60.0 / 200.0
        print(f"[AGNOS-QWEN4-HIPGRAPH] B={B:3d} | prefill={tp:.2f}s | cap={tcap:.2f}s | {ntok} tok in {tg:.2f}s ({kts:.4f} ktok/s = {tpm:.1f} tasks/min)", flush=True)
        if B == 1:
            print(f"[AGNOS-QWEN4-SAMPLE] {tok.decode(ids[0])[:320]!r}", flush=True)
    print("AGNOS_QWEN4_BENCH_DONE", flush=True)
