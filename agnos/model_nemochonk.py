"""agnos/model_nemochonk.py — Hardware-Agnostic Native 36-Block (72-Layer) NemoChonk-Nano 95B-A7B Runner!
ZERO llama.cpp, ZERO GGUF conversion — reads official Mistral safetensors directly into unified GPU RAM:
  - 3-wide Hyper-Connection residual stream (sigmoid read, 2*sigmoid write, diagonal retention)
  - 28 GDP (Gated DeltaNet w/ r=3 Householder updates + conv1d) blocks -> Tree-WY Zero-Clone Solver
  - 8 MQA (n_kv_heads=1, head_dim=256, NoPE) attention blocks -> Flash/SDPA
  - 31 Latent MoE (512 MXFP4 experts, 768->4096->768 ReLU^2) -> Hardware-Agnostic Triton 3.6 Fused MXFP4 + Anchor-4 (beta <= 0.25)
"""
from __future__ import annotations
import os

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

from agnos.kernels.triton_mxfp4_moe import agnos_triton_mxfp4_grouped_kernel
from agnos.kernels.triton_mxfp4_moe_v3 import run_mxfp4_moe_zero_sync
from agnos.kernels.triton_w8a16_linear import W8A16Linear
from agnos.kernels.triton_hc_stream import hc_read_rmsnorm, hc_write_inplace


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * w


def relu_sqr(x: torch.Tensor) -> torch.Tensor:
    r = 16.0 * torch.tanh(F.relu(x.float()) / 16.0)
    return (r * r).to(x.dtype)


class NemoChonkLoader:
    """Fast shard-grouped safetensors loader straight to device (zero GGUF!)."""

    def __init__(self, model_dir: str, device: str = "cuda"):
        self.root = Path(model_dir)
        self.device = torch.device(device)
        self.params = json.loads((self.root / "params.json").read_text())
        self.weight_map: Dict[str, str] = json.loads(
            (self.root / "consolidated.safetensors.index.json").read_text()
        )["weight_map"]
        self.pattern: str = self.params["hybrid_layer_pattern"]
        self.blocks: List[str] = re.findall(r"[M*][-E]?", self.pattern)
        # Map fused block index -> (mixer_layer_idx, ffn_layer_idx_or_None)
        self.block_layer_ids: List[Tuple[int, Optional[int]]] = []
        cur = 0
        for b in self.blocks:
            if len(b) == 2:
                self.block_layer_ids.append((cur, cur + 1))
                cur += 2
            else:
                self.block_layer_ids.append((cur, None))
                cur += 1

    def load_tensors(self, keys: List[str], dtype_map=None) -> Dict[str, torch.Tensor]:
        by_shard: Dict[str, List[str]] = {}
        for k in keys:
            if k in self.weight_map:
                by_shard.setdefault(self.weight_map[k], []).append(k)
        out: Dict[str, torch.Tensor] = {}
        for shard, ks in by_shard.items():
            with safe_open(str(self.root / shard), framework="pt", device=str(self.device)) as f:
                for k in ks:
                    t = f.get_tensor(k)
                    if dtype_map is not None:
                        t = dtype_map(k, t)
                    out[k] = t
        return out


class NemoChonkBlock:
    """One fused NemoChonk block: mixer (M=GDP or *=MQA) + optional FFN (-=Dense or E=512-Expert MXFP4 MoE)."""

    def __init__(self, bid: int, btype: str, mixer_lid: int, ffn_lid: Optional[int], loader: NemoChonkLoader):
        self.bid = bid
        self.btype = btype
        self.is_gdp = "M" in btype
        self.is_moe = "E" in btype
        self.has_dense_ffn = "-" in btype
        self.params = loader.params
        self.eps = float(self.params.get("norm_eps", 1e-5))
        self.max_forget = float(self.params["residual"]["wide_residual"]["retention"]["max_forget"])
        self.routed_scale = float(self.params["moe"]["routed_scale"])
        self.n_exp = int(self.params["moe"]["num_experts"])
        self.k_exp = int(self.params["moe"]["num_experts_per_tok"])
        self.device = loader.device

        pfx_m = f"layers.{mixer_lid}."
        keys = [k for k in loader.weight_map if k.startswith(pfx_m) and ".experts." not in k and not k.endswith(".qscale_weight")]
        if ffn_lid is not None:
            pfx_f = f"layers.{ffn_lid}."
            keys += [k for k in loader.weight_map if k.startswith(pfx_f) and ".experts." not in k and not k.endswith(".qscale_weight")]

        def _cast(k, t):
            if t.dtype == torch.bfloat16:
                if any(s in k for s in ("read_logit", "write_logit", "retention_logit", "A_log", "dt_bias", "router_biases", "norm")):
                    return t.float()
                return t.half()  # Native FP16 for full WMMA/Tensor-Core speed!
            return t

        w = loader.load_tensors(keys, dtype_map=_cast)
        self.w = {}
        for k, v in w.items():
            # Strip layers.<id>. prefix so both single-idx (*E/ME) and split-idx (M-) blocks share one clean namespace!
            rest = k.split(".", 2)[2]
            self.w[rest] = v

        self.m_read = torch.sigmoid(self.w["attention_connection.reader.read_logit"]).half()
        self.m_write = (2.0 * torch.sigmoid(self.w["attention_connection.writer.write_logit"])).half()
        self.m_ret = (1.0 - self.max_forget * torch.sigmoid(-self.w["attention_connection.writer.discount.retention_logit"])).half()

        if "ffn_connection.reader.read_logit" in self.w:
            self.f_read = torch.sigmoid(self.w["ffn_connection.reader.read_logit"]).half()
            self.f_write = (2.0 * torch.sigmoid(self.w["ffn_connection.writer.write_logit"])).half()
            self.f_ret = (1.0 - self.max_forget * torch.sigmoid(-self.w["ffn_connection.writer.discount.retention_logit"])).half()

        if self.is_gdp:
            self.a_neg = -torch.exp(self.w["attention.decay.A_log"].float())
            self.dt_bias = self.w["attention.decay.dt_bias"].float()
            self.lin_gdp_in = W8A16Linear(torch.cat([
                self.w.pop("attention.wq.weight"),
                self.w.pop("attention.wk.weight"),
                self.w.pop("attention.wv.weight"),
                self.w.pop("attention.w_beta.weight"),
                self.w.pop("attention.w_decay.weight"),
                self.w.pop("attention.wo_gate.weight"),
            ], dim=0))
            self.q_conv_w = self.w.pop("attention.q_conv1d.weight").view(-1, 4).half().contiguous()
            self.k_conv_w = self.w.pop("attention.k_conv1d.weight").view(-1, 4).half().contiguous()
            self.v_conv_w = self.w.pop("attention.v_conv1d.weight").view(-1, 4).half().contiguous()
            self.o_norm_w = self.w.pop("attention.o_norm.weight").half().contiguous()
        else:
            self.lin_mqa_qkv = W8A16Linear(torch.cat([
                self.w.pop("attention.wq.weight"),
                self.w.pop("attention.wk.weight"),
                self.w.pop("attention.wv.weight"),
            ], dim=0))
        self.lin_wo = W8A16Linear(self.w.pop("attention.wo.weight"))

        if self.is_moe:
            exp_lid = mixer_lid if f"layers.{mixer_lid}.gate.weight" in loader.weight_map else ffn_lid
            self.s_read = torch.sigmoid(self.w["shortcut_moe_reader.read_logit"]).half()
            norm_k = next(k for k in self.w if "routed_expert" in k and "norm" in k)
            self.routed_exp_norm_w = self.w[norm_k].half().contiguous()
            self._moe_scratch = {}
            self.lin_exp_dn = W8A16Linear(self.w.pop("routed_expert_down_proj.weight"))
            self.lin_exp_up = W8A16Linear(self.w.pop("routed_expert_up_proj.weight"))
            self.lin_sh_w1 = W8A16Linear(self.w.pop("shared_experts.w1.weight"))
            self.lin_sh_w2 = W8A16Linear(self.w.pop("shared_experts.w2.weight"))
            self.W1_p = torch.empty((self.n_exp, 4096, 384), dtype=torch.uint8, device=self.device)
            self.W1_s = torch.empty((self.n_exp, 4096, 24), dtype=torch.uint8, device=self.device)
            self.W2_p = torch.empty((self.n_exp, 768, 2048), dtype=torch.uint8, device=self.device)
            self.W2_s = torch.empty((self.n_exp, 768, 128), dtype=torch.uint8, device=self.device)
            by_shard: Dict[str, List[Tuple[int, str, str]]] = {}
            for e in range(self.n_exp):
                for suf in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                    k = f"layers.{exp_lid}.experts.{e}.{suf}"
                    by_shard.setdefault(loader.weight_map[k], []).append((e, suf, k))
            for shard, items in by_shard.items():
                with safe_open(str(loader.root / shard), framework="pt", device=str(self.device)) as f:
                    for e, suf, k in items:
                        t = f.get_tensor(k)
                        if suf == "w1.weight": self.W1_p[e] = t
                        elif suf == "w1.weight_scale": self.W1_s[e] = t
                        elif suf == "w2.weight": self.W2_p[e] = t
                        elif suf == "w2.weight_scale": self.W2_s[e] = t
        elif self.has_dense_ffn:
            self.lin_ffn_w1 = W8A16Linear(self.w.pop("ffn.ffn.w1.weight"))
            self.lin_ffn_w2 = W8A16Linear(self.w.pop("ffn.ffn.w2.weight"))

    def _read_stream(self, streams: torch.Tensor, rw: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
        return hc_read_rmsnorm(streams, rw, norm_w, self.eps)

    def _write_stream(self, streams: torch.Tensor, ret: torch.Tensor, ww: torch.Tensor, upd: torch.Tensor) -> torch.Tensor:
        return hc_write_inplace(streams, ret, ww, upd)

    @torch.no_grad()
    def forward_mqa(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = F.linear(x, self.w["attention.wq.weight"]).view(B, T, 16, 256).transpose(1, 2)  # [B, 16, T, 256]
        k = F.linear(x, self.w["attention.wk.weight"]).view(B, T, 1, 256).transpose(1, 2)   # [B, 1, T, 256]
        v = F.linear(x, self.w["attention.wv.weight"]).view(B, T, 1, 256).transpose(1, 2)   # [B, 1, T, 256]
        k = k.expand(B, 16, T, 256)
        v = v.expand(B, 16, T, 256)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, 4096)
        return F.linear(a, self.w["attention.wo.weight"])

    @torch.no_grad()
    def forward_gdp(self, x: torch.Tensor) -> torch.Tensor:
        # Exact NemoChonk Gated DeltaNet with r=3 Householder updates + depthwise conv1d(4)!
        B, T, D = x.shape
        H, dq, dv, r = 24, 128, 64, 3
        q = F.linear(x, self.w["attention.wq.weight"])  # [B, T, 24*128]
        k = F.linear(x, self.w["attention.wk.weight"])  # [B, T, 24*3*128]
        v = F.linear(x, self.w["attention.wv.weight"])  # [B, T, 24*3*64]

        def conv_silu(t_in, cw):
            # cw: [C, 4] or [C, 1, 4]
            w_c = cw.view(cw.shape[0], 1, -1)
            t_c = t_in.transpose(1, 2)  # [B, C, T]
            t_pad = F.pad(t_c, (w_c.shape[-1] - 1, 0))
            return F.silu(F.conv1d(t_pad, w_c, groups=w_c.shape[0]).transpose(1, 2))

        q = conv_silu(q, self.w["attention.q_conv1d.weight"]).view(B, T, H, dq)
        k = conv_silu(k, self.w["attention.k_conv1d.weight"]).view(B, T, H, r, dq)
        v = conv_silu(v, self.w["attention.v_conv1d.weight"]).view(B, T, H, r, dv)
        q = F.normalize(q.float(), dim=-1, eps=1e-6)
        k = F.normalize(k.float(), dim=-1, eps=1e-6)
        v = v.float()

        beta = torch.sigmoid(F.linear(x, self.w["attention.w_beta.weight"]).float()).view(B, T, H, r)
        g = F.softplus(F.linear(x, self.w["attention.w_decay.weight"]).float() + self.dt_bias) * self.a_neg  # [B, T, H]

        # Exact recurrent state update [B, H, dv, dq] (for small prefill T; Tree-WY kicks in during tree decode!)
        S = torch.zeros((B, H, dv, dq), device=x.device, dtype=torch.float32)
        outs = torch.empty((B, T, H, dv), device=x.device, dtype=torch.float32)
        for t in range(T):
            S = S * torch.exp(g[:, t]).view(B, H, 1, 1)
            for u in range(r):
                ku = k[:, t, :, u, :]  # [B, H, dq]
                vu = v[:, t, :, u, :]  # [B, H, dv]
                bu = beta[:, t, :, u].view(B, H, 1)
                pred = torch.einsum("bhvd,bhd->bhv", S, ku)
                S = S + torch.einsum("bhv,bhd->bhvd", bu * (vu - pred), ku)
            outs[:, t] = torch.einsum("bhvd,bhd->bhv", S, q[:, t])

        out = outs.reshape(B, T, H * dv).half()
        gate = F.silu(F.linear(x, self.w["attention.wo_gate.weight"]))
        out = rms_norm(out * gate, self.w["attention.o_norm.weight"].half(), self.eps)
        return F.linear(out, self.w["attention.wo.weight"])

    @torch.no_grad()
    def forward_routed_moe(self, routed: torch.Tensor, coherent_beta: float = 0.25) -> torch.Tensor:
        B, T, D = routed.shape
        N = B * T
        r_flat = routed.reshape(N, D)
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
        lat = self.lin_exp_dn(r_flat).contiguous()
        y_lat = run_mxfp4_moe_zero_sync(
            lat, top_i, top_w, self.W1_p, self.W1_s, self.W2_p, self.W2_s,
            n_experts=self.n_exp, scratch=self._moe_scratch,
        )
        y_lat = rms_norm(y_lat.half(), self.routed_exp_norm_w, self.eps)
        return self.lin_exp_up(y_lat).view(B, T, D)

    @torch.no_grad()
    def forward_shared_moe(self, x: torch.Tensor) -> torch.Tensor:
        sh = relu_sqr(self.lin_sh_w1(x))
        return self.lin_sh_w2(sh)

    @torch.no_grad()
    def forward_moe(self, x: torch.Tensor, routed: torch.Tensor, coherent_beta: float = 0.25) -> torch.Tensor:
        B, T, D = x.shape
        N = B * T
        r_flat = routed.reshape(N, D)
        x_flat = x.reshape(N, D)
        
        logits = F.linear(r_flat, self.w[f"gate.weight"]).float()
        probs = torch.sigmoid(logits)
        scores = probs + self.w[f"router_biases"].float().unsqueeze(0)

        if coherent_beta > 0.0 and N >= 8:
            a4 = torch.topk(scores, k=4, dim=-1).indices
            hot = probs.mean(dim=0, keepdim=True)
            nudged = (scores + coherent_beta * hot).scatter(1, a4, -1e9)
            t6 = torch.topk(nudged, k=self.k_exp - 4, dim=-1).indices
            top_i = torch.cat([a4, t6], dim=-1)
        else:
            top_i = torch.topk(scores, k=self.k_exp, dim=-1).indices

        top_w = probs.gather(1, top_i)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)) * self.routed_scale

        # Project into 768-dim latent & fire OUR ZERO-SYNC Static-Grid Triton 3.6 MXFP4 MoE Kernel!
        lat = self.lin_exp_dn(r_flat).contiguous()  # [N, 768]
        Y_out = run_mxfp4_moe_zero_sync(
            lat, top_i, top_w,
            self.W1_p, self.W1_s, self.W2_p, self.W2_s,
            n_experts=self.n_exp, scratch=self._moe_scratch,
        )

        lat_out = rms_norm(Y_out.half(), self.routed_exp_norm_w, self.eps)
        routed_out = self.lin_exp_up(lat_out)

        # Shared expert (ReLU^2)
        sh = relu_sqr(self.lin_sh_w1(x_flat))
        sh = self.lin_sh_w2(sh)
        return (routed_out + sh).view(B, T, D)

    @torch.no_grad()
    def forward(self, streams: torch.Tensor, coherent_beta: float = 0.25) -> torch.Tensor:
        cur = self._read_stream(streams, self.m_read, self.w["attention_norm.weight"])
        shortcut = self._read_stream(streams, self.s_read, self.w[f"shortcut_moe_pre_norm.weight"]) if self.is_moe else None
        mix_out = self.forward_gdp(cur) if self.is_gdp else self.forward_mqa(cur)
        streams = self._write_stream(streams, self.m_ret, self.m_write, mix_out)

        if self.is_moe:
            ffn_in = self._read_stream(streams, self.f_read, self.w["ffn_norm.weight"])
            ffn_out = self.forward_moe(ffn_in, shortcut, coherent_beta=coherent_beta)
            streams = self._write_stream(streams, self.f_ret, self.f_write, ffn_out)
        elif self.has_dense_ffn:
            ffn_in = self._read_stream(streams, self.f_read, self.w["ffn_norm.weight"])
            h = relu_sqr(F.linear(ffn_in, self.w["ffn.ffn.w1.weight"]))
            ffn_out = F.linear(h, self.w["ffn.ffn.w2.weight"])
            streams = self._write_stream(streams, self.f_ret, self.f_write, ffn_out)
        return streams


def selftest_blocks():
    root = os.environ.get("AGNOS_MODEL_DIR", "./models/NemoChonk-Nano-95B-A7B-Preview")
    loader = NemoChonkLoader(root, device="cuda")
    print(f"[AGNOS-NEMOCHONK] parsed {len(loader.blocks)} fused blocks: {loader.blocks[:8]} ...", flush=True)
    # Test Block 0 (M- GDP + Dense FFN) AND Block 3 (*E MQA + 512-Expert Triton MXFP4 MoE) LIVE on real weights!
    t0 = time.monotonic()
    b0 = NemoChonkBlock(0, loader.blocks[0], *loader.block_layer_ids[0], loader)
    b3 = NemoChonkBlock(3, loader.blocks[3], *loader.block_layer_ids[3], loader)
    torch.cuda.synchronize()
    print(f"[AGNOS-NEMOCHONK] loaded Block 0 ({b0.btype}) + Block 3 ({b3.btype}, 512 MXFP4 experts) in {time.monotonic()-t0:.2f}s", flush=True)

    # Real token embedding forward pass!
    emb = loader.load_tensors(["tok_embeddings.weight"], dtype_map=lambda k, t: t.half())["tok_embeddings.weight"]
    ids = torch.tensor([[1, 100, 200, 300, 400, 500, 600, 700]], device="cuda")
    x0 = emb[ids]  # [1, 8, 3072]
    streams = x0.unsqueeze(2).repeat(1, 1, 3, 1).contiguous()
    s1 = b0.forward(streams)
    s2 = b3.forward(s1, coherent_beta=0.25)
    torch.cuda.synchronize()
    assert torch.isfinite(s2).all(), "NaN/Inf in native forward!"
    print(f"[AGNOS-NEMOCHONK] NATIVE BLOCK SELFTEST PASS! shape={tuple(s2.shape)} norm={s2.float().norm().item():.2f} finite=True", flush=True)


if __name__ == "__main__":
    selftest_blocks()
