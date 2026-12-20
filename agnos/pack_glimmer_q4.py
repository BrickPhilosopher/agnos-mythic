#!/usr/bin/env python3
# agnos/pack_glimmer_q4.py
# Offline 1-layer-at-a-time BF16 -> W4A16 (INT4-G64/128) packer for Muse-Glimmer-1.5-30B.

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def quantize_w4_asym(
    weight: torch.Tensor, group_size: int = 64, device: str = "cuda", row_chunk: int = 16384
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Chunked low-peak-VRAM asymmetric INT4 per-group quantization for y = x @ W.T (<1.5 GiB peak even on 201K vocab).
    Input:  weight [N, K]
    Output:
      qweight [K // 8, N] int32   (8 nibbles packed along K, coalesced along N)
      scales  [K // G, N] float16
      zeros   [K // G, N] float16 (w_min per group -> w_hat = q * scale + zero)
    """
    N, K = weight.shape
    assert K % group_size == 0 and group_size % 8 == 0, f"Bad shape {weight.shape} for G={group_size}"

    qw_cpu = torch.empty((K // 8, N), dtype=torch.int32)
    sc_cpu = torch.empty((K // group_size, N), dtype=torch.float16)
    zp_cpu = torch.empty((K // group_size, N), dtype=torch.float16)

    for start in range(0, N, row_chunk):
        end = min(N, start + row_chunk)
        n_c = end - start
        w = weight[start:end].to(device=device, dtype=torch.float32)
        w_g = w.view(n_c, K // group_size, group_size)
        w_min = w_g.amin(dim=-1)
        w_max = w_g.amax(dim=-1)
        scale = ((w_max - w_min) / 15.0).clamp(min=1e-8)

        q = torch.round((w_g - w_min.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp(0, 15).to(torch.uint8)
        q_k8 = q.view(n_c, K).t().contiguous().view(K // 8, 8, n_c)

        qweight = torch.zeros((K // 8, n_c), dtype=torch.int64, device=device)
        for b in range(8):
            qweight |= (q_k8[:, b, :].to(torch.int64) & 0xF) << (b * 4)

        qw_cpu[:, start:end] = qweight.to(torch.int32).cpu()
        sc_cpu[:, start:end] = scale.t().to(torch.float16).cpu()
        zp_cpu[:, start:end] = w_min.t().to(torch.float16).cpu()
        del w, w_g, w_min, w_max, scale, q, q_k8, qweight
    return qw_cpu.contiguous(), sc_cpu.contiguous(), zp_cpu.contiguous()


def quantize_int8_rowwise(weight: torch.Tensor, device: str = "cuda", row_chunk: int = 32768) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunked row-wise symmetric INT8 quantization for embed_tokens [V, D] (<1.2 GiB peak VRAM)."""
    V, D = weight.shape
    q_cpu = torch.empty((V, D), dtype=torch.int8)
    s_cpu = torch.empty((V,), dtype=torch.float16)
    for start in range(0, V, row_chunk):
        end = min(V, start + row_chunk)
        w = weight[start:end].to(device=device, dtype=torch.float32)
        amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = (amax / 127.0).squeeze(-1)
        q = torch.round(w / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        q_cpu[start:end] = q.cpu()
        s_cpu[start:end] = scale.to(torch.float16).cpu()
        del w, amax, scale, q
    return q_cpu.contiguous(), s_cpu.contiguous()


class ShardedReader:
    """Mmap-backed safetensors reader with < 2 GB peak RAM."""

    def __init__(self, src_dir: Path):
        self.src_dir = src_dir
        idx_path = src_dir / "model.safetensors.index.json"
        if idx_path.exists():
            with open(idx_path, "r") as f:
                self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        else:
            single = src_dir / "model.safetensors"
            assert single.exists(), f"No safetensors index or model.safetensors in {src_dir}"
            with safe_open(str(single), framework="pt", device="cpu") as sf:
                self.weight_map = {k: "model.safetensors" for k in sf.keys()}
        self._handles: Dict[str, object] = {}

    def _get_handle(self, fname: str):
        if fname not in self._handles:
            self._handles[fname] = safe_open(str(self.src_dir / fname), framework="pt", device="cpu")
        return self._handles[fname]

    def get(self, key: str) -> torch.Tensor:
        return self._get_handle(self.weight_map[key]).get_tensor(key)

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def keys(self):
        return list(self.weight_map.keys())


def _extract_text_cfg(cfg: dict) -> dict:
    tcfg = cfg.get("text_config", cfg)
    num_layers = int(tcfg.get("num_hidden_layers", 52))
    layer_types = tcfg.get("layer_types")
    if not layer_types:
        layer_types = [
            "full_attention" if (i % 4 == 3) else "sliding_attention"
            for i in range(num_layers)
        ]
    return {
        "model_type": cfg.get("model_type", "muse_glimmer"),
        "num_hidden_layers": num_layers,
        "hidden_size": int(tcfg.get("hidden_size", 6656)),
        "intermediate_size": int(tcfg.get("intermediate_size", 19968)),
        "num_attention_heads": int(tcfg.get("num_attention_heads", 32)),
        "num_key_value_heads": int(tcfg.get("num_key_value_heads", 2)),
        "head_dim": int(tcfg.get("head_dim", 128)),
        "vocab_size": int(tcfg.get("vocab_size", 202048)),
        "sliding_window": int(tcfg.get("sliding_window", 2048)),
        "rope_theta": float(tcfg.get("rope_theta", 500000.0)),
        "qk_scale_factor": float(tcfg.get("qk_scale_factor", 3.87)),
        "output_multiplier": float(tcfg.get("output_multiplier", 0.19611613513818404)),
        "final_logit_softcapping": float(tcfg.get("final_logit_softcapping", 20.0)),
        "rms_norm_eps": float(tcfg.get("rms_norm_eps", 1e-5)),
        "post_norm_eps": float(tcfg.get("post_norm_eps", 1e-8)),
        "bos_token_id": int(tcfg.get("bos_token_id", cfg.get("bos_token_id", 200000))),
        "eos_token_id": int(tcfg.get("eos_token_id", cfg.get("eos_token_id", 200001))),
        "pad_token_id": int(tcfg.get("pad_token_id", cfg.get("pad_token_id", 200018))),
        "image_token_id": int(cfg.get("image_token_id", 200092)),
        "layer_types": layer_types,
    }


def pack_model(
    src_dir: str,
    dst_dir: str,
    group_size: int = 64,
    embed_dtype: str = "int8",
    kv_fp16: bool = True,
    device: str = "cuda",
):
    t0 = time.time()
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    with open(src / "config.json", "r") as f:
        raw_cfg = json.load(f)
    meta = _extract_text_cfg(raw_cfg)
    meta["group_size"] = group_size
    meta["embed_dtype"] = embed_dtype
    meta["kv_fp16"] = kv_fp16

    reader = ShardedReader(src)
    vision_keys = [k for k in reader.keys() if k.startswith("model.vision_")]
    meta["vision_meta"] = {
        "present_in_source": len(vision_keys) > 0,
        "num_vision_tensors": len(vision_keys),
        "packed": False,
        "source_dir": str(src),
        "vision_config": raw_cfg.get("vision_config", {}),
    }

    total_bytes = 0
    num_layers = meta["num_hidden_layers"]
    print(f"[pack_glimmer_q4] Packing {num_layers} layers | G={group_size} | embed={embed_dtype} | kv_fp16={kv_fp16} | dev={device}")

    # 1) Top weights (embed_tokens, final norm, lm_head)
    top_tensors: Dict[str, torch.Tensor] = {}
    emb = reader.get("model.language_model.embed_tokens.weight")
    if embed_dtype == "int8":
        emb_q, emb_s = quantize_int8_rowwise(emb, device=device)
        top_tensors["embed_tokens.qweight"] = emb_q
        top_tensors["embed_tokens.scales"] = emb_s
    else:
        top_tensors["embed_tokens.weight"] = emb.to(torch.bfloat16).contiguous()
    del emb

    top_tensors["norm.weight"] = reader.get("model.language_model.norm.weight").to(torch.float32).contiguous()

    lm_head = reader.get("lm_head.weight")
    qw, sc, zp = quantize_w4_asym(lm_head, group_size=group_size, device=device)
    top_tensors["lm_head.qweight"] = qw
    top_tensors["lm_head.scales"] = sc
    top_tensors["lm_head.zeros"] = zp
    del lm_head

    top_path = dst / "top_weights.safetensors"
    save_file(top_tensors, str(top_path))
    total_bytes += top_path.stat().st_size
    del top_tensors
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    print(f"  [top] saved {top_path.name} ({top_path.stat().st_size / 1e9:.2f} GB)")

    # 2) Stream 1 layer at a time (0..51)
    for i in range(num_layers):
        lt0 = time.time()
        pfx = f"model.language_model.layers.{i}"
        layer_out: Dict[str, torch.Tensor] = {}

        # All 4 per-layer CenteredRMSNorm weights stored in FP32 (tiny: 106 KB/layer)
        for nm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            layer_out[f"{nm}.weight"] = reader.get(f"{pfx}.{nm}.weight").to(torch.float32).contiguous()

        # Fused Q + Attention Output Gate: [4096 + 4096, 6656] -> W4A16
        q_w = reader.get(f"{pfx}.self_attn.q_proj.weight")
        g_w = reader.get(f"{pfx}.self_attn.gate_proj.weight")
        q_gate_w = torch.cat([q_w, g_w], dim=0)
        del q_w, g_w
        qw, sc, zp = quantize_w4_asym(q_gate_w, group_size=group_size, device=device)
        layer_out["self_attn.q_gate_proj.qweight"] = qw
        layer_out["self_attn.q_gate_proj.scales"] = sc
        layer_out["self_attn.q_gate_proj.zeros"] = zp
        del q_gate_w

        # Fused K + V: [256 + 256, 6656] (FP16 by default: only 354 MB across all 52 layers)
        k_w = reader.get(f"{pfx}.self_attn.k_proj.weight")
        v_w = reader.get(f"{pfx}.self_attn.v_proj.weight")
        kv_w = torch.cat([k_w, v_w], dim=0)
        del k_w, v_w
        if kv_fp16:
            layer_out["self_attn.kv_proj.weight"] = kv_w.to(torch.bfloat16).contiguous()
        else:
            qw, sc, zp = quantize_w4_asym(kv_w, group_size=group_size, device=device)
            layer_out["self_attn.kv_proj.qweight"] = qw
            layer_out["self_attn.kv_proj.scales"] = sc
            layer_out["self_attn.kv_proj.zeros"] = zp
        del kv_w

        # O projection: [6656, 4096] -> W4A16
        o_w = reader.get(f"{pfx}.self_attn.o_proj.weight")
        qw, sc, zp = quantize_w4_asym(o_w, group_size=group_size, device=device)
        layer_out["self_attn.o_proj.qweight"] = qw
        layer_out["self_attn.o_proj.scales"] = sc
        layer_out["self_attn.o_proj.zeros"] = zp
        del o_w

        # Fused MLP Gate + Up: [19968 + 19968, 6656] -> W4A16
        mg_w = reader.get(f"{pfx}.mlp.gate_proj.weight")
        mu_w = reader.get(f"{pfx}.mlp.up_proj.weight")
        mgu_w = torch.cat([mg_w, mu_w], dim=0)
        del mg_w, mu_w
        qw, sc, zp = quantize_w4_asym(mgu_w, group_size=group_size, device=device)
        layer_out["mlp.gate_up_proj.qweight"] = qw
        layer_out["mlp.gate_up_proj.scales"] = sc
        layer_out["mlp.gate_up_proj.zeros"] = zp
        del mgu_w

        # MLP Down: [6656, 19968] -> W4A16
        md_w = reader.get(f"{pfx}.mlp.down_proj.weight")
        qw, sc, zp = quantize_w4_asym(md_w, group_size=group_size, device=device)
        layer_out["mlp.down_proj.qweight"] = qw
        layer_out["mlp.down_proj.scales"] = sc
        layer_out["mlp.down_proj.zeros"] = zp
        del md_w

        lpath = dst / f"layer_{i:02d}.safetensors"
        save_file(layer_out, str(lpath))
        lsize = lpath.stat().st_size
        total_bytes += lsize
        del layer_out
        if i % 8 == 7 or i == num_layers - 1:
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"  [L{i:02d}/{num_layers-1}] {lsize/1e6:.1f} MB | cum={total_bytes/1e9:.2f} GB | {time.time()-lt0:.2f}s/layer")

    # Copy tokenizer assets if present so model_dir is self-contained
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        sp = src / fname
        if sp.exists():
            (dst / fname).write_bytes(sp.read_bytes())

    meta["packed_bytes"] = total_bytes
    meta["packed_gib"] = round(total_bytes / (1024 ** 3), 3)
    meta["pack_seconds"] = round(time.time() - t0, 2)
    with open(dst / "PACK_DONE.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[pack_glimmer_q4] DONE: {meta['packed_gib']:.2f} GiB ({total_bytes/1e9:.2f} GB) in {meta['pack_seconds']:.1f}s -> {dst}")


def main():
    p = argparse.ArgumentParser(description="Pack Muse-Glimmer-1.5-30B to Agnos W4A16 format.")
    p.add_argument("--src", default="./models/muse-glimmer-1.5-30b")
    p.add_argument("--dst", default="./models/muse-glimmer-1.5-30b-agnos-q4")
    p.add_argument("--group-size", type=int, default=64, choices=[64, 128])
    p.add_argument("--embed-dtype", default="int8", choices=["int8", "bf16"])
    p.add_argument("--kv-q4", action="store_true", help="Quantize k_proj/v_proj to Q4 (default: keep FP16)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    pack_model(
        src_dir=args.src,
        dst_dir=args.dst,
        group_size=args.group_size,
        embed_dtype=args.embed_dtype,
        kv_fp16=not args.kv_q4,
        device=args.device,
    )


if __name__ == "__main__":
    main()
