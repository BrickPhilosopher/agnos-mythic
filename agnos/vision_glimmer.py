"""agnos/vision_glimmer.py — On-Demand Native Vision Tower for AgnosGlimmerQ4 (Tessera PNG ingestion).

Loads Muse-Glimmer-1.5's 50-layer vision_tower + vision_adapter + vision_projection (809 BF16 tensors,
3.844 GB total) directly from model-00012-of-00012.safetensors onto CPU (0.0 GiB VRAM overhead during
live decode, keeping the 24 GiB RX 7900 XTX safely <=20.5 GiB), and encodes any Tessera PNG into
exact [N_img, 6656] perception-normed embeddings ready for image_token_id=200092 slot injection.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from PIL import Image
from safetensors import safe_open

DEFAULT_SOURCE_DIR = Path(os.environ.get("AGNOS_VISION_DIR", "./models/muse-glimmer-1.5-30b"))
IMAGE_TOKEN_ID = 200092


class GlimmerNativeVisionTower(nn.Module):
    """CPU-resident native Muse-Glimmer-1.5 vision encoder (zero live decode VRAM cost)."""

    def __init__(self, source_dir: Union[str, Path] = DEFAULT_SOURCE_DIR, device: str = "cpu", dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
        from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            MuseGlimmerRMSNorm,
            MuseGlimmerVisionAdapter,
            MuseGlimmerVisionModel,
        )

        self.source_dir = Path(source_dir)
        self.device = torch.device(device)
        self.dtype = dtype

        cfg = MuseGlimmerConfig.from_pretrained(str(self.source_dir))
        self.config = cfg
        self.image_token_id = int(getattr(cfg, "image_token_id", IMAGE_TOKEN_ID))
        self.merge_size = int(cfg.vision_config.merge_size)

        proc_cfg = json.loads((self.source_dir / "processor_config.json").read_text())["image_processor"]
        self.processor = MuseGlimmerImageProcessor(**{
            k: v for k, v in proc_cfg.items() if k != "image_processor_type"
        })

        self.vision_tower = MuseGlimmerVisionModel._from_config(cfg.vision_config)
        self.vision_adapter = MuseGlimmerVisionAdapter(cfg)
        self.vision_projection = nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False)
        self.perception_emb_norm = MuseGlimmerRMSNorm(eps=cfg.text_config.rms_norm_eps, with_scale=False)

        # Load ONLY the 809 vision tensors straight from shard 12 (never touches the 55 GB text shards)
        idx = json.loads((self.source_dir / "model.safetensors.index.json").read_text())
        wm = idx["weight_map"]
        vkeys = [k for k in wm if "vision" in k]
        shards = sorted(set(wm[k] for k in vkeys))

        vt_sd, va_sd, vp_sd = {}, {}, {}
        for sh in shards:
            with safe_open(str(self.source_dir / sh), framework="pt", device="cpu") as f:
                for k in vkeys:
                    if wm[k] != sh:
                        continue
                    t = f.get_tensor(k)
                    if k.startswith("model.vision_tower."):
                        vt_sd[k[len("model.vision_tower."):]] = t
                    elif k.startswith("model.vision_adapter."):
                        va_sd[k[len("model.vision_adapter."):]] = t
                    elif k.startswith("model.vision_projection."):
                        vp_sd[k[len("model.vision_projection."):]] = t

        missing_vt, unexp_vt = self.vision_tower.load_state_dict(vt_sd, strict=False)
        missing_va, unexp_va = self.vision_adapter.load_state_dict(va_sd, strict=False)
        missing_vp, unexp_vp = self.vision_projection.load_state_dict(vp_sd, strict=False)
        self.load_report = {
            "num_tensors": len(vkeys),
            "shards": shards,
            "missing": list(missing_vt) + list(missing_va) + list(missing_vp),
            "unexpected": list(unexp_vt) + list(unexp_va) + list(unexp_vp),
        }
        self.to(device=self.device, dtype=self.dtype)
        self.eval()

    @torch.inference_mode()
    def forward(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        pv = pixel_values.to(device=self.device, dtype=self.dtype)
        gt = image_grid_thw.to(device=self.device)
        out = self.vision_tower(pixel_values=pv, grid_thw=gt)
        feats = self.vision_adapter(out.last_hidden_state)
        feats = self.vision_projection(feats)
        feats = self.perception_emb_norm(feats)
        return feats

    @torch.inference_mode()
    def encode_image(self, image: Union[str, Path, Image.Image]) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        t0 = time.perf_counter()
        img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
        orig_size = img.size
        batch = self.processor(images=[img], return_tensors="pt")
        pv = batch["pixel_values"]
        grid_thw = batch["image_grid_thw"]
        feats = self.forward(pv, grid_thw)
        n_tokens = int(feats.shape[0])
        elapsed_s = time.perf_counter() - t0
        meta = {
            "orig_size": list(orig_size),
            "grid_thw": grid_thw.tolist(),
            "num_vision_tokens": n_tokens,
            "embed_shape": list(feats.shape),
            "embed_norm_mean": round(float(feats.float().norm(dim=-1).mean().item()), 4),
            "encode_s": round(elapsed_s, 3),
            "device": str(self.device),
        }
        return feats, grid_thw, meta
