#!/usr/bin/env python3
"""agnos/pack_qwen4_q2g64.py — Stream-pack Qwen4-35B-A3B-FP8 safetensors into Agnos Q2-G64 (~10.9 GB total).
Runs 1 layer at a time (~2 GB RAM peak, uses GPU if available for instant blockwise dequant + Q2-G64 packing).
Fits 100% in RX 7900 XTX (24 GB, 13 GB free for 128-256 KV slots) AND RTX 3060 (12 GB, 32-48 KV slots).
"""
from __future__ import annotations
import argparse, gc, json, os, pathlib, shutil, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file


@torch.no_grad()
def dequant_fp8_block128(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    # w_fp8: [N, K] float8_e4m3fn, scale_inv: [N//128, K//128] float32
    N, K = w_fp8.shape
    wf = w_fp8.to(torch.float32)
    s = scale_inv.to(torch.float32)
    s_rep = s.repeat_interleave(128, dim=0)[:N].repeat_interleave(128, dim=1)[:, :K]
    return wf * s_rep


@torch.no_grad()
def pack_q2_g64_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # w: [E, N, K] float32, K % 64 == 0
    E, N, K = w.shape
    assert K % 64 == 0, f"K={K} not divisible by 64"
    wf = w.view(E, N, K // 64, 64)
    w_min = wf.amin(dim=-1)
    w_max = wf.amax(dim=-1)
    scale = ((w_max - w_min) / 3.0).clamp(min=1e-6)
    q = torch.round((wf - w_min.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp(0, 3).to(torch.uint8)
    q = q.view(E, N, K // 4, 4)
    packed = q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)
    return packed.contiguous(), scale.half().contiguous(), w_min.half().contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    src = pathlib.Path(args.src)
    dst = pathlib.Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    t0 = time.monotonic()
    cfg = json.loads((src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc["num_hidden_layers"])
    n_exp = int(tc["num_experts"])
    D = int(tc["hidden_size"])
    I = int(tc["moe_intermediate_size"])
    wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]

    # Copy config + tokenizer files (small metadata only)
    for fn in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        p = src / fn
        if p.is_file():
            shutil.copy2(p, dst / fn)
    tc_dir = src / "tokenizer-compat"
    if tc_dir.is_dir():
        shutil.copytree(tc_dir, dst / "tokenizer-compat", dirs_exist_ok=True)

    # Cache open shard handles? No, open per-layer shards cleanly to stay low-RAM.
    def load_keys(keys: list[str]) -> dict[str, torch.Tensor]:
        by_sh: dict[str, list[str]] = {}
        for k in keys:
            if k in wmap:
                by_sh.setdefault(wmap[k], []).append(k)
        out: dict[str, torch.Tensor] = {}
        for sh, ks in by_sh.items():
            with safe_open(str(src / sh), framework="pt", device="cpu") as f:
                for k in ks:
                    out[k] = f.get_tensor(k)
        return out

    # 1. Top-level weights (embed_tokens, lm_head, hyper_connection_mixer, final norm)
    top_out = dst / "top_weights.safetensors"
    if not top_out.is_file():
        top_keys = [k for k in wmap if (k.startswith("model.language_model.") or k == "lm_head.weight") and ".layers." not in k]
        top_t = {k: v.half().contiguous() if v.is_floating_point() else v.contiguous() for k, v in load_keys(top_keys).items()}
        save_file(top_t, str(top_out))
        print(f"[PACK-Q2] saved top_weights ({len(top_t)} tensors, {top_out.stat().st_size/1e6:.1f} MB) in {time.monotonic()-t0:.1f}s", flush=True)
        del top_t
        gc.collect()

    # 2. Layer-by-layer Q2-G64 packing of all 256 experts + dense FP16 tensors
    for lid in range(n_layers):
        l_out = dst / f"layer_{lid:02d}_q2.safetensors"
        if l_out.is_file() and l_out.stat().st_size > 100_000_000:
            print(f"[PACK-Q2] layer {lid:02d}/{n_layers} already packed, skipping", flush=True)
            continue
        tl0 = time.monotonic()
        pfx = f"model.language_model.layers.{lid}."
        non_exp_keys = [k for k in wmap if k.startswith(pfx) and ".experts." not in k and ".ple." not in k and ".indexer." not in k]
        tensors = {}
        for k, v in load_keys(non_exp_keys).items():
            short = k[len(pfx):]
            tensors[short] = v.half().contiguous() if v.is_floating_point() else v.contiguous()

        # Load all 256 experts for this layer
        exp_pfx = pfx + "mlp.experts."
        exp_keys = [k for k in wmap if k.startswith(exp_pfx)]
        exp_raw = load_keys(exp_keys)

        for proj_name, out_prefix, N_out, K_in in (
            ("gate_proj", "w_gate", I, D),
            ("up_proj", "w_up", I, D),
            ("down_proj", "w_down", D, I),
        ):
            # Pack in chunks of 32 experts on GPU for tiny VRAM footprint (~500 MB) and max speed
            wp_all = torch.empty((n_exp, N_out, K_in // 4), dtype=torch.uint8)
            ws_all = torch.empty((n_exp, N_out, K_in // 64), dtype=torch.float16)
            wz_all = torch.empty((n_exp, N_out, K_in // 64), dtype=torch.float16)
            chunk = 32
            for e0 in range(0, n_exp, chunk):
                e1 = min(n_exp, e0 + chunk)
                buf = torch.empty((e1 - e0, N_out, K_in), dtype=torch.float32, device=dev)
                for i, e in enumerate(range(e0, e1)):
                    wk = f"{exp_pfx}{e}.{proj_name}.weight"
                    sk = f"{exp_pfx}{e}.{proj_name}.weight_scale_inv"
                    w_t = exp_raw.pop(wk).to(dev)
                    if sk in exp_raw:
                        s_t = exp_raw.pop(sk).to(dev)
                        buf[i] = dequant_fp8_block128(w_t, s_t)
                    else:
                        buf[i] = w_t.float()
                wp, ws, wz = pack_q2_g64_tensor(buf)
                wp_all[e0:e1] = wp.cpu()
                ws_all[e0:e1] = ws.cpu()
                wz_all[e0:e1] = wz.cpu()
                del buf, wp, ws, wz
            tensors[f"{out_prefix}_q2"] = wp_all
            tensors[f"{out_prefix}_s"] = ws_all
            tensors[f"{out_prefix}_z"] = wz_all

        tmp_out = l_out.with_suffix(".safetensors.tmp")
        save_file(tensors, str(tmp_out))
        tmp_out.replace(l_out)
        mb = l_out.stat().st_size / 1e6
        print(f"[PACK-Q2] layer {lid:02d}/{n_layers} packed ({mb:.1f} MB) in {time.monotonic()-tl0:.2f}s (total {time.monotonic()-t0:.1f}s)", flush=True)
        del tensors, exp_raw
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    total_gb = sum(p.stat().st_size for p in dst.glob("*.safetensors")) / 1e9
    (dst / "PACK_DONE.json").write_text(json.dumps({
        "ok": True, "format": "agnos_q2_g64_v1", "layers": n_layers,
        "total_gb": round(total_gb, 3), "elapsed_s": round(time.monotonic() - t0, 2),
    }, indent=2) + "\n")
    print(f"[PACK-Q2] DONE! total={total_gb:.2f} GB in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
