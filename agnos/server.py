"""agnos/server.py — Minimal-Dependency (Python stdlib HTTP server + PyTorch/ROCm/Triton runtime) OpenAI-Compatible Local HTTP Server for Agnos Mythic.
Wires the full Agnos Mythic execution stack into a dynamic continuous-batching request path:
  - DynamicBatchScheduler: coalesces concurrent /v1/chat/completions into B=1..256/512 GPU waves
  - /slots + /health telemetry compatible with continuous-batching slot counters
  - Embedded Tessera front-end (`agnos.tessera_in`) for long code/log context compression metadata
  - Modular State Cartridge Cache (`agnos.modular_cache` + `q4_0_had` Hadamard 4-bit KV)
  - Triton 3.6 MXFP4/FP8/Q2/W8A16/HC-Stream kernels + optional HIP BF16 GEMV (gfx1151)
  - 4-Note Semantic Chords + River Flow loop guard + N-gram lookup (`agnos.chords_out`)

Usage:
  AGNOS_MODEL_DIR=/path/to/model python3 -m agnos.server --arch auto --device auto --host 127.0.0.1 --port 8080 --max-slots 256
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import hmac
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, List, Optional, Tuple

from agnos.chords_out import ChordRiverGuard, ngram_prompt_lookup_draft
from agnos.tessera_in import compact_for_tessera, get_tessera_stats, should_activate_tessera

MAX_SIDECAR_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB cap on /sidecar/* JSON payloads
DEFAULT_SIDECAR_DIR = "./.agnos_sidecar_state"
DEFAULT_SIDECAR_FILENAME = "agnos_sidecar_state.pt"
_SIDECAR_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.pt$")


def get_sidecar_state_dir(base_dir: Optional[str | Path] = None) -> Path:
    raw_dir = base_dir if base_dir is not None else os.environ.get("AGNOS_SIDECAR_DIR", DEFAULT_SIDECAR_DIR)
    return Path(raw_dir).resolve()


def resolve_sidecar_state_path(raw_name: Any, base_dir: Optional[str | Path] = None) -> Tuple[Path, str]:
    """Validate a sidecar checkpoint filename and pin it strictly inside AGNOS_SIDECAR_DIR.

    Rejects absolute paths, path separators, '..', non-.pt extensions, and symlink escapes.
    Returns (resolved_path, safe_filename).
    """
    if raw_name is None or raw_name == "":
        name = DEFAULT_SIDECAR_FILENAME
    elif isinstance(raw_name, str):
        name = raw_name
    else:
        raise ValueError("invalid_filename")
    if (
        "/" in name
        or "\\" in name
        or ".." in name
        or os.path.isabs(name)
        or not _SIDECAR_FILENAME_RE.fullmatch(name)
    ):
        raise ValueError("invalid_filename")
    state_dir = get_sidecar_state_dir(base_dir)
    resolved = (state_dir / name).resolve()
    if resolved.parent != state_dir or resolved.name != name:
        raise ValueError("invalid_filename")
    return resolved, name


def check_sidecar_bearer_auth(auth_header: Optional[str], expected_token: Optional[str] = None) -> bool:
    """Fail-closed Bearer token check for all /sidecar/* endpoints."""
    token = expected_token if expected_token is not None else os.environ.get("AGNOS_SIDECAR_TOKEN", "")
    if not token or not isinstance(auth_header, str):
        return False
    prefix = "Bearer "
    if not auth_header.startswith(prefix):
        return False
    provided = auth_header[len(prefix):]
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), token.encode("utf-8"))


@dataclass
class BatchItem:
    req_id: str
    tokens: List[int]
    max_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    seed: Optional[int] = None
    event: threading.Event = field(default_factory=threading.Event)
    result_tokens: List[int] = field(default_factory=list)
    prefill_s: float = 0.0
    decode_s: float = 0.0
    batch_size: int = 1
    error: Optional[str] = None


class DynamicBatchScheduler:
    """Coalesces concurrent HTTP requests into B=1..max_batch GPU waves (up to max_slots in flight)."""

    def __init__(
        self,
        generate_batch_fn: Callable[[List[List[int]], int], Tuple[List[List[int]], float, float]],
        max_slots: int = 256,
        max_batch: int = 256,
        batch_window_ms: float = 40.0,
    ):
        self.generate_batch_fn = generate_batch_fn
        self.max_slots = max(1, int(max_slots))
        self.max_batch = max(1, min(int(max_batch), self.max_slots))
        self.max_wave_tokens = max(512, int(os.environ.get("AGNOS_MAX_WAVE_TOKENS", "8192")))
        self.batch_window_s = max(0.001, float(batch_window_ms) / 1000.0)
        self._cond = threading.Condition()
        self._queue: deque[BatchItem] = deque()
        self._active: int = 0
        self._total_requests: int = 0
        self._total_batches: int = 0
        self._stopped: bool = False
        self._worker = threading.Thread(target=self._loop, name="agnos-batch-scheduler", daemon=True)
        self._worker.start()

    def stats(self) -> dict:
        with self._cond:
            queued = len(self._queue)
            active = self._active
            in_flight = queued + active
            return {
                "max_slots": self.max_slots,
                "max_batch": self.max_batch,
                "active_slots": active,
                "queued_slots": queued,
                "free_slots": max(0, self.max_slots - in_flight),
                "total_requests": self._total_requests,
                "total_batches": self._total_batches,
            }

    def slots_payload(self) -> list:
        st = self.stats()
        busy = min(st["max_slots"], st["active_slots"] + st["queued_slots"])
        return [{"id": i, "is_processing": i < busy} for i in range(st["max_slots"])]

    def submit(self, tokens: List[int], max_tokens: int, timeout_s: Optional[float] = None, temperature: float = 0.0, top_p: float = 1.0, seed: Optional[int] = None) -> BatchItem:
        if timeout_s is None:
            timeout_s = float(os.environ.get("AGNOS_SUBMIT_TIMEOUT_S", "600.0"))
        item = BatchItem(req_id=uuid.uuid4().hex[:12], tokens=tokens, max_tokens=max_tokens, temperature=float(temperature), top_p=float(top_p), seed=int(seed) if seed is not None else None)
        with self._cond:
            if len(self._queue) + self._active >= self.max_slots:
                item.error = f"server_slots_full:{self.max_slots}"
                return item
            self._queue.append(item)
            self._total_requests += 1
            self._cond.notify()
        if not item.event.wait(timeout=timeout_s):
            item.error = "batch_timeout"
        return item

    def stop(self):
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._worker.join(timeout=2.0)

    def _loop(self):
        while True:
            batch: List[BatchItem] = []
            with self._cond:
                while not self._queue and not self._stopped:
                    self._cond.wait(timeout=0.5)
                if self._stopped and not self._queue:
                    return
                # Brief coalescing window so concurrent callers fuse into one GPU wave
                deadline = time.monotonic() + self.batch_window_s
                while len(self._queue) < self.max_batch and not self._stopped:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._cond.wait(timeout=rem)
                # Bucket by output size & prompt length so short requests do not stall behind long ones
                def _out_bucket(mt: int) -> int:
                    return 0 if mt <= 128 else (1 if mt <= 512 else 2)
                first = self._queue.popleft()
                batch.append(first)
                first_toks = max(1, len(first.tokens))
                first_ob = _out_bucket(first.max_tokens)
                wave_toks = first_toks
                deferred: deque[BatchItem] = deque()
                while self._queue:
                    nxt = self._queue.popleft()
                    nxt_toks = max(1, len(nxt.tokens))
                    same_ob = _out_bucket(nxt.max_tokens) == first_ob
                    close_len = (nxt_toks <= max(512, first_toks * 2)) and (first_toks <= max(512, nxt_toks * 2))
                    same_samp = (nxt.temperature > 0.0) == (first.temperature > 0.0)
                    if len(batch) < self.max_batch and same_ob and same_samp and close_len and (wave_toks + nxt_toks) <= self.max_wave_tokens:
                        batch.append(nxt)
                        wave_toks += nxt_toks
                    else:
                        deferred.append(nxt)
                if deferred:
                    self._queue = deferred
                self._active = len(batch)
                self._total_batches += 1

            prompts = [b.tokens for b in batch]
            max_new = max(b.max_tokens for b in batch)
            sampling_params = [(b.temperature, b.top_p, b.seed) for b in batch]
            try:
                if any(t > 0.0 for t, _, _ in sampling_params):
                    gens, tp, tg = self.generate_batch_fn(prompts, max_new, sampling_params=sampling_params)
                else:
                    gens, tp, tg = self.generate_batch_fn(prompts, max_new)
                for b, gen in zip(batch, gens):
                    b.result_tokens = gen[: b.max_tokens]
                    b.prefill_s = tp
                    b.decode_s = tg
                    b.batch_size = len(batch)
                    b.event.set()
            except Exception as exc:
                err = f"{type(exc).__name__}:{exc}"
                for b in batch:
                    b.error = err
                    b.event.set()
            finally:
                with self._cond:
                    self._active = 0


class HighConcurrencyHTTPServer(ThreadingHTTPServer):
    request_queue_size = 4096
    allow_reuse_address = True
    daemon_threads = True


def build_http_server(
    host: str,
    port: int,
    model_id: str,
    encode_fn: Callable[[str], List[int]],
    decode_fn: Callable[[List[int]], str],
    scheduler: DynamicBatchScheduler,
    n_blocks: int = 40,
    mod_cache: Any = None,
    encode_messages_fn: Optional[Callable[..., List[int]]] = None,
    postprocess_fn: Optional[Callable[[str], Tuple[str, str]]] = None,
    max_prompt_tokens: int = 12000,
    sidecar: Any = None,
    model_ref: Any = None,
    gpu_lock: Optional[threading.Lock] = None,
    max_seq_len: Optional[int] = None,
    image_generate_fn: Optional[Callable[..., Tuple[List[int], float, float, dict]]] = None,
    arch_family: Optional[str] = None,
    kernel_backend: Optional[str] = None,
    hardware_backend: Optional[str] = None,
) -> HighConcurrencyHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: Any):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                st = scheduler.stats()
                self._send_json(200, {
                    "status": "ok",
                    "engine": "agnos-mythic",
                    "model": model_id,
                    "blocks": n_blocks,
                    "slots_idle": st["free_slots"],
                    "slots_processing": st["active_slots"] + st["queued_slots"],
                    **st,
                    "modular_cache_hits": getattr(mod_cache, "hits", 0),
                    "modular_cache_misses": getattr(mod_cache, "misses", 0),
                    "modular_cache_tokens_saved": getattr(mod_cache, "tokens_saved", 0),
                    "modular_cache_mb": round(getattr(mod_cache, "bytes_used", 0) / (1024 * 1024), 2),
                    "sidecar_enabled": bool(sidecar is not None and getattr(sidecar, "enabled", False)),
                    "sidecar_slots": int(getattr(sidecar, "total_slots", 0)) if sidecar is not None else 0,
                    "sidecar_vram_mb": round(sidecar.vram_bytes() / (1024 * 1024), 3) if sidecar is not None else 0.0,
                    "reasoning_effort": os.environ.get("AGNOS_GLIMMER_EFFORT", "low").lower(),
                    "spec_mode": ("dflash2" if getattr(model_ref, "dflash2", None) is not None else ("ngram" if getattr(model_ref, "ngram_drafter", None) is not None else "off")),
                    "spec_k": int(getattr(model_ref, "spec_k", 0)),
                    "bf16_fast_gemv": os.environ.get("AGNOS_BF16_FAST_GEMV", "1") == "1",
                    "arch_family": arch_family,
                    "kernel_backend": kernel_backend,
                    "hardware_backend": hardware_backend,
                })
            elif self.path.startswith("/sidecar/"):
                if not check_sidecar_bearer_auth(self.headers.get("Authorization")):
                    self._send_json(403, {"ok": False, "error": "unauthorized"})
                    return
                if self.path == "/sidecar/stats":
                    if sidecar is None:
                        self._send_json(200, {"enabled": False, "attached": False})
                    else:
                        st_sc = sidecar.stats()
                        st_sc["attached"] = True
                        self._send_json(200, st_sc)
                else:
                    self._send_json(404, {"ok": False, "error": "unknown_sidecar_endpoint"})
            elif self.path == "/slots":
                self._send_json(200, scheduler.slots_payload())
            elif self.path == "/v1/models":
                aliases = [model_id]
                seen = []
                for mid in aliases:
                    if mid not in seen:
                        seen.append(mid)
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": mid,
                        "object": "model",
                        "owned_by": "agnos-mythic",
                        "context_length": 32768,
                        "max_slots": scheduler.max_slots,
                    } for mid in seen],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path.startswith("/sidecar/"):
                if not check_sidecar_bearer_auth(self.headers.get("Authorization")):
                    self._send_json(403, {"ok": False, "error": "unauthorized"})
                    return
                ct_raw = self.headers.get("Content-Type", "")
                ct_base = ct_raw.split(";", 1)[0].strip().lower()
                if ct_base != "application/json":
                    self._send_json(415, {"ok": False, "error": "content_type_must_be_application_json"})
                    return
                cl_raw = self.headers.get("Content-Length", "0")
                try:
                    ln = int(cl_raw)
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "invalid_content_length"})
                    return
                if ln < 0:
                    self._send_json(400, {"ok": False, "error": "invalid_content_length"})
                    return
                if ln > MAX_SIDECAR_BODY_BYTES:
                    self._send_json(413, {"ok": False, "error": "payload_too_large"})
                    return
                try:
                    raw_body = self.rfile.read(ln).decode("utf-8") if ln > 0 else "{}"
                    body = json.loads(raw_body)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"ok": False, "error": "json_body_must_be_object"})
                    return
                if sidecar is None or model_ref is None:
                    self._send_json(400, {"ok": False, "error": "sidecar_not_enabled"})
                    return
                lk = gpu_lock or threading.Lock()
                if self.path == "/sidecar/clear":
                    sidecar.clear(reset_baseline=bool(body.get("reset_baseline", False)))
                    if body.get("reset_telemetry", True):
                        sidecar.reset_telemetry()
                    self._send_json(200, {"ok": True, "stats": sidecar.stats()})
                    return
                if self.path == "/sidecar/reset_telemetry":
                    sidecar.reset_telemetry()
                    self._send_json(200, {"ok": True, "stats": sidecar.stats()})
                    return
                if self.path == "/sidecar/configure":
                    if "enabled" in body:
                        sidecar.set_enabled(bool(body["enabled"]))
                    if "tau_read" in body:
                        sidecar.set_tau_read(float(body["tau_read"]), body.get("layer_idx"))
                    if "tau_merge" in body:
                        sidecar.tau_merge = max(0.5, min(0.99, float(body["tau_merge"])))
                    if "gamma_max" in body:
                        sidecar.set_gamma_max(float(body["gamma_max"]))
                    self._send_json(200, {"ok": True, "stats": sidecar.stats()})
                    return
                if self.path == "/sidecar/save":
                    try:
                        target_path, safe_name = resolve_sidecar_state_path(body.get("filename", body.get("path")))
                    except ValueError:
                        self._send_json(400, {"ok": False, "error": "invalid_filename"})
                        return
                    try:
                        res_sv = sidecar.save(target_path)
                    except Exception:
                        self._send_json(500, {"ok": False, "error": "sidecar_save_failed"})
                        return
                    self._send_json(200, {
                        "ok": bool(res_sv.get("ok")),
                        "filename": safe_name,
                        "total_slots": res_sv.get("total_slots", 0),
                        "bytes": res_sv.get("bytes", 0),
                    })
                    return
                if self.path == "/sidecar/load":
                    try:
                        target_path, safe_name = resolve_sidecar_state_path(body.get("filename", body.get("path")))
                    except ValueError:
                        self._send_json(400, {"ok": False, "error": "invalid_filename"})
                        return
                    try:
                        res_ld = sidecar.load(target_path)
                    except Exception:
                        self._send_json(400, {"ok": False, "error": "sidecar_load_failed"})
                        return
                    if not res_ld.get("ok"):
                        reason = str(res_ld.get("reason", "load_failed")).split(":", 1)[0]
                        status_ld = 404 if reason == "FILE_NOT_FOUND" else 400
                        self._send_json(status_ld, {"ok": False, "filename": safe_name, "error": reason})
                        return
                    self._send_json(200, {
                        "ok": True,
                        "filename": safe_name,
                        "total_slots": res_ld.get("total_slots", 0),
                    })
                    return
                if self.path == "/sidecar/export_stc":
                    min_hits = int(body.get("min_hits", 2))
                    inc_vec = bool(body.get("include_vectors", False))
                    self._send_json(200, {"ok": True, "tuples": sidecar.export_stc_tuples(min_hits=min_hits, include_vectors=inc_vec)})
                    return
                if self.path == "/sidecar/decay_turn":
                    dec = sidecar.decay_turn(body.get("lambda_stp"))
                    self._send_json(200, {"ok": True, "decayed_slots": dec})
                    return
                if self.path == "/sidecar/set_baseline":
                    import torch
                    if "mu_by_layer" in body:
                        for lk_s, vec in body["mu_by_layer"].items():
                            sidecar.set_baseline(int(lk_s), torch.tensor(vec, dtype=torch.float32), count=int(body.get("count", 1)))
                        self._send_json(200, {"ok": True, "mode": "explicit", "stats": sidecar.stats()})
                        return
                    prompts_in = body.get("prompts") or []
                    if not prompts_in:
                        self._send_json(400, {"ok": False, "error": "need mu_by_layer or prompts"})
                        return
                    sums = {l: torch.zeros((sidecar.d,), dtype=torch.float32, device=model_ref.device) for l in sidecar.tap_layers}
                    cnts = {l: 0 for l in sidecar.tap_layers}
                    with lk:
                        for pr in prompts_in:
                            if isinstance(pr, dict) and "messages" in pr:
                                ids = encode_messages_fn(pr["messages"], []) if encode_messages_fn else encode_fn(str(pr["messages"]))
                            else:
                                ids = encode_fn(str(pr))
                            acts = model_ref.capture_post_mlp_activations(ids, apply_sidecar=False, include_last=False)
                            for l in sidecar.tap_layers:
                                ent = acts[str(l)]
                                sums[l].add_(ent["mean"] * ent["count"])
                                cnts[l] += ent["count"]
                    for l in sidecar.tap_layers:
                        if cnts[l] > 0:
                            sidecar.set_baseline(l, sums[l] / cnts[l], count=cnts[l])
                    self._send_json(200, {"ok": True, "mode": "prompts", "prompts_count": len(prompts_in), "tokens_per_layer": cnts[sidecar.tap_layers[0]], "stats": sidecar.stats()})
                    return
                if self.path == "/sidecar/capture_activations":
                    msgs_in = body.get("messages") or [{"role": "user", "content": str(body.get("text", ""))}]
                    resp_txt = body.get("response_text")
                    apply_sc = bool(body.get("apply_sidecar", False))
                    ids_p = encode_messages_fn(msgs_in, []) if encode_messages_fn else encode_fn(str(body.get("text", "")))
                    with lk:
                        acts_p = model_ref.capture_post_mlp_activations(ids_p, apply_sidecar=apply_sc, include_last=True)
                        acts_r = None
                        if isinstance(resp_txt, str) and resp_txt:
                            msgs_full = list(msgs_in) + [{"role": "assistant", "content": resp_txt}]
                            ids_f = encode_messages_fn(msgs_full, []) if encode_messages_fn else encode_fn(str(body.get("text", "")) + resp_txt)
                            p_end = min(len(ids_p), max(1, len(ids_f) - 1))
                            acts_r = model_ref.capture_post_mlp_activations(ids_f, mean_slice=(p_end, len(ids_f)), apply_sidecar=apply_sc, include_last=False)
                    # Optionally compute cosine similarity against loaded sidecar slots
                    cos_summary = {}
                    for l in sidecar.tap_layers:
                        li = sidecar.tap_to_idx[l]
                        mu_l = sidecar.mu[li]
                        pm = acts_p[str(l)]["mean"] - mu_l
                        pl = acts_p[str(l)]["last"] - mu_l
                        cs_mean = -1.0
                        cs_last = -1.0
                        if sidecar.slot_count[li] > 0:
                            mask_l = sidecar.slot_mask[li] > 0.5
                            K_l = sidecar.K[li, mask_l].float()
                            cs_mean = float((K_l @ (pm / pm.norm().clamp_min(1e-6))).max().item())
                            cs_last = float((K_l @ (pl / pl.norm().clamp_min(1e-6))).max().item())
                        cos_summary[str(l)] = {
                            "max_cos_prompt_mean": round(cs_mean, 5),
                            "max_cos_prompt_last": round(cs_last, 5),
                            "prompt_norm": round(float(acts_p[str(l)]["mean"].norm().item()), 3),
                        }
                    out_payload = {"ok": True, "prompt_tokens": len(ids_p), "cos_summary": cos_summary}
                    if body.get("return_vectors", False):
                        out_payload["prompt_mean"] = {k: v["mean"].cpu().tolist() for k, v in acts_p.items()}
                        out_payload["prompt_last"] = {k: v["last"].cpu().tolist() for k, v in acts_p.items()}
                        if acts_r is not None:
                            out_payload["response_mean"] = {k: v["mean"].cpu().tolist() for k, v in acts_r.items()}
                    self._send_json(200, out_payload)
                    return
                if self.path == "/sidecar/mount_slot":
                    receipt = body.get("receipt")
                    layer_idx = int(body.get("layer", sidecar.tap_layers[-1]))
                    k_m = body.get("k_m")
                    delta_m = body.get("delta_m")
                    if k_m is None or delta_m is None:
                        self._send_json(400, {"ok": False, "error": "missing k_m or delta_m"})
                        return
                    res_ms = sidecar.mount_slot(
                        layer_idx=layer_idx,
                        k_m=k_m,
                        delta_m=delta_m,
                        receipt=receipt,
                        slot_idx=int(body.get("slot_idx", 0)),
                        tag=str(body.get("tag", "")),
                        pinned=bool(body.get("pinned", False)),
                        delta_max=body.get("delta_max"),
                    )
                    status_code = 200 if res_ms.get("ok") else 403
                    self._send_json(status_code, {**res_ms, "stats": sidecar.stats()})
                    return
                if self.path == "/sidecar/write_ice":
                    receipt = body.get("receipt")
                    from agnos.fast_weight_sidecar import validate_proof_receipt
                    ok_r, reason_r, _sha_r = validate_proof_receipt(receipt)
                    if not ok_r:
                        sidecar.sidecar_rejected_writes += 1
                        self._send_json(403, {"ok": False, "reason": reason_r})
                        return
                    tag = str(body.get("tag", ""))
                    beta_w = float(body.get("beta", 0.8))
                    pinned = bool(body.get("pinned", False))
                    key_mode = str(body.get("key_mode", "prompt_mean"))
                    msgs_a = body.get("anchor_messages") or [{"role": "user", "content": str(body.get("anchor_text", ""))}]
                    ver_txt = str(body.get("verified_text", ""))
                    base_txt = body.get("base_text")
                    if not ver_txt:
                        self._send_json(400, {"ok": False, "error": "missing verified_text"})
                        return
                    ids_a = encode_messages_fn(msgs_a, []) if encode_messages_fn else encode_fn(str(body.get("anchor_text", "")))
                    msgs_v = list(msgs_a) + [{"role": "assistant", "content": ver_txt}]
                    ids_v = encode_messages_fn(msgs_v, []) if encode_messages_fn else encode_fn(ver_txt)
                    with lk:
                        acts_a = model_ref.capture_post_mlp_activations(ids_a, apply_sidecar=False, include_last=True)
                        p_end_v = min(len(ids_a), max(1, len(ids_v) - 1))
                        acts_v = model_ref.capture_post_mlp_activations(ids_v, mean_slice=(p_end_v, len(ids_v)), apply_sidecar=False, include_last=False)
                        acts_b = None
                        if isinstance(base_txt, str) and base_txt:
                            msgs_b = list(msgs_a) + [{"role": "assistant", "content": base_txt}]
                            ids_b = encode_messages_fn(msgs_b, []) if encode_messages_fn else encode_fn(base_txt)
                            p_end_b = min(len(ids_a), max(1, len(ids_b) - 1))
                            acts_b = model_ref.capture_post_mlp_activations(ids_b, mean_slice=(p_end_b, len(ids_b)), apply_sidecar=False, include_last=False)
                    write_results = {}
                    for l in sidecar.tap_layers:
                        li = sidecar.tap_to_idx[l]
                        h_anc = acts_a[str(l)]["last"] if key_mode == "prompt_last" else acts_a[str(l)]["mean"]
                        h_ver = acts_v[str(l)]["mean"]
                        h_bas = acts_b[str(l)]["mean"] if acts_b is not None else sidecar.mu[li]
                        write_results[str(l)] = sidecar.write_ice(
                            l, h_anc, h_ver, h_bas, receipt=receipt, beta=beta_w, pinned=pinned, tag=tag
                        )
                    self._send_json(200, {"ok": True, "tag": tag, "key_mode": key_mode, "writes": write_results, "stats": sidecar.stats()})
                    return
                self._send_json(404, {"ok": False, "error": "unknown_sidecar_endpoint"})
                return
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            cl_raw = self.headers.get("Content-Length", "0")
            try:
                ln = int(cl_raw)
            except ValueError:
                self._send_json(400, {"error": "invalid_content_length"})
                return
            if ln < 0:
                self._send_json(400, {"error": "invalid_content_length"})
                return
            if ln > MAX_SIDECAR_BODY_BYTES:
                self._send_json(413, {"error": "payload_too_large"})
                return
            try:
                body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "invalid_json"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "json_body_must_be_object"})
                return
            msgs = body.get("messages", [])
            tools = body.get("tools") or []
            parts = []
            if tools:
                tnames = []
                for t in tools:
                    fn = (t.get("function") or {}) if isinstance(t, dict) else {}
                    if fn.get("name"):
                        tnames.append({"name": fn["name"], "description": fn.get("description", ""), "parameters": fn.get("parameters", {})})
                parts.append(
                    "AVAILABLE TOOLS (to call a tool, respond ONLY with JSON: "
                    "{\"tool_calls\":[{\"name\":\"...\",\"arguments\":{...}}]}):\n"
                    + json.dumps(tnames, separators=(",", ":"))
                )
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", "user")).upper()
                c = m.get("content")
                if isinstance(c, list):
                    c = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict))
                if isinstance(c, str) and c:
                    parts.append(f"[{role}]\n{c}")
                if m.get("tool_calls"):
                    parts.append(f"[ASSISTANT_TOOL_CALLS]\n{json.dumps(m['tool_calls'])}")
            user_text = "\n\n".join(parts) or "Hello"
            max_tokens = max(1, min(2048, int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)))
            req_temp = float(body.get("temperature") or 0.0)
            req_top_p = float(body.get("top_p") if body.get("top_p") is not None else 1.0)
            req_seed = body.get("seed")
            req_seed = int(req_seed) if req_seed is not None else None
            tessera_compact_enabled = os.environ.get("AGNOS_ENABLE_TESSERA_COMPACT", "0") == "1"
            use_tessera, tess_meta = should_activate_tessera(user_text)
            tess_applied = False
            tess_saved_toks = 0
            msgs_eff = msgs
            if tessera_compact_enabled and use_tessera and isinstance(msgs, list) and msgs:
                msgs_eff = []
                for m_item in msgs:
                    if isinstance(m_item, dict) and isinstance(m_item.get("content"), str) and len(m_item["content"]) >= 1600:
                        comp_c, was_ap, _cm, sv_t = compact_for_tessera(m_item["content"])
                        if was_ap:
                            tess_applied = True
                            tess_saved_toks += sv_t
                            m_item = {**m_item, "content": comp_c}
                    msgs_eff.append(m_item)
            req_effort_raw = body.get("reasoning_effort")
            _eff_cand = req_effort_raw.strip().lower() if isinstance(req_effort_raw, str) else ""
            req_effort = _eff_cand if _eff_cand in ("low", "medium", "high", "xhigh") else None

            # Native image_url (data:image/...;base64,...) ingestion -> agnos/vision_glimmer.py
            _img_b64_payload = None
            _img_ext = ".png"
            _img_sentinel = "AGNOSIMGSLOTTOKEN99"
            _msgs_img = None
            if image_generate_fn is not None and isinstance(msgs, list):
                for _mi, _m in enumerate(msgs):
                    if not isinstance(_m, dict) or not isinstance(_m.get("content"), list):
                        continue
                    _new_c = []
                    _found_here = False
                    for _part in _m["content"]:
                        if isinstance(_part, dict) and _part.get("type") == "image_url" and _img_b64_payload is None:
                            _iu = _part.get("image_url")
                            _u = _iu.get("url", "") if isinstance(_iu, dict) else str(_iu or "")
                            if _u.startswith("data:image/") and ";base64," in _u:
                                _hdr, _b64 = _u.split(";base64,", 1)
                                _sub = _hdr.split("/", 1)[1].lower()
                                _img_ext = ".jpg" if _sub in ("jpeg", "jpg") else (".webp" if _sub == "webp" else ".png")
                                _img_b64_payload = _b64
                                _new_c.append({"type": "text", "text": f"\n{_img_sentinel}\n"})
                                _found_here = True
                                continue
                        _new_c.append(_part)
                    if _found_here:
                        _msgs_img = list(msgs)
                        _msgs_img[_mi] = {**_m, "content": _new_c}
                        break
            if _img_b64_payload is not None and _msgs_img is not None:
                import base64 as _b64mod, tempfile as _tf
                _tmp_path = None
                try:
                    _raw_img = _b64mod.b64decode(_img_b64_payload)
                    with _tf.NamedTemporaryFile(suffix=_img_ext, prefix="agnos_vis_", delete=False) as _fh:
                        _fh.write(_raw_img)
                        _tmp_path = _fh.name
                    _gen_ids, _tp_v, _tg_v, _vis_meta = image_generate_fn(
                        _msgs_img, tools, _img_sentinel, _tmp_path, max_tokens=max_tokens, reasoning_effort=req_effort
                    )
                    _raw_v = decode_fn(_gen_ids)
                    if postprocess_fn is not None:
                        _txt_v, _reas_v = postprocess_fn(_raw_v)
                    else:
                        _txt_v, _reas_v = _raw_v, ""
                    _msg_v = {"role": "assistant", "content": _txt_v}
                    if _reas_v:
                        _msg_v["reasoning_content"] = _reas_v
                    self._send_json(200, {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model_id,
                        "choices": [{"index": 0, "message": _msg_v, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": int(_vis_meta.get("prompt_tokens", 0)),
                            "completion_tokens": len(_gen_ids),
                            "total_tokens": int(_vis_meta.get("prompt_tokens", 0)) + len(_gen_ids),
                        },
                        "agnos_telemetry": {
                            "batch_size": 1,
                            "prefill_s": round(_tp_v, 4),
                            "decode_s": round(_tg_v, 4),
                            "decode_tok_s": round(len(_gen_ids) / max(_tg_v, 1e-6), 2),
                            "vision": _vis_meta.get("vision", {}),
                            "reasoning_effort": req_effort or os.environ.get("AGNOS_GLIMMER_EFFORT", "low").lower(),
                        },
                    })
                    return
                except Exception as _vexc:
                    self._send_json(500, {"error": f"vision_error: {type(_vexc).__name__}: {_vexc}"})
                    return
                finally:
                    if _tmp_path and os.path.exists(_tmp_path):
                        try:
                            os.unlink(_tmp_path)
                        except OSError:
                            pass
            if encode_messages_fn is not None:
                try:
                    enc = encode_messages_fn(msgs_eff, tools, reasoning_effort=req_effort)
                except TypeError:
                    enc = encode_messages_fn(msgs_eff, tools)
            else:
                if tess_applied:
                    user_text, _, _, _ = compact_for_tessera(user_text)
                enc = encode_fn(user_text)
            if len(enc) > max_prompt_tokens:
                head = min(2000, max_prompt_tokens // 3)
                enc = enc[:head] + enc[-(max_prompt_tokens - head):]
            ngram_hint = ngram_prompt_lookup_draft(enc, k=4, n_gram=3)

            sc_before = sidecar.stats() if sidecar is not None else None
            if max_seq_len is not None and len(enc) + max_tokens > max_seq_len:
                max_tokens = max(1, max_seq_len - len(enc))
            item = scheduler.submit(enc, max_tokens=max_tokens, temperature=req_temp, top_p=req_top_p, seed=req_seed)
            sc_after = sidecar.stats() if sidecar is not None else None
            if item.error:
                code = 503 if "slots_full" in item.error else 500
                self._send_json(code, {"error": item.error})
                return

            raw_text = decode_fn(item.result_tokens)
            reasoning_text = ""
            if postprocess_fn is not None:
                text, reasoning_text = postprocess_fn(raw_text)
            else:
                text = raw_text
            # Active River Flow exact-cycle loop guard (cuts repeating 2..8 token degenerate tails)
            chord_loop_cut = False
            guard_toks = list(item.result_tokens)
            for p_len in (2, 3, 4, 6, 8):
                if len(guard_toks) >= 4 * p_len and guard_toks[-p_len:] == guard_toks[-2*p_len:-p_len] == guard_toks[-3*p_len:-2*p_len] == guard_toks[-4*p_len:-3*p_len]:
                    # Trim redundant repeated tail cleanly, keeping 1 copy
                    guard_toks = guard_toks[: len(guard_toks) - 3 * p_len]
                    chord_loop_cut = True
                    text_trim = decode_fn(guard_toks)
                    if postprocess_fn is not None:
                        text, reasoning_text = postprocess_fn(text_trim)
                    else:
                        text = text_trim
                    break
            ng = len(item.result_tokens)
            msg_obj: dict[str, Any] = {"role": "assistant", "content": text}
            if reasoning_text:
                msg_obj["reasoning_content"] = reasoning_text
            fin_reason = "stop"
            if tools:
                s_i, e_i = text.find("{"), text.rfind("}")
                if s_i != -1 and e_i > s_i:
                    try:
                        parsed = json.loads(text[s_i : e_i + 1])
                        raw_tcs = parsed.get("tool_calls") if isinstance(parsed, dict) else None
                        if isinstance(raw_tcs, list) and raw_tcs:
                            fmt_tcs = []
                            for idx_tc, tc in enumerate(raw_tcs):
                                if isinstance(tc, dict) and tc.get("name"):
                                    args_v = tc.get("arguments", {})
                                    fmt_tcs.append({
                                        "id": f"call_{item.req_id}_{idx_tc}",
                                        "type": "function",
                                        "function": {
                                            "name": str(tc["name"]),
                                            "arguments": args_v if isinstance(args_v, str) else json.dumps(args_v),
                                        },
                                    })
                            if fmt_tcs:
                                msg_obj = {"role": "assistant", "content": None, "tool_calls": fmt_tcs}
                                fin_reason = "tool_calls"
                    except Exception:
                        pass
            self._send_json(200, {
                "id": f"chatcmpl-{item.req_id}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", model_id),
                "choices": [{
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": fin_reason,
                }],
                "usage": {
                    "prompt_tokens": len(enc),
                    "completion_tokens": ng,
                    "total_tokens": len(enc) + ng,
                },
                "agnos_telemetry": {
                    "batch_size": item.batch_size,
                    "prefill_s": round(item.prefill_s, 3),
                    "decode_tok_s": round((ng * item.batch_size) / max(item.decode_s, 1e-6), 2),
                    "tessera_compact_enabled": tessera_compact_enabled,
                    "tessera_recommended": use_tessera,
                    "tessera_applied": tess_applied,
                    "tessera_tokens_saved": tess_saved_toks,
                    "tessera_est_ratio": tess_meta.compression_ratio,
                    "ngram_draft_ready": len(ngram_hint),
                    "chords_loop_cut": bool(chord_loop_cut),
                    "chords_guard_active": True,
                    "layer_blocks": n_blocks,
                    "sidecar_enabled": bool(sc_after and sc_after.get("enabled")),
                    "sidecar_slots": int(sc_after["total_slots"]) if sc_after else 0,
                    "sidecar_reads_delta": int(sc_after["sidecar_reads"] - sc_before["sidecar_reads"]) if (sc_after and sc_before) else 0,
                    "sidecar_fires_delta": int(sc_after["sidecar_fires"] - sc_before["sidecar_fires"]) if (sc_after and sc_before) else 0,
                    "sidecar_prefill_fires_delta": int(sc_after["prefill_fires"] - sc_before["prefill_fires"]) if (sc_after and sc_before) else 0,
                    "sidecar_decode_fires_delta": int(sc_after["decode_fires"] - sc_before["decode_fires"]) if (sc_after and sc_before) else 0,
                    "sidecar_max_cos_seen": float(sc_after["max_cos_seen"]) if sc_after else -1.0,
                    "reasoning_effort": req_effort or os.environ.get("AGNOS_GLIMMER_EFFORT", "low").lower(),
                },
            })

        def log_message(self, fmt, *args):
            return

    return HighConcurrencyHTTPServer((host, port), Handler)


def create_server(
    model_dir: str,
    host: str,
    port: int,
    beta: float,
    use_graph: bool,
    cache_gb: float = 8.0,
    max_slots: int = 256,
    max_batch: int = 256,
    batch_window_ms: float = 15.0,
    cpu_embed: bool = False,
    gpu_layers: int = -1,
    arch: str = "auto",
    device: str = "auto",
):
    from agnos.backend import detect_backend, format_backend_banner
    from agnos.loader import inspect_model_dir, load_model
    from agnos.modular_cache import ModularStateCache

    hw_backend = detect_backend(device)
    resolved_device = hw_backend.torch_device

    pack_meta_path = os.path.join(model_dir, "PACK_DONE.json")
    pack_meta = {}
    if os.path.isfile(pack_meta_path):
        try:
            pack_meta = json.loads(open(pack_meta_path).read())
        except Exception:
            pack_meta = {}
    raw_cfg_meta = {}
    raw_cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(pack_meta_path) and os.path.isfile(raw_cfg_path):
        try:
            raw_cfg_meta = json.loads(open(raw_cfg_path).read())
        except Exception:
            raw_cfg_meta = {}

    inspected = None
    if os.path.isfile(pack_meta_path) or os.path.isfile(raw_cfg_path):
        try:
            inspected = inspect_model_dir(model_dir, arch_override=arch, device=device)
        except ValueError:
            inspected = None

    is_glimmer_q4 = "muse_glimmer" in str(pack_meta.get("model_type", ""))
    is_glimmer_bf16 = (not os.path.isfile(pack_meta_path)) and ("muse_glimmer" in str(raw_cfg_meta.get("model_type", "")))
    is_glimmer = is_glimmer_q4 or is_glimmer_bf16
    is_qwen4_q2 = os.path.isfile(pack_meta_path) and not is_glimmer_q4
    is_universal = (
        inspected is not None
        and not is_glimmer
        and not is_qwen4_q2
        and inspected["arch_family"] in ("universal_dense", "deepseek_moe")
    )
    encode_messages_fn = None
    postprocess_fn = None
    max_prompt_tokens = 12000
    _sidecar_ref = None
    _model_ref = None
    _gpu_lock = threading.Lock()
    _max_seq_len = None
    _image_generate_fn = None
    if is_glimmer:
        import re
        from datetime import datetime
        from tokenizers import Tokenizer
        from agnos.model_glimmer_q4 import AgnosGlimmerQ4

        tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        glimmer_max_seq = int(os.environ.get("AGNOS_MAX_SEQ_LEN", "4096"))
        _max_seq_len = glimmer_max_seq
        enable_witness = os.environ.get("AGNOS_ENABLE_WITNESS", "0") == "1"
        enable_sidecar = os.environ.get("AGNOS_ENABLE_SIDECAR", "0") == "1"
        _sc_tau_env = os.environ.get("AGNOS_SIDECAR_TAU_READ", "").strip()
        _sc_tau = float(_sc_tau_env) if _sc_tau_env else None
        _sc_gamma = float(os.environ.get("AGNOS_SIDECAR_GAMMA_MAX", "0.09"))
        model = AgnosGlimmerQ4(
            model_dir,
            device=resolved_device,
            cpu_embed=cpu_embed,
            max_batch_size=max_batch,
            max_seq_len=glimmer_max_seq,
            enable_witness=enable_witness,
            enable_sidecar=enable_sidecar,
            sidecar_tau_read=_sc_tau,
            sidecar_gamma_max=_sc_gamma,
            dtype_mode="bf16" if is_glimmer_bf16 else "q4",
        )
        _sidecar_ref = model.sidecar
        _model_ref = model
        _gpu_lock = threading.Lock()
        bos_id = int(getattr(model, "bos_token_id", 200000))
        eot_id = tok.token_to_id("<|eot|>")
        eos_id = int(eot_id if eot_id is not None else 200008)
        eos_alt_id = int(getattr(model, "eos_token_id", 200001))
        n_blocks = len(model.layers)
        mod_cache = ModularStateCache(max_bytes=int(cache_gb * (1024**3)))
        max_prompt_tokens = max(256, glimmer_max_seq - 1024)

        def _esc_glimmer(val: Any) -> str:
            return (
                str(val)
                .replace("<|", "< |")
                .replace("<image>", "< image>")
                .replace("<video>", "< video>")
            )

        def _msg_content_str(c: Any) -> str:
            if c is None:
                return ""
            if isinstance(c, str):
                return _esc_glimmer(c)
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
                    parts.append(_esc_glimmer(p.get("text", "")))
            return "".join(parts)

        _glimmer_effort_map = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
        _glimmer_effort = os.environ.get("AGNOS_GLIMMER_EFFORT", "low").lower()
        _glimmer_strength = _glimmer_effort_map.get(_glimmer_effort, 8)

        def encode_messages_fn(msgs: list, tools: list, reasoning_effort: Optional[str] = None) -> List[int]:
            _eff_key = reasoning_effort.strip().lower() if isinstance(reasoning_effort, str) and reasoning_effort.strip() else _glimmer_effort
            _eff_strength = _glimmer_effort_map.get(_eff_key, _glimmer_strength)
            # Exact Muse Glimmer 1.5 native Harmony template (chat_template.jinja), single BOS.
            instructions = None
            rest = []
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", "user"))
                if role == "system" and instructions is None and not rest:
                    instructions = _msg_content_str(m.get("content"))
                else:
                    rest.append(m)

            today = datetime.now().strftime("%Y-%m-%d")
            sys_parts = ["Cutoff date: 2026-02-28.", f"Current date: {today}."]
            if instructions:
                sys_parts.append(instructions)
            if tools:
                tnames = []
                for t in tools:
                    fn = (t.get("function") or {}) if isinstance(t, dict) else {}
                    if fn.get("name"):
                        tnames.append({
                            "name": fn["name"],
                            "description": fn.get("description", ""),
                            "parameters": fn.get("parameters", {}),
                        })
                sys_parts.append(
                    "AVAILABLE TOOLS (to call a tool, respond ONLY with JSON: "
                    '{"tool_calls":[{"name":"...","arguments":{...}}]}):\n'
                    + _esc_glimmer(json.dumps(tnames, separators=(",", ":")))
                )
            if not instructions or "reasoning strength:" not in instructions.lower():
                sys_parts.append(f"Reasoning strength: {_eff_strength}.")
            sys_parts.append(
                'Use the appropriate recipient for each message:\n\n'
                '- "self": private reasoning and tool planning.\n'
                '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n'
                '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n'
                '# Valid recipients: "self", "commentary", "user".'
            )

            chunks = ["<|start|>system<|message|>" + "\n\n".join(sys_parts) + "<|eot|>"]
            for idx_m, m in enumerate(rest):
                role = str(m.get("role", "user"))
                nxt_role = str(rest[idx_m + 1].get("role", "")) if idx_m + 1 < len(rest) else ""
                end_tok = "<|eom|>" if (nxt_role == role and role == "assistant") else "<|eot|>"
                if role in ("system", "developer", "user"):
                    chunks.append(f"<|start|>{role}<|message|>{_msg_content_str(m.get('content'))}<|eot|>")
                elif role == "tool":
                    tname = _esc_glimmer(m.get("name") or m.get("tool_call_id") or "tool").replace("\n", " ")
                    chunks.append(f'<|start|>tool {tname}<|message|><tool_output name="{tname}">\n{_msg_content_str(m.get("content"))}\n</tool_output><|eot|>')
                elif role == "assistant":
                    reasoning = m.get("reasoning_content") or m.get("reasoning")
                    if reasoning:
                        chunks.append(f"<|start|>assistant to=self<|message|>{_esc_glimmer(reasoning)}<|eom|>")
                    body = _msg_content_str(m.get("content"))
                    if m.get("tool_calls"):
                        if body:
                            chunks.append(f"<|start|>assistant to=commentary<|message|>{body}<|eom|>")
                        chunks.append(f"<|start|>assistant to=user<|message|>{_esc_glimmer(json.dumps(m['tool_calls']))}{end_tok}")
                    elif body or not reasoning:
                        recipient = _esc_glimmer(m.get("recipient") or "user").replace("\n", " ")
                        chunks.append(f"<|start|>assistant to={recipient}<|message|>{body}{end_tok}")
            chunks.append("<|start|>assistant")
            rendered = "".join(chunks)
            return [bos_id] + tok.encode(rendered, add_special_tokens=False).ids

        def encode_fn(text: str) -> List[int]:
            return encode_messages_fn([{"role": "user", "content": text}], [])

        def decode_fn(ids: List[int]) -> str:
            return tok.decode(ids, skip_special_tokens=False)

        def postprocess_fn(raw: str) -> Tuple[str, str]:
            # Stop strictly at <|eot|> / <|end_of_text|>
            for stop in ("<|eot|>", "<|end_of_text|>"):
                if stop in raw:
                    raw = raw.split(stop, 1)[0]
            reasoning_parts: List[str] = []
            user_parts: List[str] = []
            # Assistant prompt ends with '<|start|>assistant', so first segment starts with ' to=<rec><|message|>'
            normalized = raw
            if not normalized.lstrip().startswith("<|start|>assistant"):
                normalized = "<|start|>assistant" + normalized
            segments = re.split(r"<\|start\|>assistant\s+to=([^\s<]+)<\|message\|>", normalized)
            if len(segments) >= 3:
                for i in range(1, len(segments), 2):
                    rec = segments[i].strip()
                    body = segments[i + 1].replace("<|eom|>", "").strip()
                    if rec == "self":
                        if body:
                            reasoning_parts.append(body)
                    elif body:
                        user_parts.append(body)
            if user_parts:
                return "\n\n".join(user_parts), "\n\n".join(reasoning_parts)
            # Clean fallback if truncated before to=user or emitted directly without channel tags
            clean = raw
            for tag in ("<|start|>assistant", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>", "<|begin_of_text|>"):
                clean = clean.replace(tag, "")
            clean = re.sub(r"^\s*to=\S+\s*", "", clean).strip()
            if reasoning_parts and not clean:
                return "", "\n\n".join(reasoning_parts)
            return clean, "\n\n".join(reasoning_parts)

        def generate_batch_fn(prompts: List[List[int]], max_new: int, sampling_params: Optional[List[Tuple[float, float, Optional[int]]]] = None) -> Tuple[List[List[int]], float, float]:
            sc_active = (_sidecar_ref is not None and _sidecar_ref.has_slots)
            use_samp = bool(sampling_params) and any(t > 0.0 for t, _, _ in sampling_params)
            with _gpu_lock:
                if len(prompts) == 1 and not sc_active and not use_samp and os.environ.get("AGNOS_DISABLE_MODCACHE", "0") != "1":
                    gens, tp, tg, _ng, _ = model.generate_with_prefix_cache(
                        prompts[0], max_new=max_new, eos_id=eos_id, use_graph=use_graph, mod_cache=mod_cache, namespace="glimmer"
                    )
                elif use_samp:
                    gens, tp, tg, _ng, _ = model.generate(
                        prompts,
                        max_new=max_new,
                        eos_id=eos_id,
                        use_graph=use_graph,
                        witness=False,
                        temperatures=[t for t, _, _ in sampling_params],
                        top_ps=[p for _, p, _ in sampling_params],
                        seeds=[s for _, _, s in sampling_params],
                    )
                else:
                    gens, tp, tg, _ng, _ = model.generate(
                        prompts, max_new=max_new, eos_id=eos_id, use_graph=use_graph
                    )
            return gens, tp, tg

        def _image_generate_fn(msgs_img: list, tools_img: list, sentinel: str, image_path: str, max_tokens: int = 160, reasoning_effort: Optional[str] = None) -> Tuple[List[int], float, float, dict]:
            full_ids = encode_messages_fn(msgs_img, tools_img, reasoning_effort=reasoning_effort)
            sent_ids = tok.encode(sentinel, add_special_tokens=False).ids
            split_at = -1
            for _i in range(len(full_ids) - len(sent_ids) + 1):
                if full_ids[_i : _i + len(sent_ids)] == sent_ids:
                    split_at = _i
                    break
            if split_at >= 0:
                p_ids = full_ids[:split_at]
                s_ids = full_ids[split_at + len(sent_ids):]
            else:
                # Fallback: inject right before final assistant turn header
                p_ids = full_ids[:-2]
                s_ids = full_ids[-2:]
            with _gpu_lock:
                res_v, tp_v, tg_v, _ng_v, meta_v = model.generate_with_image(
                    p_ids, s_ids, image_path, max_new=max_tokens, eos_id=eos_id, use_graph=use_graph, witness=False
                )
            return res_v[0], tp_v, tg_v, meta_v

        model_id = "agnos-glimmer15-30b-bf16" if is_glimmer_bf16 else "agnos-glimmer15-30b-q4"
    elif is_qwen4_q2:
        from tokenizers import Tokenizer
        from agnos.model_qwen4_q2 import AgnosQwen4Q2

        tok_path = os.path.join(model_dir, "tokenizer-compat", "tokenizer.json")
        if not os.path.isfile(tok_path):
            tok_path = os.path.join(model_dir, "tokenizer.json")
        tok = Tokenizer.from_file(tok_path)
        model = AgnosQwen4Q2(model_dir, device=resolved_device, use_w8_dense=True, cpu_embed=cpu_embed, gpu_layers=gpu_layers)
        _model_ref = model
        eos_id = model.eos_id
        n_blocks = len(model.blocks)
        mod_cache = ModularStateCache(max_bytes=int(cache_gb * (1024**3)))

        def encode_fn(text: str) -> List[int]:
            wrapped = "<|im_start|>user" + chr(10) + text + "<|im_end|>" + chr(10) + "<|im_start|>assistant" + chr(10)
            return tok.encode(wrapped).ids

        def decode_fn(ids: List[int]) -> str:
            return tok.decode(ids)

        def generate_batch_fn(prompts: List[List[int]], max_new: int) -> Tuple[List[List[int]], float, float]:
            gens, tp, tg, _ng, _ = model.generate(
                prompts, max_new=max_new, eos_id=eos_id, coherent_beta=beta, use_graph=use_graph
            )
            return gens, tp, tg

        model_id = "agnos-qwen4-35b-q2"
    elif is_universal and inspected is not None:
        from tokenizers import Tokenizer

        tok_path = os.path.join(model_dir, "tokenizer.json")
        tok = Tokenizer.from_file(tok_path)
        univ_max_seq = int(os.environ.get("AGNOS_MAX_SEQ_LEN", "4096"))
        _max_seq_len = univ_max_seq
        model, info = load_model(
            model_dir,
            arch=arch,
            device=resolved_device,
            max_seq_len=univ_max_seq,
            max_batch_size=max_batch,
            print_banner=False,
        )
        _model_ref = model
        eos_id = int(getattr(model, "eos_token_id", getattr(model, "eos_id", 2)))
        n_blocks = len(getattr(model, "layers", getattr(model, "blocks", [])))
        mod_cache = ModularStateCache(max_bytes=int(cache_gb * (1024**3)))
        max_prompt_tokens = max(256, univ_max_seq - 512)

        def encode_fn(text: str) -> List[int]:
            return tok.encode(text).ids

        def decode_fn(ids: List[int]) -> str:
            return tok.decode(ids)

        def generate_batch_fn(
            prompts: List[List[int]],
            max_new: int,
            sampling_params: Optional[List[Tuple[float, float, Optional[int]]]] = None,
        ) -> Tuple[List[List[int]], float, float]:
            with _gpu_lock:
                if sampling_params and any(t > 0.0 for t, _, _ in sampling_params):
                    gens, tp, tg, _ng, _ = model.generate(
                        prompts,
                        max_new=max_new,
                        eos_id=eos_id,
                        use_graph=use_graph,
                        temperatures=[t for t, _, _ in sampling_params],
                        top_ps=[p for _, p, _ in sampling_params],
                        seeds=[s for _, _, s in sampling_params],
                    )
                else:
                    gens, tp, tg, _ng, _ = model.generate(
                        prompts,
                        max_new=max_new,
                        eos_id=eos_id,
                        use_graph=use_graph,
                    )
            return gens, tp, tg

        model_id = f"agnos-{info['model_type']}-{info['weight_precision']}"
    else:
        from mistral_common.protocol.instruct.messages import UserMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        try:
            from agnos.generate_nemochonk import AgnosNemoChonk95B, BlockState
        except ImportError as exc:
            raise RuntimeError(
                "Optional NemoChonk runner module (agnos.generate_nemochonk) is not bundled; "
                "pass a Muse-Glimmer-1.5-30B or Qwen4-35B-Q2 model directory."
            ) from exc

        tok = MistralTokenizer.from_file(os.path.join(model_dir, "tekken.json"))
        eos_id = tok.instruct_tokenizer.tokenizer.eos_id
        model = AgnosNemoChonk95B(model_dir, device=resolved_device)
        _model_ref = model
        n_blocks = len(model.blocks)
        mod_cache = ModularStateCache(max_bytes=int(cache_gb * (1024**3)))

        def encode_fn(text: str) -> List[int]:
            return tok.encode_chat_completion(ChatCompletionRequest(messages=[UserMessage(content=text)])).tokens

        decode_fn = tok.decode

        def generate_batch_fn(prompts: List[List[int]], max_new: int) -> Tuple[List[List[int]], float, float]:
            if len(prompts) == 1:
                probe_states = [BlockState() for _ in model.blocks]
                mod_cache.mount_into_states(prompts[0], probe_states, model.device, namespace="chat")
            gens, tp, tg, _ng, _ = model.generate(
                prompts, max_new=max_new, eos_id=eos_id, coherent_beta=beta, use_graph=use_graph
            )
            return gens, tp, tg

        model_id = "agnos-nemochonk-95b"

    sched = DynamicBatchScheduler(
        generate_batch_fn,
        max_slots=max_slots,
        max_batch=max_batch,
        batch_window_ms=batch_window_ms,
    )
    _srv = build_http_server(
        host=host,
        port=port,
        model_id=model_id,
        encode_fn=encode_fn,
        decode_fn=decode_fn,
        scheduler=sched,
        n_blocks=n_blocks,
        mod_cache=mod_cache,
        encode_messages_fn=encode_messages_fn,
        postprocess_fn=postprocess_fn,
        max_prompt_tokens=max_prompt_tokens,
        sidecar=_sidecar_ref,
        model_ref=_model_ref,
        gpu_lock=_gpu_lock,
        max_seq_len=_max_seq_len,
        image_generate_fn=_image_generate_fn,
        arch_family=inspected["arch_family"] if inspected is not None else None,
        kernel_backend=(
            getattr(_model_ref, "backend_name", None)
            or (inspected["kernel_backend"] if inspected is not None else None)
        ),
        hardware_backend=hw_backend.name,
    )
    print(
        format_backend_banner(
            hw_backend,
            getattr(_model_ref, "dtype", None),
            model_name=model_id,
        ),
        flush=True,
    )
    return _srv


def main():
    ap = argparse.ArgumentParser(description="Agnos Mythic Dynamic Continuous-Batching OpenAI-Compatible Native Safetensors Server")
    ap.add_argument("--model-dir", default=os.environ.get("AGNOS_MODEL_DIR", ""))
    ap.add_argument("--arch", default="auto", help="Model architecture override (default: auto from config.json)")
    ap.add_argument(
        "--device",
        choices=("auto", "cuda", "rocm", "mps", "cpu"),
        default=os.environ.get("AGNOS_DEVICE", "auto"),
        help="Compute hardware backend (default: auto)",
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--beta", type=float, default=0.25, help="Anchor-4 coherent routing beta (hard-capped <= 0.25)")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--cache-gb", type=float, default=8.0, help="ModularStateCache LRU budget in GiB")
    ap.add_argument("--max-slots", type=int, default=256, help="Total concurrent slots advertised on /slots")
    ap.add_argument("--max-batch", type=int, default=256, help="Max prompts fused per GPU wave")
    ap.add_argument("--batch-window-ms", type=float, default=40.0, help="Coalescing window in ms")
    ap.add_argument("--cpu-embed", action="store_true", help="Keep embed_tokens in pinned CPU RAM to save 1 GB VRAM")
    ap.add_argument("--gpu-layers", type=int, default=-1, help="MoE layers kept in VRAM (-1=all, overflow streams from pinned CPU RAM)")
    args = ap.parse_args()
    if not args.model_dir:
        ap.error("Specify --model-dir or set AGNOS_MODEL_DIR")
    srv = create_server(
        args.model_dir,
        args.host,
        args.port,
        min(0.25, max(0.0, args.beta)),
        not args.no_graph,
        args.cache_gb,
        max_slots=args.max_slots,
        max_batch=args.max_batch,
        batch_window_ms=args.batch_window_ms,
        cpu_embed=args.cpu_embed,
        gpu_layers=args.gpu_layers,
        arch=args.arch,
        device=args.device,
    )
    print(f"[AGNOS-SERVER] listening on http://{args.host}:{args.port} (max_slots={args.max_slots}, max_batch={args.max_batch})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
