"""agnos/fast_weight_sidecar.py — Phase 1.5 Post-MLP FastWeightSidecar with STC.

Implements activity-silent session fast weights strictly at the POST-MLP residual exit
(AFTER Phase 1 Witness computes rho_inject and Texture, so Ice rules written into the
sidecar NEVER trip false Translucency alarms).

Key properties:
  - Geometry: r=32 slots x K_tap=6 upper-middle layers [24, 28, 32, 36, 40, 44]
    (~5.03 MiB BF16 VRAM for K, D + 0.15 MiB FP32 layer centering vectors mu).
  - Read math: centered cosine similarity against unit-normalized stored slot keys
    with quadratic dead-zone gate at tau_read (calibrated from witness_calib_glimmer15.json
    d_eff, clamped in [0.45, 0.85]) and post-MLP norm clamp gamma_max=0.09 * ||h||_2
    for logit-softcap (20.0) stability. Zero host sync / HIPGraph-safe.
  - Write math (Synaptic Tagging & Capture — STC): gated by an external
    proof receipt (passed=True and valid 64-char hex sha256). Cryptographic
    verification requires configuring an external verifier's HMAC-SHA256 key
    via AGNOS_SIDECAR_HMAC_KEY; when unset, validation checks structural receipt
    fields only.
    Delta-rule reconsolidation merge when cos >= tau_merge (0.84) and per-slot
    norm cap ||delta_m||_2 <= delta_max.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

DEFAULT_TAP_LAYERS: Tuple[int, ...] = (24, 28, 32, 36, 40, 44)
DEFAULT_CALIB_PATH = Path(__file__).resolve().parent / "witness_calib_glimmer15.json"
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def sign_proof_receipt(receipt: Dict[str, Any], hmac_key: str) -> str:
    """Compute canonical HMAC-SHA256 hex digest over receipt fields (excluding signature keys)."""
    canonical_payload = {
        k: v for k, v in receipt.items() if k not in ("hmac_sha256", "signature")
    }
    canonical = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(hmac_key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()


def validate_proof_receipt(
    receipt: Optional[Dict[str, Any]],
    hmac_key: Optional[str] = None,
) -> Tuple[bool, str, str]:
    """Validate an external proof receipt.

    Returns (ok, reason, sha256_lower). Rejects any missing, failed, or non-sha256 receipt.
    When an HMAC key is supplied via ``hmac_key`` or ``AGNOS_SIDECAR_HMAC_KEY``, this
    function fails closed unless ``hmac_sha256`` (or ``signature``) matches the canonical
    HMAC-SHA256 digest of the receipt fields (excluding signature keys). When no key is
    configured, only structural fields are checked.
    """
    if not isinstance(receipt, dict):
        return False, "MISSING_RECEIPT", ""
    passed = receipt.get("passed")
    if passed is None:
        passed = receipt.get("pass")
    if passed is not True:
        return False, "RECEIPT_NOT_PASSED", ""
    sha = receipt.get("sha256") or receipt.get("stdout_sha256") or receipt.get("target_sha256") or ""
    if not isinstance(sha, str) or not _HEX64_RE.match(sha.strip()):
        return False, "INVALID_RECEIPT_SHA256", ""
    key = hmac_key if hmac_key is not None else os.environ.get("AGNOS_SIDECAR_HMAC_KEY", "")
    if key:
        sig = receipt.get("hmac_sha256")
        if sig is None:
            sig = receipt.get("signature")
        if not isinstance(sig, str) or not _HEX64_RE.match(sig.strip()):
            return False, "MISSING_OR_INVALID_RECEIPT_HMAC", ""
        expected = sign_proof_receipt(receipt, key)
        if not hmac.compare_digest(sig.strip().lower(), expected.lower()):
            return False, "INVALID_RECEIPT_HMAC", ""
    return True, "OK", sha.strip().lower()


def max_archive_cosine(k_m: Any, archive_keys: Sequence[Any]) -> float:
    """Maximum cosine similarity between candidate key k_m and existing archive keys."""
    if not archive_keys:
        return 0.0
    if isinstance(k_m, torch.Tensor):
        kv = k_m.detach().float().reshape(-1).cpu()
    else:
        kv = torch.tensor(list(k_m), dtype=torch.float32)
    kn = float(kv.norm().item())
    if kn <= 1e-8:
        return 0.0
    kv = kv / kn
    best = -1.0
    for ak in archive_keys:
        if isinstance(ak, torch.Tensor):
            av = ak.detach().float().reshape(-1).cpu()
        else:
            av = torch.tensor(list(ak), dtype=torch.float32)
        if av.numel() != kv.numel():
            continue
        an = float(av.norm().item())
        if an <= 1e-8:
            continue
        sim = float(torch.dot(kv, av / an).item())
        if sim > best:
            best = sim
    return round(best if best > -1.0 else 0.0, 6)


def evaluate_stc_promotion(
    slot: Dict[str, Any],
    witness_pass: bool,
    sleep_archive_keys: Sequence[Any],
    sibling_transfer_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Two-Lane STC promotion gate with FPS novelty priority (1.0 - max_cos).

    Lane 2 Boundary fast-track:
      hits == 1, base_pass_rate <= 0.25, max_cos < 0.65, sibling_transfer >= 1
      -> stiff_scale=0.25, nullspace_only=True, archive_golden=True
    Lane 1 Routine:
      hits >= 2, max_cos < 0.84
      -> stiff_scale=1.0, nullspace_only=False, archive_golden=False
    """
    if not witness_pass:
        return {
            "promote": False,
            "lane": None,
            "reason": "WITNESS_FAIL",
            "max_cos": None,
            "fps_priority": 0.0,
        }

    k_vec = slot.get("k_m")
    if k_vec is None:
        k_vec = slot.get("k")
    if "max_cos" in slot and slot["max_cos"] is not None:
        max_cos = float(slot["max_cos"])
    elif k_vec is not None:
        max_cos = max_archive_cosine(k_vec, sleep_archive_keys)
    else:
        max_cos = 0.0
    fps_priority = round(1.0 - max_cos, 6)

    hits = int(slot.get("hits", 0))
    base_pass_rate = float(slot.get("base_pass_rate", 1.0))

    # Lane 2: Boundary fast-track
    if hits == 1 and base_pass_rate <= 0.25 and max_cos < 0.65:
        sib_passes = int(sibling_transfer_fn(slot)) if sibling_transfer_fn is not None else 0
        if sib_passes >= 1:
            return {
                "promote": True,
                "lane": 2,
                "lane_name": "boundary_fast_track",
                "reason": "OK_LANE2",
                "stiff_scale": 0.25,
                "nullspace_only": True,
                "archive_golden": True,
                "max_cos": max_cos,
                "fps_priority": fps_priority,
                "sibling_passes": sib_passes,
            }
        return {
            "promote": False,
            "lane": 2,
            "lane_name": "boundary_fast_track",
            "reason": "SIBLING_TRANSFER_ZERO",
            "max_cos": max_cos,
            "fps_priority": fps_priority,
            "sibling_passes": sib_passes,
        }

    # Lane 1: Routine
    if hits >= 2:
        if max_cos >= 0.84:
            return {
                "promote": False,
                "lane": 1,
                "lane_name": "routine",
                "reason": "DUPLICATE_MAX_COS",
                "max_cos": max_cos,
                "fps_priority": fps_priority,
            }
        return {
            "promote": True,
            "lane": 1,
            "lane_name": "routine",
            "reason": "OK_LANE1",
            "stiff_scale": 1.0,
            "nullspace_only": False,
            "archive_golden": False,
            "max_cos": max_cos,
            "fps_priority": fps_priority,
        }

    return {
        "promote": False,
        "lane": None,
        "reason": "NOT_ELIGIBLE",
        "max_cos": max_cos,
        "fps_priority": fps_priority,
    }


def select_sleep_batch(candidates: Sequence[Dict[str, Any]], max_batch: int) -> List[Dict[str, Any]]:
    """Select sleep batch enforcing >=60% Lane 2 Boundary fast-track and <=40% Lane 1 Routine,
    prioritized by fps_priority = 1.0 - max_cos descending.
    """
    cap = max(0, int(max_batch))
    if cap == 0:
        return []
    lane2 = sorted(
        [c for c in candidates if int(c.get("lane", 0)) == 2 and c.get("promote", True)],
        key=lambda x: float(x.get("fps_priority", 0.0)),
        reverse=True,
    )
    lane1 = sorted(
        [c for c in candidates if int(c.get("lane", 0)) == 1 and c.get("promote", True)],
        key=lambda x: float(x.get("fps_priority", 0.0)),
        reverse=True,
    )
    max_lane1 = int(math.floor(0.40 * cap))
    target_lane2 = cap - max_lane1  # >= ceil(0.60 * cap)
    picked = list(lane2[:target_lane2])
    picked.extend(lane1[:max_lane1])
    if len(picked) < cap and len(lane2) > target_lane2:
        picked.extend(lane2[target_lane2 : target_lane2 + (cap - len(picked))])
    picked.sort(key=lambda x: float(x.get("fps_priority", 0.0)), reverse=True)
    return picked


def calibrate_tau_from_file(
    calib_path: Optional[str | Path],
    tap_layers: Sequence[int],
    tau_min: float = 0.45,
    tau_max: float = 0.85,
) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float]]:
    """Derive initial tau_read, d_eff, and h_norm_mean per tap layer from witness_calib_glimmer15.json.

    Uses the spherical cap bound P(cos > tau) ~ exp(-d_eff * tau^2 / 2) for target tail ~1e-3,
    clamped strictly within [tau_min, tau_max] = [0.45, 0.85]. Low d_eff (anisotropic layers)
    naturally pushes tau_read toward the upper end of the band; runtime calibration on disjoint
    prompts further locks 0% false fires.
    """
    p = Path(calib_path) if calib_path else DEFAULT_CALIB_PATH
    taus: Dict[int, float] = {int(l): max(tau_min, min(tau_max, 0.72)) for l in tap_layers}
    deffs: Dict[int, float] = {int(l): 4.0 for l in tap_layers}
    hnorms: Dict[int, float] = {int(l): 320.0 for l in tap_layers}
    if not p.is_file():
        return taus, deffs, hnorms
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        layer_map = {int(entry["layer"]): entry for entry in data.get("layers", []) if "layer" in entry}
        for l in tap_layers:
            li = int(l)
            entry = layer_map.get(li)
            if not entry:
                continue
            d_eff = float(entry.get("d_eff_l", 4.0))
            hn = float(entry.get("h_norm_mean", 320.0))
            deffs[li] = d_eff
            hnorms[li] = hn
            # Heuristic calibrated from effective dimension, strictly clamped in [0.45, 0.85]
            raw_tau = math.sqrt(max(0.0, 2.0 * math.log(10.0) / max(d_eff, 1.0)))
            # In highly anisotropic layers (d_eff 3..5), clamp keeps tau_read in [0.45, 0.85]
            taus[li] = round(max(tau_min, min(tau_max, raw_tau)), 4)
    except Exception:
        pass
    return taus, deffs, hnorms


class FastWeightSidecar:
    """HIPGraph-safe, proof-gated POST-MLP fast-weight sidecar (Phase 1.5)."""

    def __init__(
        self,
        hidden_size: int = 6656,
        r: int = 32,
        tap_layers: Sequence[int] = DEFAULT_TAP_LAYERS,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        tau_read: Optional[float] = None,
        tau_merge: float = 0.84,
        gamma_max: float = 0.09,
        lambda_stp: float = 0.90,
        calib_path: Optional[str | Path] = None,
        enabled: bool = True,
    ):
        self.d = int(hidden_size)
        self.r = int(r)
        self.tap_layers: Tuple[int, ...] = tuple(sorted(int(x) for x in tap_layers))
        self.tap_to_idx: Dict[int, int] = {l: idx for idx, l in enumerate(self.tap_layers)}
        self.k_tap = len(self.tap_layers)
        self.dtype = dtype
        self.device = torch.device(device)
        self.enabled = bool(enabled)
        self.tau_merge = float(tau_merge)
        self.gamma_max = float(gamma_max)
        self.lambda_stp = float(lambda_stp)
        self.calib_path = str(calib_path or DEFAULT_CALIB_PATH)
        self.version = 0

        calib_taus, calib_deffs, calib_hnorms = calibrate_tau_from_file(self.calib_path, self.tap_layers)
        self.d_eff_by_layer: Dict[int, float] = calib_deffs
        self.h_norm_mean_by_layer: Dict[int, float] = calib_hnorms
        self.delta_max_by_layer: Dict[int, float] = {
            l: round(self.gamma_max * calib_hnorms[l], 4) for l in self.tap_layers
        }
        if tau_read is not None:
            tr = max(0.45, min(0.85, float(tau_read)))
            self.tau_read_by_layer: Dict[int, float] = {l: tr for l in self.tap_layers}
        else:
            self.tau_read_by_layer = dict(calib_taus)

        # Static GPU buffers (mutated strictly in-place so captured HIPGraphs stay valid!)
        self.K = torch.zeros((self.k_tap, self.r, self.d), dtype=self.dtype, device=self.device)
        self.D = torch.zeros((self.k_tap, self.r, self.d), dtype=self.dtype, device=self.device)
        self.mu = torch.zeros((self.k_tap, self.d), dtype=torch.float32, device=self.device)
        self.mu_count = [0] * self.k_tap
        self.slot_mask = torch.zeros((self.k_tap, self.r), dtype=torch.float32, device=self.device)
        self.pinned = torch.zeros((self.k_tap, self.r), dtype=torch.bool, device=self.device)
        self.tau_read_t = torch.tensor(
            [self.tau_read_by_layer[l] for l in self.tap_layers], dtype=torch.float32, device=self.device
        )
        self.gamma_max_t = torch.tensor(self.gamma_max, dtype=torch.float32, device=self.device)
        self._neg_one = torch.tensor(-1.0, dtype=torch.float32, device=self.device)
        self._zero_f = torch.tensor(0.0, dtype=torch.float32, device=self.device)

        # GPU-resident telemetry counters (ZERO host sync during decode!)
        self._reads_t = torch.zeros((self.k_tap,), dtype=torch.int64, device=self.device)
        self._fires_t = torch.zeros((self.k_tap,), dtype=torch.int64, device=self.device)
        self._prefill_reads_t = torch.zeros((self.k_tap,), dtype=torch.int64, device=self.device)
        self._prefill_fires_t = torch.zeros((self.k_tap,), dtype=torch.int64, device=self.device)
        self._decode_reads_t = torch.zeros((self.k_tap,), dtype=torch.int64, device=self.device)
        self._decode_fires_t = torch.zeros((self.k_tap,), dtype=torch.int64, device=self.device)
        self._hits_t = torch.zeros((self.k_tap, self.r), dtype=torch.int64, device=self.device)
        self._max_cos_t = torch.full((self.k_tap,), -1.0, dtype=torch.float32, device=self.device)
        self._sum_delta_norm_t = torch.zeros((self.k_tap,), dtype=torch.float32, device=self.device)

        # Host-side write accounting & provenance metadata
        self.slot_count: List[int] = [0] * self.k_tap
        self.slot_meta: List[List[Optional[Dict[str, Any]]]] = [
            [None for _ in range(self.r)] for _ in range(self.k_tap)
        ]
        self.sidecar_writes: int = 0
        self.sidecar_merges: int = 0
        self.sidecar_rejected_writes: int = 0

    @property
    def total_slots(self) -> int:
        return sum(self.slot_count)

    @property
    def has_slots(self) -> bool:
        return self.total_slots > 0

    def vram_bytes(self) -> int:
        tensors = (
            self.K, self.D, self.mu, self.slot_mask, self.pinned,
            self.tau_read_t, self.gamma_max_t, self._neg_one, self._zero_f,
            self._reads_t, self._fires_t, self._prefill_reads_t, self._prefill_fires_t,
            self._decode_reads_t, self._decode_fires_t, self._hits_t,
            self._max_cos_t, self._sum_delta_norm_t,
        )
        return sum(t.numel() * t.element_size() for t in tensors)

    def reset_telemetry(self) -> None:
        self._reads_t.zero_()
        self._fires_t.zero_()
        self._prefill_reads_t.zero_()
        self._prefill_fires_t.zero_()
        self._decode_reads_t.zero_()
        self._decode_fires_t.zero_()
        self._hits_t.zero_()
        self._max_cos_t.fill_(-1.0)
        self._sum_delta_norm_t.zero_()

    def clear(self, reset_baseline: bool = False) -> None:
        """Clear all stored fast-weight slots in-place (preserving buffer addresses)."""
        self.K.zero_()
        self.D.zero_()
        self.slot_mask.zero_()
        self.pinned.zero_()
        self.slot_count = [0] * self.k_tap
        self.slot_meta = [[None for _ in range(self.r)] for _ in range(self.k_tap)]
        if reset_baseline:
            self.mu.zero_()
            self.mu_count = [0] * self.k_tap
        self.version += 1

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self.version += 1

    def set_tau_read(self, tau_read: float, layer_idx: Optional[int] = None) -> None:
        tr = max(0.45, min(0.85, float(tau_read)))
        if layer_idx is not None:
            li = self.tap_to_idx[int(layer_idx)]
            self.tau_read_by_layer[int(layer_idx)] = tr
            self.tau_read_t[li].fill_(tr)
        else:
            for l in self.tap_layers:
                self.tau_read_by_layer[l] = tr
            self.tau_read_t.fill_(tr)
        self.version += 1

    def set_gamma_max(self, gamma_max: float) -> None:
        gm = max(0.01, min(0.25, float(gamma_max)))
        self.gamma_max = gm
        self.gamma_max_t.fill_(gm)
        for l in self.tap_layers:
            self.delta_max_by_layer[l] = round(gm * self.h_norm_mean_by_layer[l], 4)
        self.version += 1

    def set_baseline(self, layer_idx: int, mu_vec: torch.Tensor, count: int = 1) -> None:
        """Set per-layer activation centering vector mu_h (in-place)."""
        li = self.tap_to_idx.get(int(layer_idx))
        if li is None:
            return
        mv = mu_vec.to(device=self.device, dtype=torch.float32).view(self.d)
        self.mu[li].copy_(mv)
        self.mu_count[li] = max(1, int(count))

    def read(self, layer_idx: int, h: torch.Tensor, is_prefill: bool = False) -> torch.Tensor:
        """HIPGraph-safe POST-MLP residual sidecar read (zero CPU sync, zero branching on tensors).

        When max_m cos_centered(h, K_m) <= tau_read, the quadratic dead-zone gate is EXACTLY 0,
        so unrelated tokens receive zero perturbation.
        """
        if not self.enabled:
            return h
        li = self.tap_to_idx.get(int(layer_idx))
        if li is None:
            return h

        xf = h.float()
        mu = self.mu[li]
        hc = xf - mu
        hc_norm = hc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_hat = hc / hc_norm

        mask = self.slot_mask[li]  # [r]
        s = torch.matmul(q_hat, self.K[li].float().t())  # [..., r]
        s_masked = torch.where(mask > 0.5, s, self._neg_one)

        tau = self.tau_read_t[li]
        inv_span = (1.0 - tau).clamp_min(1e-4)
        g = ((s_masked - tau).clamp_min(0.0) / inv_span).pow(2) * mask

        u = torch.matmul(g, self.D[li].float())
        h_norm = xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        u_norm = u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = (self.gamma_max_t * h_norm / u_norm).clamp_max(1.0)
        u_clamped = u * scale

        # In-place GPU counter updates (strictly HIPGraph-safe)
        flat_s = s_masked.reshape(-1, self.r)
        flat_g = g.reshape(-1, self.r)
        flat_uc = u_clamped.reshape(-1, self.d)
        n_tok = flat_g.shape[0]
        fired_tok = flat_g.max(dim=-1).values > 0.0
        n_fired = fired_tok.to(torch.int64).sum()
        self._reads_t[li].add_(n_tok)
        self._fires_t[li].add_(n_fired)
        if is_prefill:
            self._prefill_reads_t[li].add_(n_tok)
            self._prefill_fires_t[li].add_(n_fired)
        else:
            self._decode_reads_t[li].add_(n_tok)
            self._decode_fires_t[li].add_(n_fired)
        self._hits_t[li].add_((flat_g > 0.01).to(torch.int64).sum(dim=0))
        self._max_cos_t[li].copy_(torch.maximum(self._max_cos_t[li], flat_s.max()))
        delta_norms = flat_uc.norm(dim=-1)
        self._sum_delta_norm_t[li].add_(torch.where(fired_tok, delta_norms, self._zero_f).sum())

        return (xf + u_clamped).to(h.dtype)

    def _evict_slot(self, li: int) -> int:
        hits = self._hits_t[li].tolist()
        pinned = self.pinned[li].tolist()
        best_idx = 0
        best_hits = 1 << 62
        for m in range(self.r):
            if not pinned[m] and hits[m] < best_hits:
                best_hits = hits[m]
                best_idx = m
        if pinned[best_idx]:
            best_idx = int(torch.argmin(self._hits_t[li]).item())
        return best_idx

    @torch.inference_mode()
    def write_ice(
        self,
        layer_idx: int,
        h_anchor: torch.Tensor,
        h_verified: torch.Tensor,
        h_base: torch.Tensor,
        receipt: Optional[Dict[str, Any]],
        beta: float = 0.8,
        pinned: bool = False,
        tag: str = "",
        delta_max: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Synaptic Tagging & Capture (STC) write, strictly gated by external proof receipt."""
        ok, reason, sha = validate_proof_receipt(receipt)
        if not ok:
            self.sidecar_rejected_writes += 1
            return {"ok": False, "reason": reason, "layer": int(layer_idx)}

        li = self.tap_to_idx.get(int(layer_idx))
        if li is None:
            return {"ok": False, "reason": f"LAYER_NOT_TAPPED:{layer_idx}", "layer": int(layer_idx)}

        mu = self.mu[li]
        k_raw = h_anchor.to(device=self.device, dtype=torch.float32).view(self.d) - mu
        k_norm = k_raw.norm().clamp_min(1e-6)
        k_star = k_raw / k_norm

        hv = h_verified.to(device=self.device, dtype=torch.float32).view(self.d)
        hb = h_base.to(device=self.device, dtype=torch.float32).view(self.d)
        v_star = hv - hb

        mask = self.slot_mask[li]
        cnt = self.slot_count[li]
        tau = float(self.tau_read_t[li].item())
        inv_span = max(1e-4, 1.0 - tau)
        if cnt > 0:
            s_k = torch.matmul(self.K[li].float(), k_star)
            g_k = ((s_k - tau).clamp_min(0.0) / inv_span).pow(2) * mask
            pred = torch.matmul(g_k, self.D[li].float())
        else:
            s_k = torch.full((self.r,), -1.0, device=self.device, dtype=torch.float32)
            pred = torch.zeros((self.d,), device=self.device, dtype=torch.float32)

        err = v_star - pred
        d_cap = float(delta_max if delta_max is not None else self.delta_max_by_layer[int(layer_idx)])

        merged = False
        slot = -1
        best_sim = -1.0
        if cnt > 0:
            s_valid = torch.where(mask > 0.5, s_k, self._neg_one)
            idx = int(torch.argmax(s_valid).item())
            best_sim = float(s_valid[idx].item())
            if best_sim >= self.tau_merge:
                slot = idx
                merged = True

        if merged:
            d_new = self.D[li, slot].float() + float(beta) * err
            dn = d_new.norm().clamp_min(1e-6)
            if float(dn.item()) > d_cap:
                d_new = d_new * (d_cap / dn)
            self.D[li, slot].copy_(d_new.to(self.dtype))
            if pinned:
                self.pinned[li, slot].fill_(True)
            self.sidecar_merges += 1
        else:
            if cnt < self.r:
                # Find first inactive slot
                m_list = mask.tolist()
                slot = next(i for i, v in enumerate(m_list) if v < 0.5)
                self.slot_count[li] += 1
            else:
                slot = self._evict_slot(li)
            d_new = float(beta) * err
            dn = d_new.norm().clamp_min(1e-6)
            if float(dn.item()) > d_cap:
                d_new = d_new * (d_cap / dn)
            self.K[li, slot].copy_(k_star.to(self.dtype))
            self.D[li, slot].copy_(d_new.to(self.dtype))
            self.slot_mask[li, slot].fill_(1.0)
            self.pinned[li, slot].fill_(bool(pinned))
            self._hits_t[li, slot].zero_()

        final_d_norm = float(self.D[li, slot].float().norm().item())
        self.slot_meta[li][slot] = {
            "layer": int(layer_idx),
            "slot": slot,
            "tag": str(tag),
            "receipt_sha256": sha,
            "receipt_passed": True,
            "merged": merged,
            "pinned": bool(pinned or (self.slot_meta[li][slot] or {}).get("pinned", False)),
            "delta_norm": round(final_d_norm, 5),
            "delta_cap": round(d_cap, 5),
            "raw_v_norm": round(float(v_star.norm().item()), 5),
            "merge_sim": round(best_sim, 5) if cnt > 0 else None,
            "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }
        self.sidecar_writes += 1
        self.version += 1
        return {
            "ok": True,
            "layer": int(layer_idx),
            "slot": slot,
            "merged": merged,
            "receipt_sha256": sha,
            "delta_norm": round(final_d_norm, 5),
            "delta_cap": round(d_cap, 5),
            "raw_v_norm": round(float(v_star.norm().item()), 5),
        }

    @torch.inference_mode()
    def mount_slot(
        self,
        layer_idx: int,
        k_m: torch.Tensor | Sequence[float],
        delta_m: torch.Tensor | Sequence[float],
        receipt: Optional[Dict[str, Any]],
        slot_idx: int = 0,
        tag: str = "",
        pinned: bool = False,
        delta_max: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Mount a single proof-gated (k_m, delta_m, layer) tuple directly into a slot."""
        ok, reason, sha = validate_proof_receipt(receipt)
        if not ok:
            self.sidecar_rejected_writes += 1
            return {"ok": False, "reason": reason, "layer": int(layer_idx)}
        li = self.tap_to_idx.get(int(layer_idx))
        if li is None:
            return {"ok": False, "reason": f"LAYER_NOT_TAPPED:{layer_idx}", "layer": int(layer_idx)}
        slot = max(0, min(self.r - 1, int(slot_idx)))
        kv = torch.as_tensor(k_m, dtype=torch.float32, device=self.device).reshape(self.d)
        dv = torch.as_tensor(delta_m, dtype=torch.float32, device=self.device).reshape(self.d)
        kn = kv.norm().clamp_min(1e-6)
        k_unit = kv / kn
        d_cap = float(delta_max if delta_max is not None else self.delta_max_by_layer[int(layer_idx)])
        dn = dv.norm().clamp_min(1e-6)
        if float(dn.item()) > d_cap:
            dv = dv * (d_cap / dn)
        was_active = float(self.slot_mask[li, slot].item()) > 0.5
        self.K[li, slot].copy_(k_unit.to(self.dtype))
        self.D[li, slot].copy_(dv.to(self.dtype))
        self.slot_mask[li, slot].fill_(1.0)
        self.pinned[li, slot].fill_(bool(pinned))
        self._hits_t[li, slot].zero_()
        if not was_active:
            self.slot_count[li] += 1
        final_dn = float(self.D[li, slot].float().norm().item())
        self.slot_meta[li][slot] = {
            "layer": int(layer_idx),
            "slot": slot,
            "tag": str(tag),
            "receipt_sha256": sha,
            "receipt_passed": True,
            "merged": False,
            "pinned": bool(pinned),
            "delta_norm": round(final_dn, 5),
            "delta_cap": round(d_cap, 5),
            "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }
        self.sidecar_writes += 1
        self.version += 1
        return {
            "ok": True,
            "layer": int(layer_idx),
            "slot": slot,
            "receipt_sha256": sha,
            "delta_norm": round(final_dn, 5),
            "delta_cap": round(d_cap, 5),
        }

    def decay_turn(self, lambda_stp: Optional[float] = None) -> int:
        """Damp unpinned slots by lambda_stp (default 0.90)."""
        lam = float(self.lambda_stp if lambda_stp is None else lambda_stp)
        decayed = 0
        for li in range(self.k_tap):
            unpinned_active = (self.slot_mask[li] > 0.5) & (~self.pinned[li])
            if bool(unpinned_active.any().item()):
                self.D[li, unpinned_active].mul_(lam)
                decayed += int(unpinned_active.sum().item())
        self.version += 1
        return decayed

    def export_stc_tuples(self, min_hits: int = 2, include_vectors: bool = False) -> List[Dict[str, Any]]:
        """Export verified STC capture tuples (proof-backed and hits >= min_hits)."""
        out: List[Dict[str, Any]] = []
        hits_all = self._hits_t.cpu().tolist()
        for li, lyr in enumerate(self.tap_layers):
            mask_l = self.slot_mask[li].cpu().tolist()
            for slot in range(self.r):
                if mask_l[slot] < 0.5:
                    continue
                meta = self.slot_meta[li][slot]
                if not meta or not meta.get("receipt_passed"):
                    continue
                if hits_all[li][slot] < min_hits:
                    continue
                item = dict(meta)
                item["hits"] = hits_all[li][slot]
                if include_vectors:
                    item["k"] = self.K[li, slot].float().cpu().tolist()
                    item["delta"] = self.D[li, slot].float().cpu().tolist()
                out.append(item)
        return out

    def stats(self) -> Dict[str, Any]:
        reads = self._reads_t.cpu().tolist()
        fires = self._fires_t.cpu().tolist()
        p_reads = self._prefill_reads_t.cpu().tolist()
        p_fires = self._prefill_fires_t.cpu().tolist()
        d_reads = self._decode_reads_t.cpu().tolist()
        d_fires = self._decode_fires_t.cpu().tolist()
        max_cos = self._max_cos_t.cpu().tolist()
        sum_dn = self._sum_delta_norm_t.cpu().tolist()
        hits_all = self._hits_t.cpu().tolist()
        total_reads = sum(reads)
        total_fires = sum(fires)
        total_sum_dn = sum(sum_dn)
        overall_max_cos = max(max_cos) if max_cos else -1.0
        by_layer = {}
        for li, lyr in enumerate(self.tap_layers):
            lr, lf = reads[li], fires[li]
            by_layer[str(lyr)] = {
                "slots": self.slot_count[li],
                "d_eff": round(self.d_eff_by_layer[lyr], 3),
                "tau_read": round(float(self.tau_read_t[li].item()), 4),
                "delta_cap": round(self.delta_max_by_layer[lyr], 4),
                "mu_calibrated": self.mu_count[li] > 0,
                "reads": lr,
                "fires": lf,
                "prefill_reads": p_reads[li],
                "prefill_fires": p_fires[li],
                "decode_reads": d_reads[li],
                "decode_fires": d_fires[li],
                "max_cos_seen": round(max_cos[li], 5),
                "mean_delta_norm": round(sum_dn[li] / lf, 5) if lf > 0 else 0.0,
                "slot_hits": [hits_all[li][m] for m in range(self.r) if self.slot_meta[li][m] is not None],
            }
        return {
            "enabled": self.enabled,
            "version": self.version,
            "hidden_size": self.d,
            "r": self.r,
            "k_tap": self.k_tap,
            "tap_layers": list(self.tap_layers),
            "total_slots": self.total_slots,
            "tau_merge": self.tau_merge,
            "gamma_max": self.gamma_max,
            "lambda_stp": self.lambda_stp,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / (1024 * 1024), 3),
            "sidecar_reads": total_reads,
            "sidecar_fires": total_fires,
            "fire_rate_pct": round(100.0 * total_fires / max(1, total_reads), 4),
            "prefill_reads": sum(p_reads),
            "prefill_fires": sum(p_fires),
            "decode_reads": sum(d_reads),
            "decode_fires": sum(d_fires),
            "sidecar_writes": self.sidecar_writes,
            "sidecar_merges": self.sidecar_merges,
            "sidecar_rejected_writes": self.sidecar_rejected_writes,
            "max_cos_seen": round(overall_max_cos, 5),
            "mean_delta_norm": round(total_sum_dn / total_fires, 5) if total_fires > 0 else 0.0,
            "by_layer": by_layer,
        }

    def save(self, path: str | Path) -> Dict[str, Any]:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hidden_size": self.d,
            "r": self.r,
            "tap_layers": list(self.tap_layers),
            "tau_read_by_layer": {int(l): float(self.tau_read_t[li].item()) for li, l in enumerate(self.tap_layers)},
            "tau_merge": self.tau_merge,
            "gamma_max": self.gamma_max,
            "lambda_stp": self.lambda_stp,
            "K": self.K.cpu(),
            "D": self.D.cpu(),
            "mu": self.mu.cpu(),
            "mu_count": list(self.mu_count),
            "slot_mask": self.slot_mask.cpu(),
            "pinned": self.pinned.cpu(),
            "hits": self._hits_t.cpu(),
            "slot_count": list(self.slot_count),
            "slot_meta": self.slot_meta,
            "sidecar_writes": self.sidecar_writes,
            "sidecar_merges": self.sidecar_merges,
        }
        torch.save(payload, str(p))
        return {"ok": True, "path": str(p), "total_slots": self.total_slots, "bytes": p.stat().st_size}

    def load(self, path: str | Path) -> Dict[str, Any]:
        p = Path(path)
        if not p.is_file():
            return {"ok": False, "reason": "FILE_NOT_FOUND"}
        payload = torch.load(str(p), map_location=self.device, weights_only=True)
        if tuple(payload["tap_layers"]) != self.tap_layers or int(payload["r"]) != self.r or int(payload["hidden_size"]) != self.d:
            return {"ok": False, "reason": "GEOMETRY_MISMATCH"}
        self.K.copy_(payload["K"].to(device=self.device, dtype=self.dtype))
        self.D.copy_(payload["D"].to(device=self.device, dtype=self.dtype))
        self.mu.copy_(payload["mu"].to(device=self.device, dtype=torch.float32))
        self.mu_count = list(payload["mu_count"])
        self.slot_mask.copy_(payload["slot_mask"].to(device=self.device, dtype=torch.float32))
        self.pinned.copy_(payload["pinned"].to(device=self.device, dtype=torch.bool))
        self._hits_t.copy_(payload["hits"].to(device=self.device, dtype=torch.int64))
        self.slot_count = list(payload["slot_count"])
        self.slot_meta = payload["slot_meta"]
        self.sidecar_writes = int(payload.get("sidecar_writes", 0))
        self.sidecar_merges = int(payload.get("sidecar_merges", 0))
        self.tau_merge = float(payload.get("tau_merge", self.tau_merge))
        self.set_gamma_max(float(payload.get("gamma_max", self.gamma_max)))
        for l, tr in payload.get("tau_read_by_layer", {}).items():
            self.set_tau_read(float(tr), int(l))
        self.version += 1
        return {"ok": True, "path": str(p), "total_slots": self.total_slots}
