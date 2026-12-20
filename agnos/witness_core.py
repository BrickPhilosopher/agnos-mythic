"""agnos/witness_core.py — Phase 1 Hydrodynamic Witness Core for AgnosGlimmerQ4.

Single-source-of-truth sensor & phase-control core (zero parallel stack):
  1. 8-byte global KV phase header per token across all 52 layers:
       struct <BBBBHH: (uint8 eta, uint8 zeta, uint8 l_birth, uint8 flags, uint16 p1, uint16 p2)
       eta: 0=Mist, 1=Water, 2=Ice
  2. Sink-filtered Z-parent ranking: excludes attention sinks (positions 0..3)
     and picks top-2 semantic parents (p1, p2) via effective output push alpha_{t->j} * ||v_j||_2.
  3. Pre-loop Taste gate: combines token logit entropy + upper-middle layer rho_inject z-score
     calibrated from witness_calib_glimmer15.json (~5-15% trigger target).
  4. Taste-gated Texture probe (eps=0.03): single batched B=2 MLP micro-pass comparing
     Z-axis premise push vs orthogonal nuisance jitter -> FIRM / CHALK / MUSH grain (T_l),
     enforcing conservation law "No Ice on Mist" (eta_t <= min(eta[p1], eta[p2])).
  5. Hybrid Option A / Option B causal fork (ZERO bidirectional KV surgery):
       - t - j_root <= 64: Option A causal rollback to j_root + Tabu logit penalty.
       - t - j_root >  64: Option B clean-room constraint hint injection.
     Anti-thrash caps: max 2 rollbacks/root, max 4/turn; fallback stamps Epistemic Mist (eta=0, zeta=1).
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

PHASE_MIST = 0
PHASE_WATER = 1
PHASE_ICE = 2

FLAG_PROMPT_ICE = 1 << 0
FLAG_TASTE_FIRED = 1 << 1
FLAG_MUSH = 1 << 2
FLAG_CHALK = 1 << 3
FLAG_FIRM = 1 << 4
FLAG_FORK_OPT_A = 1 << 5
FLAG_FORK_OPT_B = 1 << 6
FLAG_EPISTEMIC_MIST = 1 << 7

HEADER_STRUCT = struct.Struct("<BBBBHH")  # exact 8 bytes per token across all 52 layers
HEADER_SIZE = HEADER_STRUCT.size
assert HEADER_SIZE == 8

DEFAULT_CALIB_PATH = Path(__file__).resolve().parent / "witness_calib_glimmer15.json"


@dataclass
class TokenPhaseHeader:
    eta: int
    zeta: int
    l_birth: int
    flags: int
    p1: int
    p2: int


@dataclass
class WitnessTurnTelemetry:
    enabled: bool = True
    tokens_decoded: int = 0
    taste_fires: int = 0
    texture_probes: int = 0
    firm_count: int = 0
    chalk_count: int = 0
    mush_count: int = 0
    no_ice_on_mist_clamps: int = 0
    option_a_rollbacks: int = 0
    option_b_hints: int = 0
    cap_fallbacks: int = 0
    mean_entropy: float = 0.0
    mean_z_rho_um: float = 0.0
    mean_texture_ratio: float = 0.0
    mean_sens_z: float = 0.0
    mean_sens_perp: float = 0.0
    texture_events: List[Dict[str, Any]] = field(default_factory=list)
    fork_hints: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        denom = max(1, self.tokens_decoded)
        return {
            "enabled": self.enabled,
            "tokens_decoded": self.tokens_decoded,
            "taste_fires": self.taste_fires,
            "taste_trigger_pct": round(100.0 * self.taste_fires / denom, 2),
            "texture_probes": self.texture_probes,
            "firm_count": self.firm_count,
            "chalk_count": self.chalk_count,
            "mush_count": self.mush_count,
            "no_ice_on_mist_clamps": self.no_ice_on_mist_clamps,
            "option_a_rollbacks": self.option_a_rollbacks,
            "option_b_hints": self.option_b_hints,
            "cap_fallbacks": self.cap_fallbacks,
            "mean_entropy": round(self.mean_entropy, 4),
            "mean_z_rho_um": round(self.mean_z_rho_um, 4),
            "mean_texture_ratio": round(self.mean_texture_ratio, 4),
            "mean_sens_z": round(self.mean_sens_z, 6),
            "mean_sens_perp": round(self.mean_sens_perp, 6),
            "fork_hints": list(self.fork_hints),
            "sample_events": self.texture_events[:12],
        }


class GlobalPhaseTable:
    """Flat 8-byte-per-token KV phase table shared globally across all 52 layers."""

    def __init__(self, max_seq_len: int = 8192):
        self.max_seq_len = int(max_seq_len)
        self.buf = bytearray(self.max_seq_len * HEADER_SIZE)

    def reset_prompt(self, prompt_len: int) -> None:
        n = min(prompt_len, self.max_seq_len)
        self.buf[: self.max_seq_len * HEADER_SIZE] = b"\x00" * (self.max_seq_len * HEADER_SIZE)
        for pos in range(n):
            p1 = max(0, pos - 1) if pos > 3 else 0
            p2 = max(0, pos - 2) if pos > 4 else 0
            self.write(pos, PHASE_ICE, 0, 0, FLAG_PROMPT_ICE, p1, p2)

    def write(self, pos: int, eta: int, zeta: int, l_birth: int, flags: int, p1: int, p2: int) -> None:
        if 0 <= pos < self.max_seq_len:
            HEADER_STRUCT.pack_into(
                self.buf,
                pos * HEADER_SIZE,
                eta & 0xFF,
                zeta & 0xFF,
                l_birth & 0xFF,
                flags & 0xFF,
                p1 & 0xFFFF,
                p2 & 0xFFFF,
            )

    def read(self, pos: int) -> TokenPhaseHeader:
        pos = max(0, min(pos, self.max_seq_len - 1))
        eta, zeta, lb, fl, p1, p2 = HEADER_STRUCT.unpack_from(self.buf, pos * HEADER_SIZE)
        return TokenPhaseHeader(eta=eta, zeta=zeta, l_birth=lb, flags=fl, p1=p1, p2=p2)

    def trace_mist_root(self, start_pos: int, prompt_len: int, max_hops: int = 8) -> int:
        cur = start_pos
        root = start_pos
        for _ in range(max_hops):
            if cur < prompt_len:
                break
            hdr = self.read(cur)
            if hdr.eta < PHASE_ICE:
                root = cur
            nxt = hdr.p1 if hdr.p1 < cur else (hdr.p2 if hdr.p2 < cur else -1)
            if nxt < prompt_len or nxt < 0:
                break
            nxt_hdr = self.read(nxt)
            if nxt_hdr.eta >= PHASE_ICE:
                break
            cur = nxt
            root = nxt
        return max(prompt_len, root)


class WitnessCore:
    """Calibrated Phase 1 Witness Core for AgnosGlimmerQ4 (zero bidirectional KV surgery)."""

    def __init__(
        self,
        calib_path: Optional[str | Path] = None,
        max_seq_len: int = 8192,
        probe_layer: int = 47,
        sink_tokens: int = 4,
        eps: float = 0.03,
        taste_threshold: Optional[float] = None,
        rollback_window: int = 64,
        max_rollbacks_per_root: int = 2,
        max_rollbacks_per_turn: int = 2,
        enable_forks: bool = True,
        tabu_penalty: float = 12.0,
    ):
        env_calib = os.environ.get("AGNOS_WITNESS_CALIB", "").strip()
        if calib_path:
            self.calib_path = Path(calib_path)
        elif env_calib:
            self.calib_path = Path(env_calib)
        else:
            self.calib_path = DEFAULT_CALIB_PATH
        if not self.calib_path.is_file():
            raise FileNotFoundError(
                f"Witness calibration file not found ({self.calib_path.name}). "
                "Supply a calibration JSON via calib_path=... or set AGNOS_WITNESS_CALIB."
            )
        self.calib = json.loads(self.calib_path.read_text(encoding="utf-8"))
        self.num_layers = int(self.calib["num_layers"])
        self.layers_cal: List[Dict[str, Any]] = self.calib["layers"]
        self.um_layers: List[int] = list(self.calib.get("upper_mid_layers", list(range(24, 42))))
        self.probe_layer = int(probe_layer)
        self.sink_tokens = int(sink_tokens)
        self.eps = float(eps or self.calib.get("recommended_eps", 0.03))
        self.rollback_window = int(rollback_window)
        self.max_rollbacks_per_root = int(max_rollbacks_per_root)
        self.max_rollbacks_per_turn = int(max_rollbacks_per_turn)
        self.enable_forks = bool(enable_forks)
        self.tabu_penalty = float(tabu_penalty)

        tg = self.calib["taste_gate"]
        self.ent_mu = float(tg["entropy_mean"])
        self.ent_std = max(1e-4, float(tg["entropy_std"]))
        # Default taste threshold targets ~10% of decode tokens (p90 of calibrated combo score)
        self.taste_threshold = float(
            taste_threshold if taste_threshold is not None else tg.get("combo_threshold_p92", tg.get("combo_threshold_p90", 1.55))
        )
        self.probe_cal = self.layers_cal[self.probe_layer]["eps_sweep"].get(
            str(self.eps), self.layers_cal[self.probe_layer]["eps_sweep"]["0.03"]
        )
        self.z_mu = float(self.probe_cal["sens_z_mean"])
        self.z_std = max(1e-4, float(self.probe_cal["sens_z_std"]))
        self.p_mu = float(self.probe_cal["sens_perp_mean"])
        self.p_std = max(1e-4, float(self.probe_cal["sens_perp_std"]))
        self.t_mu = float(self.probe_cal["texture_ratio_mean"])
        self.t_std = max(1e-4, float(self.probe_cal["texture_ratio_std"]))
        self.jitter_floor = float(self.layers_cal[self.probe_layer]["jitter_floor_l2_rel"])

        self.phase_table = GlobalPhaseTable(max_seq_len=max_seq_len)
        self._tabu_by_pos: Dict[int, set[int]] = {}
        self._rollbacks_by_root: Dict[int, int] = {}
        self._rollbacks_turn: int = 0
        self._prompt_len: int = 0
        self._rng_seed: int = 20261219

    def begin_turn(self, prompt_len: int) -> WitnessTurnTelemetry:
        self._prompt_len = int(prompt_len)
        self.phase_table.reset_prompt(prompt_len)
        self._tabu_by_pos.clear()
        self._rollbacks_by_root.clear()
        self._rollbacks_turn = 0
        return WitnessTurnTelemetry(enabled=True)

    def apply_tabu(self, pos: int, logits: torch.Tensor) -> torch.Tensor:
        banned = self._tabu_by_pos.get(pos)
        if not banned:
            return logits
        out = logits.clone()
        for tid in banned:
            if 0 <= tid < out.shape[-1]:
                out[..., tid] -= self.tabu_penalty
        return out

    def rho_z_score(self, layer_idx: int, rho_ratio: float) -> float:
        lc = self.layers_cal[layer_idx]
        return (float(rho_ratio) - float(lc["mu_l"])) / max(float(lc["sigma_rho_l"]), 1e-4)

    def check_taste_gate(self, entropy: float, z_rho_um_max: float) -> Tuple[bool, float]:
        z_ent = (float(entropy) - self.ent_mu) / self.ent_std
        score = 0.5 * z_ent + 0.5 * float(z_rho_um_max)
        return (score >= self.taste_threshold), score

    def pick_z_parents(
        self,
        q_vec: torch.Tensor,      # [H_q, D]
        k_seq: torch.Tensor,      # [H_kv, S, D]
        v_seq: torch.Tensor,      # [H_kv, S, D]
        attn_scale: float,
        logical_pos: int,
    ) -> Tuple[int, int]:
        """Sink-filtered top-2 Z-parents via effective output push alpha_{t->j} * ||v_j||_2."""
        S = int(k_seq.shape[1])
        valid_end = min(logical_pos, S)
        if valid_end <= self.sink_tokens:
            p1 = max(0, valid_end - 1)
            return p1, max(0, p1 - 1)
        gqa = q_vec.shape[0] // k_seq.shape[0]
        q_f = q_vec.float().view(k_seq.shape[0], gqa, -1)  # [H_kv, G, D]
        k_f = k_seq[:, :valid_end, :].float()              # [H_kv, S, D]
        scores = torch.einsum("hgd,hsd->hgs", q_f, k_f) * attn_scale
        scores[:, :, : self.sink_tokens] = -1e9
        attn_w = torch.softmax(scores, dim=-1).mean(dim=(0, 1))  # [S]
        v_norm = v_seq[:, :valid_end, :].float().norm(dim=-1).mean(dim=0)  # [S]
        push = attn_w * v_norm
        push[: self.sink_tokens] = -1.0
        k_pick = min(2, max(1, valid_end - self.sink_tokens))
        top_i = torch.topk(push, k=k_pick).indices.tolist()
        p1 = int(top_i[0])
        p2 = int(top_i[1]) if len(top_i) > 1 else p1
        return p1, p2

    @torch.inference_mode()
    def probe_texture(
        self,
        x_mid: torch.Tensor,          # [1, D] residual after attn_delta at probe_layer
        attn_delta: torch.Tensor,     # [1, D] premise-carrying attention update
        base_mlp_delta: torch.Tensor, # [1, D] unperturbed post_ff_norm(mlp_out)
        mlp_fn: Callable[[torch.Tensor], torch.Tensor],
        token_pos: int,
    ) -> Tuple[str, float, float, float]:
        """Single batched B=2 MLP micro-pass classifying FIRM / CHALK / MUSH."""
        xm_f = x_mid.float()
        xm_norm = xm_f.norm().clamp(min=1e-6)
        ad_f = attn_delta.float()
        z_dir = ad_f / ad_f.norm().clamp(min=1e-6)

        gen = torch.Generator(device=x_mid.device).manual_seed(self._rng_seed + token_pos * 131)
        r_vec = torch.randn(z_dir.shape, generator=gen, device=x_mid.device, dtype=torch.float32)
        p_dir = r_vec - (r_vec * z_dir).sum(dim=-1, keepdim=True) * z_dir
        p_dir = p_dir / p_dir.norm().clamp(min=1e-6)

        step = self.eps * xm_norm
        batch_xm = torch.cat([xm_f + step * z_dir, xm_f + step * p_dir], dim=0).to(x_mid.dtype)
        batch_md = mlp_fn(batch_xm).float()

        base_f = base_mlp_delta.float()
        base_norm = base_f.norm().clamp(min=1e-6)
        dz = float((batch_md[0:1] - base_f).norm().item() / float(base_norm.item()))
        dp = float((batch_md[1:2] - base_f).norm().item() / float(base_norm.item()))
        t_ratio = dz / (dp + max(self.jitter_floor, 1e-6))

        # Calibrated z-score classification anchored against jitter floor
        # (Use 2.5x margin on dp sigma to account for prompt-to-decode variance shift)
        z_drop = (dz - self.z_mu) / self.z_std
        p_spike = (dp - self.p_mu) / max(self.p_std * 2.5, 0.008)
        t_drop = (t_ratio - self.t_mu) / self.t_std
        if dz <= max(self.jitter_floor * 3.0, 1e-4) or z_drop < -1.5 or (t_drop < -1.75 and p_spike < 1.25):
            grain = "MUSH"
        elif p_spike > 1.75 or (t_drop < -1.5 and dp > self.p_mu * 1.35):
            grain = "CHALK"
        else:
            grain = "FIRM"
        return grain, t_ratio, dz, dp

    def record_step_and_decide(
        self,
        tel: WitnessTurnTelemetry,
        pos: int,
        token_id: int,
        entropy: float,
        z_rho_um_max: float,
        l_birth: int,
        p1: int,
        p2: int,
        probe_result: Optional[Tuple[str, float, float, float]],
    ) -> Dict[str, Any]:
        """Update 8-byte global KV phase header, enforce No-Ice-on-Mist, return fork action."""
        tel.tokens_decoded += 1
        n = tel.tokens_decoded
        tel.mean_entropy += (entropy - tel.mean_entropy) / n
        tel.mean_z_rho_um += (z_rho_um_max - tel.mean_z_rho_um) / n

        h1 = self.phase_table.read(p1)
        h2 = self.phase_table.read(p2)
        parent_eta_min = min(h1.eta, h2.eta)

        flags = 0
        eta = PHASE_WATER
        zeta = 0
        action: Dict[str, Any] = {"type": "CONTINUE"}

        if probe_result is None:
            # Non-gated laminar token: inherit safe ceiling (Water capped by parent_eta_min)
            eta = min(PHASE_WATER, parent_eta_min)
        else:
            grain, t_ratio, dz, dp = probe_result
            flags |= FLAG_TASTE_FIRED
            tel.texture_probes += 1
            m = tel.texture_probes
            tel.mean_texture_ratio += (t_ratio - tel.mean_texture_ratio) / m
            tel.mean_sens_z += (dz - tel.mean_sens_z) / m
            tel.mean_sens_perp += (dp - tel.mean_sens_perp) / m
            tel.texture_events.append({
                "pos": pos,
                "token_id": int(token_id),
                "grain": grain,
                "T": round(t_ratio, 3),
                "sens_z": round(dz, 5),
                "sens_perp": round(dp, 5),
                "entropy": round(entropy, 3),
                "z_rho_um": round(z_rho_um_max, 3),
                "parents": [p1, p2],
                "parent_eta_min": parent_eta_min,
            })

            if grain == "FIRM":
                flags |= FLAG_FIRM
                tel.firm_count += 1
                eta_cand = PHASE_ICE if z_rho_um_max < 2.2 else PHASE_WATER
                if eta_cand > parent_eta_min:
                    tel.no_ice_on_mist_clamps += 1
                eta = min(eta_cand, parent_eta_min)
                zeta = 0 if eta == PHASE_ICE else 1
            else:
                flags |= (FLAG_MUSH if grain == "MUSH" else FLAG_CHALK)
                if grain == "MUSH":
                    tel.mush_count += 1
                else:
                    tel.chalk_count += 1
                eta = PHASE_MIST
                zeta = 1
                # Hybrid Option A / Option B causal fork on Mist-rooted violations
                severe_violation = (grain == "MUSH") or (grain == "CHALK" and dp > self.p_mu * 1.65)
                if self.enable_forks and severe_violation and parent_eta_min < PHASE_ICE and pos > self._prompt_len:
                    j_root = max(self._prompt_len + 1, self.phase_table.trace_mist_root(pos, self._prompt_len))
                    dist = pos - j_root
                    rc_root = self._rollbacks_by_root.get(j_root, 0)
                    if self._rollbacks_turn >= self.max_rollbacks_per_turn or rc_root >= self.max_rollbacks_per_root:
                        flags |= FLAG_EPISTEMIC_MIST
                        tel.cap_fallbacks += 1
                    elif dist <= self.rollback_window:
                        flags |= FLAG_FORK_OPT_A
                        self._rollbacks_by_root[j_root] = rc_root + 1
                        self._rollbacks_turn += 1
                        self._tabu_by_pos.setdefault(j_root, set()).add(int(token_id))
                        tel.option_a_rollbacks += 1
                        action = {"type": "OPTION_A_ROLLBACK", "j_root": j_root, "tabu_token": int(token_id)}
                    else:
                        flags |= FLAG_FORK_OPT_B
                        self._rollbacks_turn += 1
                        tel.option_b_hints += 1
                        hint = f"CONSTRAINT[{grain}@pos={pos},root={j_root},T={t_ratio:.2f}]: re-verify premise."
                        tel.fork_hints.append(hint)
                        action = {"type": "OPTION_B_HINT", "j_root": j_root, "hint": hint}

        # Conservation Law: No Ice on Mist
        if eta > parent_eta_min:
            tel.no_ice_on_mist_clamps += 1
            eta = parent_eta_min

        self.phase_table.write(pos, eta, zeta, l_birth, flags, p1, p2)
        return action


def extract_pivot_delta(
    h_mist_trace: torch.Tensor | List[torch.Tensor],
    h_ice_trace: torch.Tensor | List[torch.Tensor],
    anomaly_scores: List[float] | torch.Tensor,
    delta_max: float,
    return_meta: bool = False,
):
    """Extract pivot-only delta_m strictly at the single highest Taste/Texture anomaly boundary h_star.

    Never mean-pools across the full trace:
      h_star = argmax_t anomaly_scores[t]
      raw = h_ice_trace[h_star] - h_mist_trace[h_star]
      delta_m = clamp(raw, ||delta_m||_2 <= delta_max)
    """
    if isinstance(h_mist_trace, torch.Tensor):
        hm = h_mist_trace
    else:
        hm = torch.stack([t if isinstance(t, torch.Tensor) else torch.tensor(t, dtype=torch.float32) for t in h_mist_trace], dim=0)
    if isinstance(h_ice_trace, torch.Tensor):
        hi = h_ice_trace
    else:
        hi = torch.stack([t if isinstance(t, torch.Tensor) else torch.tensor(t, dtype=torch.float32) for t in h_ice_trace], dim=0)
    if hm.shape != hi.shape:
        raise ValueError(f"Trace shape mismatch: {tuple(hm.shape)} vs {tuple(hi.shape)}")
    if hm.ndim < 2 or hm.shape[0] == 0:
        raise ValueError(f"Expected non-empty [T, D] traces, got {tuple(hm.shape)}")

    if isinstance(anomaly_scores, torch.Tensor):
        scores_t = anomaly_scores.detach().float().reshape(-1)
    else:
        scores_t = torch.tensor([float(s) for s in anomaly_scores], dtype=torch.float32, device=hm.device)
    if scores_t.numel() != hm.shape[0]:
        raise ValueError(f"anomaly_scores length {scores_t.numel()} != trace length {hm.shape[0]}")

    h_star = int(torch.argmax(scores_t).item())
    score_star = float(scores_t[h_star].item())

    raw = (hi[h_star] - hm[h_star]).float()
    raw_norm = float(raw.norm().item())
    cap = float(delta_max)
    if cap < 0.0:
        raise ValueError(f"delta_max must be >= 0, got {cap}")
    if raw_norm > cap and raw_norm > 0.0:
        delta_m = raw * (cap / raw_norm)
        clamped = True
    else:
        delta_m = raw
        clamped = False
    delta_m = delta_m.to(dtype=hm.dtype, device=hm.device)
    if return_meta:
        return delta_m, {
            "h_star": h_star,
            "anomaly_score": score_star,
            "raw_norm": raw_norm,
            "clamped_norm": float(delta_m.float().norm().item()),
            "delta_max": cap,
            "clamped": clamped,
        }
    return delta_m
