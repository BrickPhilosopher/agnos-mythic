"""agnos/chords_out.py — Embedded 4-Note Semantic Chord Emitter & River Flow Trajectory Guard.
Zero extra forward passes on stock weights: extracts live 4-note chords directly from the
GPU hidden state h_t and logits already in registers:
  Note 1 (content):   emitted token ID / structured span
  Note 2 (certainty): live laminar curvature (1 - cos(h_{t-1}, h_t)) + top1-top2 logit margin
  Note 3 (phase):     HEAVY_GOOD (laminar stem) | DECISION_KNOT (fork trigger) | HEAVY_BAD (loop/drift cut)
  Note 4 (action):    branch fork opcode or early-stop signal (River Flow dead-loop cutter)
Upgrades seamlessly to trained parallel multi-token chord heads when present in checkpoint.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import torch


@dataclass
class SemanticChord:
    token_id: int
    curvature: float      # 1 - cos(h_{t-1}, h_t); low = laminar stem, high = decision knot
    margin: float         # top1 - top2 logit gap; high = confident
    phase: str            # HEAVY_GOOD | DECISION_KNOT | HEAVY_BAD
    action: str           # CONTINUE | FORK_TREE | CUT_LOOP


class ChordRiverGuard:
    """Tracks per-slot laminar flow across decode steps to trigger vascular fork-knots
    and cut dead/looping reasoning trajectories early (River Flow).
    """

    def __init__(self, knot_curv_thresh: float = 0.28, low_margin_thresh: float = 0.8, bad_streak_cut: int = 12):
        self.knot_curv_thresh = knot_curv_thresh
        self.low_margin_thresh = low_margin_thresh
        self.bad_streak_cut = bad_streak_cut
        self.prev_h: Optional[torch.Tensor] = None
        self.bad_streak: int = 0
        self.recent_tokens: list[int] = []

    def emit(self, token_id: int, h_t, top2_logits) -> SemanticChord:
        import torch
        import torch.nn.functional as F
        h_vec = h_t.float().reshape(-1)
        if self.prev_h is None:
            curv = 0.0
        else:
            cos = F.cosine_similarity(self.prev_h.unsqueeze(0), h_vec.unsqueeze(0)).item()
            curv = max(0.0, 1.0 - cos)
        self.prev_h = h_vec.detach().clone()

        vals = top2_logits.float().reshape(-1)
        margin = float((vals[0] - vals[1]).item()) if vals.numel() >= 2 else 10.0

        # Detect exact token-cycle loops (2..8 token repeating tails)
        self.recent_tokens.append(token_id)
        if len(self.recent_tokens) > 32:
            self.recent_tokens.pop(0)
        is_loop = False
        n = len(self.recent_tokens)
        for p in (2, 3, 4, 6, 8):
            if n >= 3 * p and self.recent_tokens[-p:] == self.recent_tokens[-2 * p : -p] == self.recent_tokens[-3 * p : -2 * p]:
                is_loop = True
                break

        if is_loop:
            self.bad_streak += 4
        elif curv > self.knot_curv_thresh and margin < self.low_margin_thresh:
            self.bad_streak += 1
        else:
            self.bad_streak = max(0, self.bad_streak - 1)

        if self.bad_streak >= self.bad_streak_cut:
            return SemanticChord(token_id, round(curv, 4), round(margin, 3), "HEAVY_BAD", "CUT_LOOP")
        if curv > self.knot_curv_thresh or margin < self.low_margin_thresh:
            return SemanticChord(token_id, round(curv, 4), round(margin, 3), "DECISION_KNOT", "FORK_TREE")
        return SemanticChord(token_id, round(curv, 4), round(margin, 3), "HEAVY_GOOD", "CONTINUE")


def ngram_prompt_lookup_draft(context_tokens: list[int], k: int = 4, n_gram: int = 3) -> list[int]:
    """Zero-weight, 10-microsecond prompt-lookup speculative drafter for code edits & repeated symbols.
    Stacks directly under MTP / 18.88 MB neural drafter at zero GPU weight cost.
    """
    L = len(context_tokens)
    if L < n_gram + 1:
        return []
    tail = context_tokens[-n_gram:]
    # Scan backwards for the most recent exact n-gram match in context
    for i in range(L - n_gram - 1, -1, -1):
        if context_tokens[i : i + n_gram] == tail:
            return context_tokens[i + n_gram : min(L, i + n_gram + k)]
    return []
