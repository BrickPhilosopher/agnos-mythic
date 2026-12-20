"""agnos/tessera_in.py — Embedded Tessera Visual-Token & Structural Context Compressor for Agnos Mythic.
Computes visual-token canvas geometry and actively compacts redundant whitespace, duplicate blank lines,
and repeated log/comment runs on long code/log prompts without altering code semantics.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Tuple


@dataclass
class TesseraCanvasMeta:
    raw_chars: int
    raw_est_tokens: int
    canvas_w: int
    canvas_h: int
    visual_tokens_est: int
    compression_ratio: float


_TESSERA_STATS = {
    "applied_count": 0,
    "chars_saved": 0,
    "est_tokens_saved": 0,
}


def get_tessera_stats() -> dict:
    return dict(_TESSERA_STATS)


def estimate_tessera_compression(text: str, patch_px: int = 28, chars_per_row: int = 96) -> TesseraCanvasMeta:
    raw_chars = len(text)
    raw_toks = max(1, raw_chars // 4)
    lines = text.splitlines() or [text]
    max_len = min(chars_per_row, max(24, max(len(ln) for ln in lines)))
    wrapped_rows = sum(max(1, math.ceil(len(ln) / max_len)) for ln in lines)
    w = min(1344, max(112, max_len * 5 + 12))
    h = min(1344, max(112, wrapped_rows * 10 + 12))
    w = int(math.ceil(w / patch_px) * patch_px)
    h = int(math.ceil(h / patch_px) * patch_px)
    vtoks = max(1, (w // patch_px) * (h // patch_px))
    return TesseraCanvasMeta(
        raw_chars=raw_chars,
        raw_est_tokens=raw_toks,
        canvas_w=w,
        canvas_h=h,
        visual_tokens_est=vtoks,
        compression_ratio=round(raw_toks / vtoks, 2),
    )


def should_activate_tessera(text: str, min_chars: int = 1600) -> Tuple[bool, TesseraCanvasMeta]:
    meta = estimate_tessera_compression(text)
    return (len(text) >= min_chars and meta.compression_ratio >= 1.8), meta


def compact_for_tessera(text: str, min_chars: int = 1600) -> Tuple[str, bool, TesseraCanvasMeta, int]:
    """Actively compact long code/log prompts while preserving every distinct code/logic line.
    Returns (compacted_text, was_applied, canvas_meta, est_tokens_saved).
    """
    use_tess, meta = should_activate_tessera(text, min_chars=min_chars)
    if not use_tess:
        return text, False, meta, 0

    lines = text.splitlines()
    out: list[str] = []
    prev_line: str | None = None
    repeat_cnt = 0
    blank_run = 0

    def _flush_repeats():
        nonlocal repeat_cnt
        if repeat_cnt >= 2:
            out.append(f"... [tessera: previous line repeated {repeat_cnt}x]")
        elif repeat_cnt == 1 and prev_line is not None:
            out.append(prev_line)
        repeat_cnt = 0

    for raw_ln in lines:
        ln = raw_ln.rstrip()
        if not ln:
            _flush_repeats()
            prev_line = None
            blank_run += 1
            if blank_run <= 1:
                out.append("")
            continue
        blank_run = 0
        # Collapse separator banners like ======== or -------- (len >= 12)
        stripped = ln.strip()
        if len(stripped) >= 12 and len(set(stripped)) == 1 and stripped[0] in "=-#*~_":
            ln = ln[: len(ln) - len(ln.lstrip())] + stripped[0] * 4
        # Collapse runs of 3+ spaces inside non-leading text to single space (preserve indentation!)
        lead_len = len(ln) - len(ln.lstrip(" \t"))
        if lead_len < len(ln):
            body = re.sub(r" {3,}", " ", ln[lead_len:])
            ln = ln[:lead_len] + body
        if ln == prev_line:
            repeat_cnt += 1
            continue
        _flush_repeats()
        out.append(ln)
        prev_line = ln
    _flush_repeats()

    compacted = "\n".join(out)
    saved_chars = max(0, len(text) - len(compacted))
    saved_toks = saved_chars // 4
    if saved_chars > 0:
        _TESSERA_STATS["applied_count"] += 1
        _TESSERA_STATS["chars_saved"] += saved_chars
        _TESSERA_STATS["est_tokens_saved"] += saved_toks
        return compacted, True, meta, saved_toks
    return text, False, meta, 0
