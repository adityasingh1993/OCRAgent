"""Checkbox / bubble / option-mark reading with classical CV (no LLM).

Used when option ROIs are known (template mode). Returns per-option ink scores; the
decision for single-choice picks the max if it clearly dominates.
"""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from .image_ops import apply_dropout, crop_norm, ink_ratio
from ..templates.model import DropoutColor, FieldSpec, FieldType


@dataclass
class MarkResult:
    selected: list[str]
    scores: dict[str, float]
    confident: bool


def read_marks(page: Image.Image, field: FieldSpec, dropout: list[DropoutColor],
               blank_scores: dict[str, float] | None = None,
               on_thresh: float = 0.08, margin: float = 0.05) -> MarkResult | None:
    opts = [o for o in field.options if o.roi]
    if not opts:
        return None
    scores = {}
    for o in opts:
        crop = apply_dropout(crop_norm(page, o.roi, pad=0.1), dropout)
        s = ink_ratio(crop)
        if blank_scores and o.value in blank_scores:  # subtract printed-box baseline
            s = max(0.0, s - blank_scores[o.value])
        scores[o.value] = s
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if field.type == FieldType.multi_choice:
        sel = [k for k, v in scores.items() if v >= on_thresh]
        confident = all(abs(v - on_thresh) > margin / 2 for v in scores.values())
        return MarkResult(sel, scores, confident)
    if field.type == FieldType.checkbox:
        k, v = ranked[0]
        return MarkResult(["true"] if v >= on_thresh else ["false"], scores, abs(v - on_thresh) > margin / 2)
    top_k, top_v = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    if top_v < on_thresh:
        return MarkResult([], scores, second < on_thresh / 2)
    return MarkResult([top_k], scores, (top_v - second) >= margin)
