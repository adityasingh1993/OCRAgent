"""Checkbox / bubble / option-mark reading via 5-class ONNX CNN (with ink-ratio fallback).

Uses OpenCV's built-in `cv2.dnn.readNetFromONNX` so zero PyTorch or onnxruntime packages
are needed at runtime on Mac, Windows, or Linux.

Classes output by `models/mark_cnn.onnx`:
    0: empty
    1: x            (hand-drawn X or tick/checkmark)
    2: fill         (darkened/shaded bubble or box)
    3: circle       (hand-drawn circle/oval around the box or word)
    4: strikethrough (hand-drawn stroke across a printed option word)

Per-template `mark_semantics` determines which non-empty classes count as SELECTED on
that form (e.g. `strikethrough` means selected on `br_hmipv`, whereas on US/DE forms
only `x`/`tick`/`fill` mean selected).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..config import PROJECT_ROOT
from ..templates.model import DropoutColor, FieldSpec, FieldType
from .image_ops import apply_dropout, crop_norm, ink_ratio, pil_to_bgr

CLASSES = ("empty", "x", "fill", "circle", "strikethrough")
_SEMANTIC_TO_CLASS = {
    "x": "x",
    "tick": "x",
    "check": "x",
    "fill": "fill",
    "bubble": "fill",
    "circle": "circle",
    "strikethrough": "strikethrough",
}

_NET = None
_NET_LOCK = threading.Lock()
DEFAULT_ONNX = PROJECT_ROOT / "models" / "mark_cnn.onnx"


def _load_net(onnx_path: Path | None = None):
    global _NET
    p = onnx_path or DEFAULT_ONNX
    if not p.exists():
        return None
    with _NET_LOCK:
        if _NET is None:
            _NET = cv2.dnn.readNetFromONNX(str(p))
        return _NET


@dataclass
class MarkResult:
    selected: list[str]
    scores: dict[str, float]
    confident: bool
    class_probs: dict[str, dict[str, float]] = field(default_factory=dict)
    method: str = "cnn"


def _norm_bg(gray: np.ndarray) -> np.ndarray:
    """Normalize shaded paper backgrounds (salmon, yellow, grey scans) to white (255)."""
    p85 = float(np.percentile(gray, 85))
    if p85 < 245.0 and p85 > 40.0:
        gray = np.clip(gray.astype(np.float32) * (255.0 / p85), 0, 255).astype(np.uint8)
    return gray


def _prep_patch(page: Image.Image, roi: list[float], dropout: list[DropoutColor], pad: float = 0.16) -> np.ndarray:
    raw_pil = crop_norm(page, roi, pad=pad)
    drop_pil = apply_dropout(raw_pil, dropout) if dropout else raw_pil
    raw_g = _norm_bg(cv2.cvtColor(pil_to_bgr(raw_pil), cv2.COLOR_BGR2GRAY))
    drop_g = _norm_bg(cv2.cvtColor(pil_to_bgr(drop_pil), cv2.COLOR_BGR2GRAY))
    r48 = cv2.resize(raw_g, (48, 48), interpolation=cv2.INTER_AREA)
    d48 = cv2.resize(drop_g, (48, 48), interpolation=cv2.INTER_AREA)
    ch0 = (255.0 - r48.astype(np.float32)) / 255.0
    ch1 = (255.0 - d48.astype(np.float32)) / 255.0
    return np.stack([ch0, ch1], axis=0)[None, ...]  # (1, 2, 48, 48)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.sum(e)


def classify_patch(page: Image.Image, roi: list[float], dropout: list[DropoutColor],
                   onnx_path: Path | None = None) -> dict[str, float] | None:
    net = _load_net(onnx_path)
    if net is None:
        return None
    blob = _prep_patch(page, roi, dropout)
    with _NET_LOCK:
        net.setInput(blob)
        logits = net.forward()[0]
    probs = _softmax(logits)
    return {c: float(probs[i]) for i, c in enumerate(CLASSES)}


def read_marks(page: Image.Image, field_spec: FieldSpec, dropout: list[DropoutColor],
               mark_semantics: list[str] | None = None,
               blank_scores: dict[str, float] | None = None,
               on_thresh: float = 0.50, margin: float = 0.25,
               onnx_path: Path | None = None) -> MarkResult | None:
    opts = [o for o in field_spec.options if o.roi]
    if not opts:
        return None

    net = _load_net(onnx_path)
    if net is None:
        return _read_marks_heuristic(page, field_spec, dropout, blank_scores)

    active = {_SEMANTIC_TO_CLASS[m] for m in (mark_semantics or ["x", "tick", "fill"]) if m in _SEMANTIC_TO_CLASS}
    if not active:
        active = {"x", "fill"}

    scores: dict[str, float] = {}
    cprobs: dict[str, dict[str, float]] = {}
    for o in opts:
        probs = classify_patch(page, o.roi, dropout, onnx_path)
        assert probs is not None
        cprobs[o.value] = {k: round(v, 4) for k, v in probs.items()}
        sc = sum(probs[c] for c in active)
        # On coloured empty-interior boxes/bubbles (e.g. Ohio red bubbles, Heidelberg pink boxes),
        # a single light diagonal slash `/` inside the bubble leaves clear dark ink after colour
        # dropout even if the CNN expects a full X or solid fill.
        if dropout and "strikethrough" not in (mark_semantics or []):
            inner = apply_dropout(crop_norm(page, o.roi, pad=0.0), dropout)
            ir = ink_ratio(inner, border=0.18)
            if ir >= 0.12:
                sc = max(sc, min(0.98, 0.55 + ir * 1.5))
        scores[o.value] = round(sc, 4)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if field_spec.type == FieldType.multi_choice:
        sel = [o.value for o in opts if scores[o.value] >= on_thresh]
        confident = all(abs(v - on_thresh) >= margin / 2 for v in scores.values())
        return MarkResult(sel, scores, confident, cprobs, "cnn")

    if field_spec.type == FieldType.checkbox:
        k, v = ranked[0]
        return MarkResult(["true"] if v >= on_thresh else ["false"], scores, abs(v - on_thresh) >= margin / 2,
                          cprobs, "cnn")

    # single-choice
    top_k, top_v = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    if top_v < on_thresh:
        return MarkResult([], scores, top_v < (on_thresh - margin / 2), cprobs, "cnn")
    if (top_v - second) < 0.05:  # near-tie between two options: abstain rather than picking arbitrarily
        return None
    return MarkResult([top_k], scores, (top_v - second) >= margin, cprobs, "cnn")


def _read_marks_heuristic(page: Image.Image, field_spec: FieldSpec, dropout: list[DropoutColor],
                          blank_scores: dict[str, float] | None = None,
                          on_thresh: float = 0.08, margin: float = 0.05) -> MarkResult | None:
    opts = [o for o in field_spec.options if o.roi]
    scores = {}
    for o in opts:
        crop = apply_dropout(crop_norm(page, o.roi, pad=0.1), dropout)
        s = ink_ratio(crop)
        if blank_scores and o.value in blank_scores:
            s = max(0.0, s - blank_scores[o.value])
        scores[o.value] = round(s, 4)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if field_spec.type == FieldType.multi_choice:
        sel = [k for k, v in scores.items() if v >= on_thresh]
        confident = all(abs(v - on_thresh) > margin / 2 for v in scores.values())
        return MarkResult(sel, scores, confident, {}, "heuristic")
    if field_spec.type == FieldType.checkbox:
        k, v = ranked[0]
        return MarkResult(["true"] if v >= on_thresh else ["false"], scores, abs(v - on_thresh) > margin / 2,
                          {}, "heuristic")
    top_k, top_v = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    if top_v < on_thresh:
        return MarkResult([], scores, second < on_thresh / 2, {}, "heuristic")
    return MarkResult([top_k], scores, (top_v - second) >= margin, {}, "heuristic")
