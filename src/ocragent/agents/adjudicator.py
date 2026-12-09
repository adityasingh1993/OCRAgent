"""Adjudication of disputed fields.

ladder : deterministic escalation (bigger model on several image variants). Default.
react  : bounded ReAct agent. The escalation VLM picks tools (zoom, enhance, re-read,
         validate) step by step and finishes with a value + confidence. Experimental;
         compare against `ladder` with the eval harness before enabling.
"""
from __future__ import annotations

import json
import logging
from typing import Callable

from PIL import Image

from ..config import Settings
from ..llm import ModelSet, VLM
from ..output import FieldResult
from ..readers import prompts
from ..readers.readers import Candidate, read_crop, read_field_on_page, read_ocr
from ..reconcile import reconcile
from ..templates.model import CHOICES, FieldSpec, FieldType, Option, Template
from ..vision.marks import _ref_diff_scores
from ..validate import compare_key, normalize, validate_field
from ..vision.image_ops import apply_dropout, binarize, crop_norm, enhance_contrast, upscale_crop

log = logging.getLogger(__name__)


def _has_new_ink(f, t, aligned, reference):
    if aligned is None or reference is None or not f.roi:
        return False
    area = Option(value=f.key, label=f.label, roi=f.roi)
    scores = _ref_diff_scores(aligned, reference, [area], t.dropout_colors, pad=0.0)
    return scores[f.key] >= 0.015


def retry_whole_page_field(page: Image.Image, t: Template, f: FieldSpec, vlm: VLM,
                           s: Settings, previous: FieldResult, *, aligned: Image.Image | None = None,
                           reference: Image.Image | None = None) -> FieldResult:
    printed_label = s.adjudicator.printed_label_retry
    previous_key = compare_key(previous.value, f)
    has_valid_value = previous.value is not None and not previous.errors and not validate_field(previous.value, f)
    corroboration = {
        compare_key(source.value, f) for source in previous.sources
        if source.reader.startswith(("marks:", "ocr:")) and source.value is not None
    }
    if printed_label and f.type == FieldType.date and "disputed_date" in previous.flags:
        # A reread may support an existing alternative but cannot clear the dispute.
        corroboration = {compare_key(v, f) for v in previous.alternatives
                         if v and not validate_field(v, f)}
    # Only ask for a reread if at least one different answer could pass the replacement rules.
    if printed_label and has_valid_value and (len(corroboration) != 1 or previous_key in corroboration):
        return previous
    blank_choice = printed_label and previous.value is None and f.type in CHOICES
    if blank_choice:
        marked = {compare_key(src.value, f) for src in previous.sources
                  if src.reader.startswith("marks:") and src.value is not None}
        if not marked:
            return previous
    elif printed_label and previous.value is None and not _has_new_ink(f, t, aligned, reference):
        previous.flags.append("field_retry_insufficient_ink")
        return previous

    candidate = read_field_on_page(vlm, page, t, f, s.reading.max_tokens_crop, printed_label)
    if candidate is None:
        return previous
    if isinstance(candidate.raw, dict) or (isinstance(candidate.raw, list) and f.type not in CHOICES):
        return previous
    retry = reconcile(f, [candidate], t, s)
    sources = previous.sources + retry.sources
    retry_key = compare_key(retry.value, f)
    if (candidate.raw in (None, "", []) or candidate.unsure or retry.value is None
            or retry.errors or "cancelled" in retry.flags or retry_key == previous_key
            or (has_valid_value and corroboration != {retry_key})
            or (blank_choice and retry_key not in marked)):
        previous.sources = sources
        return previous

    retry.sources = sources
    retry.bbox = previous.bbox
    retry.status = "low_confidence"
    retry.verification_eligible = False
    retry.flags.append("field_retry_accepted")
    if "disputed_date" in previous.flags:
        retry.flags.append("disputed_date")
    seen = {retry_key}
    for value in [previous.value, *previous.alternatives]:
        key = compare_key(value, f)
        if key not in seen:
            retry.alternatives.append(value)
            seen.add(key)
    return retry


def ladder(page: Image.Image, box: list[float], t: Template, f: FieldSpec, models: ModelSet, s: Settings
           ) -> list[Candidate]:
    vlm = models.escalation or models.primary
    pad = s.reading.crop_padding
    variants = [("base", crop_norm(page, box, pad))]
    if t.dropout_colors and f.type not in CHOICES and f.style != "printed":
        variants.append(("dropout", apply_dropout(crop_norm(page, box, pad), t.dropout_colors)))
    else:
        variants.append(("contrast", enhance_contrast(crop_norm(page, box, pad))))
    variants.append(("context", crop_norm(page, box, pad + 0.6)))
    out: list[Candidate] = []
    for name, img in variants:
        for c in read_crop(vlm, img, t, f, "escalation", 1, 0.0, s.reading.max_tokens_crop, weight=1.5 / len(variants)):
            c.reader += f"[{name}]"
            out.append(c)
    return out


class ReActAdjudicator:
    TOOLS = ["zoom_in", "zoom_out", "dropout_colour", "binarize", "contrast", "read_with_ocr",
             "read_with_large_model", "validate"]

    def __init__(self, page: Image.Image, box: list[float], t: Template, f: FieldSpec, models: ModelSet,
                 s: Settings):
        self.page, self.box, self.t, self.f, self.m, self.s = page, box, t, f, models, s
        self.pad = s.reading.crop_padding
        self.transform: Callable[[Image.Image], Image.Image] = lambda x: x
        self.history: list[str] = []
        self.extra: list[Candidate] = []

    def _crop(self) -> Image.Image:
        return upscale_crop(self.transform(crop_norm(self.page, self.box, self.pad)))

    def _tool(self, name: str, args: dict) -> str:
        if name == "zoom_in":
            self.pad = max(0.02, self.pad / 2)
            return f"crop padding now {self.pad:.2f}"
        if name == "zoom_out":
            self.pad = self.pad + 0.5
            return f"crop padding now {self.pad:.2f}"
        if name == "dropout_colour":
            self.transform = lambda x: apply_dropout(x, self.t.dropout_colors)
            return "printed form colour removed" if self.t.dropout_colors else "no dropout colours configured"
        if name == "binarize":
            self.transform = binarize
            return "image binarized"
        if name == "contrast":
            self.transform = enhance_contrast
            return "contrast enhanced"
        if name == "read_with_ocr" and self.m.ocr:
            c = read_ocr(self.m.ocr, self._crop(), self.f, self.m.ocr_prompt)
            self.extra += c
            return f"OCR read: {c[0].raw if c else None!r}"
        if name == "read_with_large_model":
            vlm = self.m.escalation or self.m.primary
            c = read_crop(vlm, self._crop(), self.t, self.f, "escalation", 1, 0.0, self.s.reading.max_tokens_crop, 1.0)
            self.extra += c
            return f"large model read: {c[0].raw if c else None!r}"
        if name == "validate":
            nv, err = normalize(args.get("value"), self.f, self.t)
            errs = ([err] if err else []) + validate_field(nv, self.f)
            return f"normalised={nv!r} errors={errs}"
        return f"unknown or unavailable tool {name}"

    def run(self, candidates: list[Candidate], problems: list[str]) -> list[Candidate]:
        vlm = self.m.escalation or self.m.primary
        cand_view = [{"reader": c.reader, "value": c.raw} for c in candidates]
        for step in range(self.s.adjudicator.max_steps):
            prompt = prompts.adjudicate_prompt(self.t, self.f, cand_view, problems, self.history, self.TOOLS)
            try:
                act = vlm.generate_json(prompt, [self._crop()], prompts.SYSTEM, max_tokens=256)
            except Exception as e:
                log.warning("react step failed: %s", e)
                break
            action = (act or {}).get("action")
            args = (act or {}).get("args") or {}
            if action == "final":
                conf = float(args.get("confidence", 0) or 0)
                self.history.append(f"final {args}")
                return self.extra + [Candidate("agent:react", "agent", args.get("value"), weight=1.5 * conf,
                                               unsure=conf < 0.9, meta={"trace": self.history})]
            obs = self._tool(str(action), args)
            self.history.append(f"{action}({json.dumps(args, ensure_ascii=False)}) -> {obs}")
        # budget exhausted: fall back to deterministic ladder
        return self.extra + ladder(self.page, self.box, self.t, self.f, self.m, self.s)
