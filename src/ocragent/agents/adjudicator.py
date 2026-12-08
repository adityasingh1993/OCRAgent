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
from ..llm import ModelSet
from ..readers import prompts
from ..readers.readers import Candidate, read_crop, read_ocr
from ..templates.model import CHOICES, FieldSpec, Template
from ..validate import normalize, validate_field
from ..vision.image_ops import apply_dropout, binarize, crop_norm, enhance_contrast, upscale_crop

log = logging.getLogger(__name__)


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
