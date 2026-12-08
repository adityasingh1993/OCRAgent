"""Readers produce Candidates for fields. Each reader belongs to a 'family'; agreement
across independent families is what earns `verified` status."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from ..llm import VLM
from ..templates.model import FieldSpec, FieldType, Template
from ..vision.image_ops import crop_norm, resize_max, upscale_crop
from . import prompts

log = logging.getLogger(__name__)


@dataclass
class Candidate:
    reader: str                   # e.g. page:primary#0, crop:primary, ocr, crop:escalation, marks
    family: str                   # page | crop | ocr | escalation | marks
    raw: Any
    weight: float = 1.0
    corrected: bool = False
    cancelled: bool = False
    unsure: bool = False
    meta: dict = field(default_factory=dict)


def _flag(d: dict, k: str) -> bool:
    v = d.get(k)
    return bool(v) and str(v).lower() not in ("false", "0", "no")


# ------------------------------------------------------------------ page reader
def read_page(vlm: VLM, page: Image.Image, t: Template, fields: list[FieldSpec], votes: int,
              temperature: float, max_tokens: int, max_side: int) -> list[dict[str, Candidate]]:
    """Whole-page extraction, `votes` times. Returns one {key: Candidate} dict per vote."""
    img = resize_max(page, max_side)
    prompt = prompts.page_prompt(t, fields)
    results = []
    for i in range(votes):
        temp = 0.0 if i == 0 else temperature
        try:
            data = vlm.generate_json(prompt, [img], prompts.SYSTEM, max_tokens=max_tokens, temperature=temp)
        except Exception as e:
            log.warning("page read %d failed: %s", i, e)
            continue
        fdata = data.get("fields", data) if isinstance(data, dict) else {}
        vote: dict[str, Candidate] = {}
        for f in fields:
            item = fdata.get(f.key)
            if item is None:
                continue
            if not isinstance(item, dict):
                item = {"v": item}
            vote[f.key] = Candidate(
                reader=f"page:{vlm.name}#{i}", family="page", raw=item.get("v"), weight=1.0 / votes,
                corrected=_flag(item, "c"), cancelled=_flag(item, "x"), unsure=_flag(item, "u"),
            )
        results.append(vote)
    return results


# ------------------------------------------------------------------ crop readers
def read_crop(vlm: VLM, crop: Image.Image, t: Template, f: FieldSpec, family: str, votes: int,
              temperature: float, max_tokens: int, weight: float = 1.0) -> list[Candidate]:
    img = upscale_crop(crop)
    out = []
    for i in range(votes):
        temp = 0.0 if i == 0 else temperature
        try:
            d = vlm.generate_json(prompts.crop_prompt(t, f), [img], prompts.SYSTEM, max_tokens=max_tokens,
                                  temperature=temp)
        except Exception as e:
            log.warning("crop read %s failed: %s", f.key, e)
            continue
        if not isinstance(d, dict):
            d = {"v": d}
        out.append(Candidate(f"{family}:{vlm.name}#{i}", family, d.get("v"), weight / votes,
                             _flag(d, "c"), _flag(d, "x"), _flag(d, "u")))
    return out


def read_ocr(vlm: VLM, crop: Image.Image, f: FieldSpec, ocr_prompt: str, weight: float = 0.8) -> list[Candidate]:
    """Independent OCR specialist (e.g. PaddleOCR-VL). Only meaningful for text-like fields."""
    if f.type in (FieldType.choice, FieldType.multi_choice, FieldType.checkbox):
        return []
    try:
        text = vlm.generate(ocr_prompt, [upscale_crop(crop)], max_tokens=128, temperature=0.0)
    except Exception as e:
        log.warning("ocr read %s failed: %s", f.key, e)
        return []
    text = _strip_label(text, f.label)
    return [Candidate(f"ocr:{vlm.name}", "ocr", text or None, weight)]


def _strip_label(text: str, label: str) -> str:
    """OCR returns everything in the crop incl. printed labels; remove the label text."""
    import re

    t = (text or "").strip()
    for part in [label] + re.split(r"[/()]", label):
        part = part.strip()
        if len(part) >= 3:
            t = re.sub(re.escape(part), " ", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip(" :;-_")
    return t


# ------------------------------------------------------------------ grounding
def locate_field(vlm: VLM, page: Image.Image, t: Template, f: FieldSpec, coords: str, max_side: int
                 ) -> list[float] | None:
    """Ask the VLM for the field's value box. Returns normalised [x0,y0,x1,y1] or None."""
    img = resize_max(page, max_side)
    try:
        d = vlm.generate_json(prompts.locate_prompt(t, f, coords), [img], prompts.SYSTEM, max_tokens=512)
    except Exception as e:
        log.warning("locate %s failed: %s", f.key, e)
        return None
    if isinstance(d, list) and d:
        d = d[0]
    box = d.get("bbox_2d") if isinstance(d, dict) else None
    if not box or len(box) != 4:
        return None
    x0, y0, x1, y1 = map(float, box)
    if coords == "rel1000":
        nb = [x0 / 1000, y0 / 1000, x1 / 1000, y1 / 1000]
    else:
        w, h = img.size
        nb = [x0 / w, y0 / h, x1 / w, y1 / h]
    nb = [min(1.0, max(0.0, v)) for v in nb]
    if nb[2] - nb[0] < 0.005 or nb[3] - nb[1] < 0.004:
        return None
    return nb


def field_crop(page: Image.Image, box: list[float], pad: float) -> Image.Image:
    return crop_norm(page, box, pad)
