"""Readers produce Candidates for fields. Each reader belongs to a 'family'; agreement
across independent families is what earns `verified` status."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from ..llm import VLM
from ..templates.model import CHOICES, FieldSpec, FieldType, Template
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
def _chunk_fields(fields: list[FieldSpec], chunk_size: int) -> list[list[FieldSpec]]:
    if chunk_size <= 0 or len(fields) <= chunk_size:
        return [fields]
    n_chunks = (len(fields) + chunk_size - 1) // chunk_size
    step = (len(fields) + n_chunks - 1) // n_chunks
    return [fields[i:i + step] for i in range(0, len(fields), step)]


def read_page(vlm: VLM, page: Image.Image, t: Template, fields: list[FieldSpec], votes: int,
              temperature: float, max_tokens: int, max_side: int,
              chunk_size: int = 30) -> list[dict[str, Candidate]]:
    """Whole-page extraction, `votes` times. Splits large forms (>chunk_size fields) into balanced batches."""
    img = resize_max(page, max_side)
    chunks = _chunk_fields(fields, chunk_size)
    results = []
    for i in range(votes):
        temp = 0.0 if i == 0 else temperature
        vote: dict[str, Candidate] = {}
        for ci, chunk in enumerate(chunks):
            prompt = prompts.page_prompt(t, chunk)
            try:
                data = vlm.generate_json(prompt, [img], prompts.SYSTEM, max_tokens=max_tokens, temperature=temp)
            except Exception as e:
                log.warning("page read %d (chunk %d/%d) failed: %s", i, ci + 1, len(chunks), e)
                continue
            fdata = data.get("fields", data) if isinstance(data, dict) else {}
            for f in chunk:
                if f.key not in fdata:
                    continue
                item = fdata[f.key]
                if not (isinstance(item, dict) and "v" in item):
                    item = {"v": item}
                vote[f.key] = Candidate(
                    reader=f"page:{vlm.name}#{i}", family="page", raw=item.get("v"), weight=1.0 / votes,
                    corrected=_flag(item, "c"), cancelled=_flag(item, "x"), unsure=_flag(item, "u"),
                )
        if vote:
            results.append(vote)
    return results


def _printed_value(response: dict, f: FieldSpec):
    if response.get("status") != "found":
        return None
    if f.type not in CHOICES:
        value = response.get("value")
        return value if isinstance(value, str) and value.strip() else None
    selected = response.get("selected_options")
    if not isinstance(selected, list) or not selected:
        return None
    allowed = {o.label.casefold(): o.value for o in f.options}
    if any(not isinstance(label, str) or label.strip().casefold() not in allowed for label in selected):
        return None
    values = list(dict.fromkeys(allowed[label.strip().casefold()] for label in selected))
    if f.type == FieldType.multi_choice:
        return values
    return values[0] if len(values) == 1 else None


def read_field_on_page(vlm: VLM, page: Image.Image, t: Template, f: FieldSpec, max_tokens: int,
                       printed_label: bool = False) -> Candidate | None:
    prompt = prompts.printed_label_prompt(t, f) if printed_label else prompts.whole_page_field_prompt(t, f)
    try:
        response = vlm.generate_json(prompt, [page], prompts.SYSTEM,
                                     max_tokens=max_tokens, retries=0)
    except Exception as e:
        log.warning("whole-page field retry %s failed (%s)", f.key, type(e).__name__)
        return None
    if not isinstance(response, dict):
        return None
    if printed_label:
        value = _printed_value(response, f)
        return Candidate(f"field_retry:{vlm.name}#0", "field_retry", value) if value is not None else None
    if "v" not in response or response.keys() - {"v", "c", "x", "u"}:
        return None
    return Candidate(f"field_retry:{vlm.name}#0", "field_retry", response["v"],
                     corrected=_flag(response, "c"), cancelled=_flag(response, "x"), unsure=_flag(response, "u"))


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
def _norm_box(box: Any, coords: str, img_size: tuple[int, int]) -> list[float] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x0, y0, x1, y1 = map(float, box)
    except (TypeError, ValueError):
        return None
    if coords == "rel1000":
        nb = [x0 / 1000, y0 / 1000, x1 / 1000, y1 / 1000]
    else:
        w, h = img_size
        nb = [x0 / w, y0 / h, x1 / w, y1 / h]
    nb = [min(1.0, max(0.0, v)) for v in nb]
    if nb[0] > nb[2]:
        nb[0], nb[2] = nb[2], nb[0]
    if nb[1] > nb[3]:
        nb[1], nb[3] = nb[3], nb[1]
    bw, bh = nb[2] - nb[0], nb[3] - nb[1]
    if bw < 0.01 or bh < 0.008 or bw / bh > 30 or bh / bw > 30:
        return None
    return nb


def locate_field(vlm: VLM, page: Image.Image, t: Template, f: FieldSpec, coords: str, max_side: int
                 ) -> list[float] | None:
    """Ask the VLM for one field's value box. Returns normalised [x0,y0,x1,y1] or None."""
    img = resize_max(page, max_side)
    try:
        d = vlm.generate_json(prompts.locate_prompt(t, f, coords), [img], prompts.SYSTEM, max_tokens=512)
    except Exception as e:
        log.warning("locate %s failed: %s", f.key, e)
        return None
    if isinstance(d, list) and d:
        d = d[0]
    box = d.get("bbox_2d") if isinstance(d, dict) else None
    return _norm_box(box, coords, img.size)


def locate_fields_batch(vlm: VLM, page: Image.Image, t: Template, fields: list[FieldSpec], coords: str,
                        max_side: int, chunk_size: int = 18) -> dict[str, list[float]]:
    """Locate bounding boxes for multiple fields in batched calls (falls back to per-field on misses)."""
    if not fields:
        return {}
    img = resize_max(page, max_side)
    out: dict[str, list[float]] = {}
    for chunk in _chunk_fields(fields, chunk_size):
        try:
            d = vlm.generate_json(prompts.locate_batch_prompt(t, chunk, coords), [img], prompts.SYSTEM,
                                  max_tokens=1536)
            bmap = d.get("boxes", d) if isinstance(d, dict) else {}
            if isinstance(bmap, dict):
                for f in chunk:
                    nb = _norm_box(bmap.get(f.key), coords, img.size)
                    if nb:
                        out[f.key] = nb
        except Exception as e:
            log.warning("batch locate failed: %s", e)
    return out


def field_crop(page: Image.Image, box: list[float], pad: float) -> Image.Image:
    return crop_norm(page, box, pad)
