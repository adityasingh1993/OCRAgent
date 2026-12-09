"""Reconcile candidate readings into one FieldResult (vote + validate + status)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Any

from .config import Settings
from .output import FieldResult, SourceReading
from .readers.readers import Candidate
from .templates.model import CHOICES, FieldSpec, FieldType, Template
from .validate import CHECKSUM_VALIDATORS, compare_key, normalize, validate_field
from .validate.validators import NAME_DIGIT_ERROR

EMPTY = "∅"


def _bounded_votes(cands: list[Candidate], s: Settings) -> list[Candidate]:
    """Keep one page budget and one close-up budget per model, even after ReAct loops."""
    primary = s.models.primary
    escalation = s.models.escalation or primary
    buckets = {
        "page": ("page", primary), "crop": ("detail", primary),
        "escalation": ("detail", escalation), "agent": ("detail", escalation),
        "ocr": ("detail" if s.models.ocr in (primary, escalation) else "ocr", s.models.ocr),
    }
    totals = defaultdict(float)
    for c in cands:
        if c.family in buckets:
            totals[buckets[c.family]] += c.weight
    out = []
    for c in cands:
        if c.family not in buckets:
            out.append(c)
            continue
        bucket = buckets[c.family]
        cap = 0.8 if bucket[0] == "ocr" else 1.0
        family = c.family
        if bucket[0] == "detail":
            family = "crop" if bucket[1] == primary else "escalation"
        out.append(replace(c, family=family, weight=c.weight * cap / max(totals[bucket], cap)))
    return out


def _is_cancelled(c: Candidate, f: FieldSpec, t: Template) -> bool:
    if c.raw not in (None, "", []) and (c.corrected or (f.type in CHOICES and "strikethrough" in t.mark_semantics)):
        return False
    return c.cancelled


def reconcile(f: FieldSpec, cands: list[Candidate], t: Template, s: Settings) -> FieldResult:
    res = FieldResult(key=f.key, label=f.label, type=f.type.value)
    res.verification_eligible = False
    if not cands:
        res.errors.append("no reader produced a value")
        return res

    groups: dict[str, dict] = defaultdict(lambda: {"w": 0.0, "fams": set(), "cands": [], "norm": None, "err": None})
    total_w = 0.0
    preferred = None
    crop_keys = set()
    for original, c in zip(cands, _bounded_votes(cands, s)):
        if _is_cancelled(c, f, t):
            nv, err = (False if f.type == FieldType.checkbox else None), None
        else:
            nv, err = normalize(c.raw, f, t, s.output.text_case)
        key = compare_key(nv, f) if err is None or nv is not None else compare_key(c.raw, f)
        g = groups[key]
        if (f.type in CHOICES and c.family == "marks" and c.meta.get("decisive")
                and nv is not None and not err):
            preferred = key
        g["w"] += c.weight
        if original.family == "crop":
            crop_keys.add(key)
        # Same-model follow-ups may influence the value, but cannot stand in
        # for a corroborating direct crop when it disagrees with the page.
        if c.family != "crop" or original.family == "crop":
            g["fams"].add(c.family)
        g["cands"].append(c)
        if g["norm"] is None or (g["err"] and not err):
            g["norm"], g["err"] = nv, err
        total_w += c.weight
        res.sources.append(SourceReading(reader=c.reader, value=nv, raw=c.raw))

    for k, g in groups.items():
        verrs = validate_field(g["norm"], f) if g["err"] is None else [g["err"]]
        g["valid"] = (g["err"] is None) and (len(verrs) == 0)

    def rank(item):
        k, g = item
        # Prefer valid readings, then decisive marks, weighted agreement and family count.
        # Boxed identifiers benefit from the larger individual digits in the crop.
        boxed = (f.style == "comb" and f.type in (FieldType.id, FieldType.postcode)
                 and k != EMPTY and crop_keys == {k})
        return (g["valid"], k == preferred, round(g["w"], 6), len(g["fams"]), k != EMPTY, boxed)

    ordered = sorted(groups.items(), key=rank, reverse=True)
    win_key, win = ordered[0]
    if win_key == preferred and win["valid"]:
        res.flags.append("decisive_mark")
    share = win["w"] / total_w if total_w else 0.0
    fams = win["fams"]

    res.value = win["norm"]
    res.raw = next((c.raw for c in win["cands"] if c.raw is not None), None)
    res.alternatives = [g["norm"] if g["norm"] is not None else None for k, g in ordered[1:]]

    if any(c.corrected for c in win["cands"]):
        res.flags.append("overwritten")
    if any(_is_cancelled(c, f, t) for c in win["cands"]):
        res.flags.append("cancelled")
    unsure = sum(c.weight for c in win["cands"] if c.unsure) > 0.5 * win["w"]
    if unsure:
        res.flags.append("reader_unsure")

    if win["err"]:
        res.errors.append(win["err"])
    verrs = validate_field(res.value, f)
    res.errors.extend(verrs)
    checksum_failed = any(v in CHECKSUM_VALIDATORS for v in f.validators) and any("checksum" in e for e in verrs)
    if checksum_failed:
        res.flags.append("checksum_failed")

    d = s.decision
    is_empty = win_key == EMPTY or (f.type == FieldType.checkbox and res.value is False and len(groups) == 1)
    fam_factor = min(1.0, len(fams) / max(1, d.verified_min_families))
    conf = share * (fam_factor if not is_empty else 1.0)
    blocking_errors = [e for e in res.errors if not ("checksum" in e and not d.strict_checksums)]
    if blocking_errors:
        conf *= 0.5
    if unsure:
        conf *= 0.8
    res.confidence = round(conf, 3)

    if is_empty and f.type != FieldType.checkbox:
        n_page = sum(1 for c in cands if c.family == "page")
        res.status = "empty" if (share >= 0.999 and (n_page >= 2 or len(fams) >= 2)) else "low_confidence"
        if res.status == "empty" and f.required:
            res.status = "low_confidence"
    else:
        from .eval.calibrate import field_category

        regular_vote = (share >= d.verified_min_share and res.confidence >= d.verified_min_share
                        and len(fams) >= d.verified_min_families and not unsure)
        unanimous_checkbox = f.type == FieldType.checkbox and share >= 0.999 and len(cands) >= 2
        res.verification_eligible = not blocking_errors and (regular_vote or unanimous_checkbox)
        category_threshold = d.category_min_confidence.get(field_category(f.type), 0.0)
        if res.verification_eligible and res.confidence >= category_threshold:
            res.status = "verified"
    if f.type == FieldType.date and sum(k != EMPTY and g["valid"] for k, g in ordered) > 1:
        res.flags.append("disputed_date")
        res.status = "low_confidence"
        res.verification_eligible = False
    if NAME_DIGIT_ERROR in verrs:
        res.value = None
    return res
