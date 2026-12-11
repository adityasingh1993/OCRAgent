"""End-to-end extraction pipeline (deterministic DAG + bounded agentic adjudication)."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from PIL import Image

from . import __version__
from .agents.adjudicator import ReActAdjudicator, ladder, retry_whole_page_field
from .agents import unknown_form
from .agents.english import translate_fields
from .annotation_log import LoggedReader, PageLog
from .config import Settings
from .identify import identify
from .io import PageImage, load_document
from .llm import ModelSet, build_models
from .output import FieldResult, FormResult, TemplateInfo
from .readers import prompts
from .readers.readers import Candidate, field_crop, locate_field, locate_fields_batch, read_crop, read_ocr, read_page
from .reconcile import reconcile
from .templates import CHOICES, FieldSpec, FieldType, Template, TemplateRegistry
from .validate import check_rules
from .vision.image_ops import apply_dropout, ink_ratio, normalize_page, resize_max, rotate_k90
from .vision.marks import read_marks

log = logging.getLogger(__name__)


_BOOL_LOCALE = {
    "de": ("Ja", "Nein"),
    "pt": ("Sim", "Não"),
    "es": ("Sí", "No"),
    "fr": ("Oui", "Non"),
    "en": ("Yes", "No"),
}


def native_value_for(r: FieldResult, f: FieldSpec, t: Template) -> Any:
    """Format a reconciled field's value in the form's native language & printed option labels."""
    if r.value is None:
        return None
    if f.type == FieldType.choice:
        lbl = {o.value: o.label for o in f.options}
        return lbl.get(r.value, r.value)
    if f.type == FieldType.multi_choice and isinstance(r.value, list):
        lbl = {o.value: o.label for o in f.options}
        return [lbl.get(v, v) for v in r.value]
    if f.type == FieldType.checkbox and isinstance(r.value, bool):
        lang = (t.locale or "en").split("-", 1)[0].lower()
        yes_s, no_s = _BOOL_LOCALE.get(lang, ("Yes", "No"))
        return yes_s if r.value else no_s
    # Dates, times, phones, text, names, numbers: preserve native as-written text when available
    return r.raw if r.raw not in (None, "") else r.value


def build_native_data(fields: list[FieldSpec], results: dict[str, FieldResult], t: Template) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields:
        r = results[f.key]
        nv = native_value_for(r, f, t)
        r.native_value = nv
        nkey = f.label
        if nkey in out:
            nkey = f"{f.section} - {f.label}" if f.section else f"{f.label} ({f.key})"
        out[nkey] = nv
    return out


class Pipeline:
    def __init__(self, settings: Settings, models: ModelSet | None = None, registry: TemplateRegistry | None = None):
        self.s = settings
        self.models = models or build_models(settings)
        self.registry = registry or TemplateRegistry(settings.resolve(settings.paths.templates),
                                                     settings.resolve("assets"))

    # ------------------------------------------------------------------ public
    def process_file(self, path: str | Path, template_id: str | None = None) -> list[FormResult]:
        self.registry.maybe_reload()
        try:
            pages = load_document(path)
        except Exception as e:
            return [FormResult(file=str(path), page=0, status="error", error=f"load failed: {e}")]
        return [self.process_page(p, template_id) for p in pages]

    def process_page(self, pg: PageImage, template_id: str | None = None) -> FormResult:
        t0 = time.time()
        timings: dict[str, float] = {}
        try:
            return self._process(pg, template_id, timings, t0)
        except Exception as e:  # never crash a batch
            log.exception("failed on %s", pg.id)
            return FormResult(file=pg.source, page=pg.page_no, status="error", error=repr(e))

    # ------------------------------------------------------------------ core
    def _process(self, pg: PageImage, template_id: str | None, timings: dict, t0: float) -> FormResult:
        s = self.s
        m = self.models
        if s.mode == "fast":  # fast mode uses primary model only (single whole-page pass)
            m = ModelSet(self.models.primary, None, None, self.models.ocr_prompt)
        page = normalize_page(pg.image)

        tic = time.time()
        ident = identify(page, self.registry, m.primary, s, template_id)
        timings["identify"] = time.time() - tic
        if ident.template is None:
            return self._generic(pg, page, ident, timings, t0)
        t = ident.template

        registered = bool(ident.registration and ident.registration.ok)
        work = ident.registration.warped if registered else rotate_k90(page, ident.rotation_ccw)

        fields = t.fields
        cands: dict[str, list[Candidate]] = {f.key: [] for f in fields}
        boxes: dict[str, list[float] | None] = {f.key: (f.roi if registered else None) for f in fields}

        # 1) whole-page reads
        tic = time.time()
        votes = 1 if s.mode == "fast" else max(1, s.reading.page_votes)
        for vote in read_page(m.primary, work, t, fields, votes, s.reading.sample_temperature,
                              s.reading.max_tokens_page, s.reading.max_page_side,
                              chunk_size=s.reading.page_chunk_size):
            for k, c in vote.items():
                cands[k].append(c)
        timings["page_read"] = time.time() - tic

        # 2) ONNX CNN / CV mark reading & empty-ink detection where ROIs are known
        ref_img = None
        if registered:
            ref_path = self.registry.reference_path(t)
            ref_img = Image.open(ref_path).convert("RGB") if ref_path else None
            for f in fields:
                if f.type in CHOICES:
                    mr = read_marks(work, f, t.dropout_colors, mark_semantics=t.mark_semantics, reference=ref_img)
                    if mr:
                        val: Any = mr.selected if f.type == FieldType.multi_choice else (mr.selected[0] if mr.selected else None)
                        if f.type == FieldType.checkbox:
                            val = mr.selected == ["true"]
                        w = (0.85 if mr.confident else 0.45) if mr.method in ("cnn", "ref_diff") else (0.75 if mr.confident else 0.3)
                        if s.mode == "fast" and mr.confident and mr.method in ("cnn", "ref_diff"):
                            # Prefer a decisive read of the registered option boxes over a single page guess.
                            w = 1.15
                        decisive = (mr.confident and mr.method in ("cnn", "ref_diff")
                                    and bool(mr.selected) and val not in (False, None)
                                    and all(o.roi for o in f.options))
                        cands[f.key].append(Candidate(f"marks:{mr.method}", "marks", val, weight=w,
                                                      meta={"scores": mr.scores, "probs": mr.class_probs,
                                                            "decisive": decisive}))
                elif f.roi and f.style != "printed":
                    chk_crop = field_crop(work, f.roi, 0.0)
                    if t.dropout_colors and not pg.bilevel:
                        chk_crop = apply_dropout(chk_crop, t.dropout_colors)
                    if ink_ratio(chk_crop) < 0.002:
                        cands[f.key].append(Candidate("ink:cv", "ink", None, weight=0.85))

        results = {f.key: reconcile(f, cands[f.key], t, s) for f in fields}

        # 3) crop verification
        if s.mode != "fast":
            tic = time.time()
            need_fields = [
                f for f in fields
                if results[f.key].status == "low_confidence"
                or (s.mode == "max" and results[f.key].status != "empty")
            ]
            unlocated = [f for f in need_fields if not boxes.get(f.key)]
            if unlocated:
                located = locate_fields_batch(m.primary, work, t, unlocated, s.reading.grounding_coords,
                                              s.reading.max_page_side, chunk_size=s.reading.page_chunk_size)
                boxes.update(located)
            for f in need_fields:
                crop_w = 1.0 if (registered and f.roi) else 0.75
                crop_pad = s.reading.crop_padding if (registered and f.roi) else max(s.reading.crop_padding, 0.4)
                box = boxes[f.key] or locate_field(m.primary, work, t, f, s.reading.grounding_coords,
                                                   s.reading.max_page_side)
                if not box:
                    continue
                boxes[f.key] = box
                crop = field_crop(work, box, crop_pad)
                use_dropout = bool(t.dropout_colors and not pg.bilevel and f.type not in CHOICES and f.style != "printed")
                read_img = apply_dropout(crop, t.dropout_colors) if use_dropout else crop
                cands[f.key] += read_crop(m.primary, read_img, t, f, "crop", s.reading.crop_votes,
                                          s.reading.sample_temperature, s.reading.max_tokens_crop, weight=crop_w)
                if m.ocr and f.type not in CHOICES:
                    cands[f.key] += read_ocr(m.ocr, read_img, f, m.ocr_prompt)
                results[f.key] = reconcile(f, cands[f.key], t, s)
                results[f.key].bbox = box
            timings["crop_verify"] = time.time() - tic

            # 4) adjudication of remaining disputes (escalate when a larger model exists or ROIs are registered)
            tic = time.time()
            if m.escalation is not None or registered:
                for f in fields:
                    r = results[f.key]
                    if r.status != "low_confidence" or not boxes.get(f.key) or "decisive_mark" in r.flags:
                        continue
                    if s.adjudicator.strategy == "react":
                        extra = ReActAdjudicator(work, boxes[f.key], t, f, m, s).run(cands[f.key], r.errors)
                    else:
                        extra = ladder(work, boxes[f.key], t, f, m, s)
                    cands[f.key] += extra
                    results[f.key] = reconcile(f, cands[f.key], t, s)
                    results[f.key].bbox = boxes[f.key]
            timings["adjudicate"] = time.time() - tic

        # 5) cross-field rules (flag, never auto-fix)
        values = {k: r.value for k, r in results.items()}
        violations = check_rules(values, t, s.decision.max_collection_age_days)
        if s.adjudicator.retry_enabled:
            tic = time.time()
            rule_fields = {key for violation in violations for key in violation["fields"]}
            retry_fields = [f for f in fields if "decisive_mark" not in results[f.key].flags
                            and (results[f.key].status == "low_confidence" or f.key in rule_fields)]
            if retry_fields:
                retry_image = resize_max(work, s.reading.max_page_side)
                with m.primary.cache_image(retry_image):
                    for f in retry_fields:
                        results[f.key] = retry_whole_page_field(
                            retry_image, t, f, m.primary, s, results[f.key], aligned=work, reference=ref_img)
                values = {k: r.value for k, r in results.items()}
                violations = check_rules(values, t, s.decision.max_collection_age_days)
            timings["whole_page_retry"] = time.time() - tic
        for v in violations:
            for k in v["fields"]:
                results[k].flags.append(f"rule:{v['rule']}")
                results[k].status = "low_confidence"
                results[k].verification_eligible = False

        native_data = build_native_data(fields, results, t)
        low = [k for k, r in results.items() if r.status == "low_confidence"]
        timings["total"] = time.time() - t0
        return FormResult(
            file=pg.source, page=pg.page_no,
            status="has_low_confidence" if low else "ok",
            template=TemplateInfo(id=t.id, version=t.version, name=t.name, match_method=ident.method,
                                  match_score=round(ident.score, 3)),
            orientation_deg=ident.registration.rotation if registered else ident.rotation_ccw,
            registered=registered,
            data={k: r.value for k, r in results.items()},
            native_data=native_data,
            low_confidence_fields=low,
            fields=results,
            rule_violations=violations,
            meta=self._meta(timings),
        )

    # ------------------------------------------------------------------ unknown template
    def _generic(self, pg: PageImage, page: Image.Image, ident, timings, t0) -> FormResult:
        work = rotate_k90(page, ident.rotation_ccw)
        model = self.models.primary
        page_log = None
        directory = self.s.output.unknown_annotation_dir
        if directory:
            try:
                page_log = PageLog(self.s.resolve(directory), pg.source, pg.page_no, work)
                model = LoggedReader(model, page_log)
            except OSError as exc:
                log.warning("Could not start annotation log: %s", exc)
        result = self._read_generic(pg, work, ident, timings, t0, model)
        if self.s.reading.translate_unknown_to_english and result.fields:
            started = time.monotonic()
            translate_fields(result, model, self.s.reading.max_tokens_unknown_page)
            result.meta["timings_s"]["english_translation"] = round(time.monotonic() - started, 2)
            result.meta["timings_s"]["total"] = round(time.time() - t0, 2)
        if page_log is not None:
            try:
                result.meta["annotation_review"] = page_log.finish(result)
            except OSError as exc:
                log.warning("Could not finish annotation log: %s", exc)
        return result

    def _read_generic(self, pg, work, ident, timings, t0, model) -> FormResult:
        prompt = ("Extract every printed label and its handwritten/marked value from this form. "
                  "Transcribe exactly; empty -> null. Return JSON: {\"pairs\": [{\"label\": ..., \"value\": ...}]}")
        image = resize_max(work, self.s.reading.max_page_side)
        extra = {"title_text": ident.title_text}
        system = prompts.SYSTEM
        if self.s.reading.structured_unknown_forms:
            system = unknown_form.SYSTEM
            try:
                args = (model, image, ident.title_text)
                try:
                    kind, data, fields = unknown_form.read_populated(
                        model, resize_max(work, self.s.reading.max_unknown_page_side),
                        ident.title_text, self.s.reading.max_tokens_unknown_page)
                except (ValueError, TypeError) as exc:
                    log.warning("Section or table layout invalid, retrying original reader: %s", exc)
                    kind, data, fields = unknown_form.read_unknown(*args, self.s.reading.max_tokens_page)
                    extra["source_layout_retry"] = True
            except Exception as exc:
                log.warning("Structured unknown reader failed, using label pairs: %s", exc)
                extra["unknown_reader"] = "label_pair_fallback"
                prompt = ("Transcribe printed and handwritten label-value pairs exactly, including table entries. "
                          'Return {"pairs":[{"label":"...","value":"..."}]}.')
            else:
                timings["total"] = time.time() - t0
                return FormResult(file=pg.source, page=pg.page_no, status="unknown_template",
                                  orientation_deg=ident.rotation_ccw, data=data, native_data=data,
                                  low_confidence_fields=list(fields), fields=fields,
                                  meta=self._meta(timings) | extra | {"unknown_reader": kind})
        fields: dict[str, FieldResult] = {}
        try:
            d = model.generate_json(prompt, [image], system, max_tokens=self.s.reading.max_tokens_page)
            for i, p in enumerate(d.get("pairs", []) if isinstance(d, dict) else []):
                key = f"generic.{i:03d}"
                fields[key] = FieldResult(key=key, label=str(p.get("label")), type="text", value=p.get("value"),
                                          raw=p.get("value"), status="low_confidence", flags=["unknown_template"])
        except Exception as e:
            log.warning("generic extraction failed: %s", e)
        timings["total"] = time.time() - t0
        if self.s.reading.structured_unknown_forms and not fields:
            return FormResult(file=pg.source, page=pg.page_no, status="error",
                              error="Unknown-form readers returned no usable fields",
                              orientation_deg=ident.rotation_ccw, meta=self._meta(timings) | extra)
        return FormResult(file=pg.source, page=pg.page_no, status="unknown_template",
                          orientation_deg=ident.rotation_ccw,
                          data={f.label: f.value for f in fields.values()},
                          native_data={f.label: f.value for f in fields.values()},
                          low_confidence_fields=list(fields), fields=fields,
                          meta=self._meta(timings) | extra)

    def _meta(self, timings: dict) -> dict:
        m = self.s.models
        return {
            "pipeline_version": __version__, "mode": self.s.mode, "backend": self.s.backend,
            "models": {"primary": m.primary, "escalation": m.escalation, "ocr": m.ocr},
            "adjudicator": "react" if self.s.adjudicator.strategy == "react" else "ladder",
            "whole_page_retry": self.s.adjudicator.retry_enabled,
            "printed_label_retry": self.s.adjudicator.printed_label_retry,
            "timings_s": {k: round(v, 2) for k, v in timings.items()},
        }
