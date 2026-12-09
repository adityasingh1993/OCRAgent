"""Prompt builders. Prompts are generated from the template, never hand-written per form."""
from __future__ import annotations

import json

from ..templates.model import CHOICES, FieldSpec, FieldType, Template

SYSTEM = (
    "You are a meticulous medical data-entry transcriber for newborn screening cards. "
    "You read handwriting exactly as written. You never guess, never invent values, never "
    "copy values between fields, and you output strict JSON."
)

_MARK_TEXT = {
    "x": "an X drawn in/over the box",
    "tick": "a tick/check mark",
    "fill": "a filled/shaded bubble or box",
    "circle": "the option circled by hand",
    "strikethrough": "the option's printed label struck through by hand (on THIS form that means SELECTED)",
}


def _field_line(f: FieldSpec, t: Template) -> dict:
    d: dict = {"key": f.key, "label": f.label, "type": f.type.value}
    if f.section:
        d["section"] = f.section
    if f.type == FieldType.date:
        d["format"] = f.format or t.date_format
    elif f.format:
        d["format"] = f.format
    if f.type in (FieldType.choice, FieldType.multi_choice):
        d["options"] = {o.value: o.label for o in f.options}
    if f.hint:
        d["hint"] = f.hint
    return d


def _mark_rules(t: Template) -> str:
    marks = "; ".join(_MARK_TEXT.get(m, m) for m in t.mark_semantics)
    rule = f"An option counts as selected if it has: {marks}."
    if "strikethrough" in t.mark_semantics:
        rule += ' Return the struck-through option as the selected value with "x": false. Apply cancellation rules only to non-option values.'
    return rule


def page_prompt(t: Template, fields: list[FieldSpec]) -> str:
    spec = "\n".join(json.dumps(_field_line(f, t), ensure_ascii=False) for f in fields)
    notes = "\n".join(f"- {n}" for n in t.layout_notes)
    return f"""Form: {t.name} ({t.country}, language {t.locale}).
{t.description or ''}
Layout notes:
{notes or '- (none)'}

{_mark_rules(t)}

Extract these fields (one JSON object per line: key, printed label, type, format/options):
{spec}

Rules:
1. Transcribe handwriting EXACTLY as written (keep spelling, digits, punctuation). Do not translate or correct.
2. For comb boxes (one character per box): join letters into normal words (no spaces between consecutive letter boxes; use a space only where an empty box separates words). Stop where handwriting ends—NEVER transcribe faint printed placeholder words inside boxes (e.g. LAST NAME, FIRST NAME, ADDRESS, CITY, FACILITY, #).
3. Dates/times: copy the digits as written including separators (e.g. "03/22/25", "050526", "14:23"). Do not reformat.
4. Overwritten/corrected value -> wrap as {{"v": <final value>, "c": true}}.
5. Completely crossed-out (cancelled) value with no replacement -> {{"v": null, "x": true}}.
6. Empty field (or choice row with NO option marked, or box containing only printed prompt text) -> null. NEVER shift a value from an adjacent line into an empty field.
7. choice -> option key string (or null if none marked); multi_choice -> list of marked option keys (or [] if none); checkbox -> true/false.
8. If uncertain about handwriting -> wrap as {{"v": <best reading>, "u": true}}.
9. Pre-printed serial/barcode numbers count as values ONLY for fields whose label asks for SN/serial/barcode.

Return COMPACT JSON mapping every listed key directly to its value (only use {{"v": ..., "c"|"x"|"u": true}} when rules 4, 5, or 8 apply):
{{"fields": {{"<key>": <value or null>, ...}}}}"""


def printed_label_prompt(t: Template, f: FieldSpec) -> str:
    spec = {"printed_label": f.label, "section": f.section, "field_type": f.type.value}
    if f.hint:
        spec["reading_hint"] = f.hint
    if f.format or f.type == FieldType.date:
        spec["format"] = f.format or t.date_format
    if f.type in CHOICES:
        spec["options"] = [o.label for o in f.options]
        rule = ("Use the exact printed option labels in selected_options, and set value to null. "
                "Inspect every option and count only a visible mark tied to this question. "
                "Use status blank when the target group is visibly unmarked. " + _mark_rules(t))
    else:
        rule = ("Copy only the visible handwritten value as a string and leave selected_options empty. "
                "Use status blank when the associated value area is visibly empty.")
    return (
        f"Find this label on the full {t.name} form ({t.locale}). Use layout and borders to find its own value.\n"
        f"{json.dumps(spec, ensure_ascii=False)}\n{rule}\n"
        "Use found only when there is visible evidence for the value. Use not_found if you cannot locate the label, "
        "or uncertain if you cannot read the value. Do not infer from another field. "
        "For a status other than found return null and an empty array. "
        'Return one JSON object only: {"status":"found|blank|not_found|uncertain","value":null,"selected_options":[]}.')


def whole_page_field_prompt(t: Template, f: FieldSpec) -> str:
    field = json.dumps(_field_line(f, t), ensure_ascii=False)
    marking = f"\n{_mark_rules(t)} Use the selected option key, list of keys, or checkbox boolean as appropriate." if f.type in CHOICES else ""
    return f"""Read only the specified field on this full {t.name} page ({t.locale}).
Field: {field}{marking}
Use the printed field label and section to identify the row. Ignore all other fields.
Copy the visible value exactly. Return null for a blank field and set "u" to true if the reading is uncertain.
Return one JSON object with only these keys: {{"v": <value or null>, "u": false, "c": false, "x": false}}.
Use "c" for a corrected value and "x" for a canceled value."""


def crop_prompt(t: Template, f: FieldSpec) -> str:
    d = _field_line(f, t)
    extra = ""
    if f.type in CHOICES:
        extra = "\n" + _mark_rules(t) + "\nReturn the option key (or list of option keys for multi_choice, true/false for checkbox, null if none marked)."
    if f.style == "comb":
        extra += ("\nThe value is written one character per box; read box by box, left to right, joining consecutive "
                  "letters into normal words without spaces between boxes. Ignore faint printed placeholder words.")
    target = "pre-printed value" if f.style == "printed" else "handwritten/marked value"
    cancellation = 'Fully crossed out -> null, "x": true.'
    if f.type in CHOICES and "strikethrough" in t.mark_semantics:
        cancellation = ""
    return f"""This image is a zoomed crop of ONE field from a {t.name} ({t.locale}).
Field: {json.dumps(d, ensure_ascii=False)}{extra}
The crop may include parts of neighbouring fields or printed labels; read ONLY the {target} for THIS field.
Transcribe exactly as written (dates/times: digits as written). Overwritten -> final value, "c": true.
{cancellation} Empty -> null. Unsure -> "u": true.
Return JSON: {{"v": <value or null>, "c": false, "x": false, "u": false}}"""


def locate_batch_prompt(t: Template, fields: list[FieldSpec], coords: str = "rel1000") -> str:
    where = "normalised to 0-1000 [x1, y1, x2, y2] (x right, y down)" if coords == "rel1000" else "in pixels [x1, y1, x2, y2]"
    layout = ("\nLayout notes:\n" + "\n".join(f"- {n}" for n in t.layout_notes)) if t.layout_notes else ""
    spec = "\n".join(json.dumps({"key": f.key, "label": f.label, "section": f.section}, ensure_ascii=False)
                     for f in fields)
    return f"""On this {t.name}, locate the bounding box where the value (or option boxes) for each listed field sits.{layout}
Fields:
{spec}
Include the full value area (all comb boxes / full handwriting line / all option boxes for that field) without neighbouring fields.
Return compact JSON with coordinates {where}:
{{"boxes": {{"<key>": [x1, y1, x2, y2], ...}}}}"""


def locate_prompt(t: Template, f: FieldSpec, coords: str = "rel1000") -> str:
    where = "normalised to 0-1000 (x right, y down)" if coords == "rel1000" else "in pixels"
    layout = (" " + " ".join(t.layout_notes)) if t.layout_notes else ""
    return f"""On this {t.name}, find the area where the value for the printed label "{f.label}"
(section: {f.section or 'n/a'}, field key {f.key}) is written or marked.{layout}
Include the whole value area (all comb boxes / the whole line / all option boxes) but not other fields.
Return JSON: {{"bbox_2d": [x1, y1, x2, y2]}} with coordinates {where}. If not present return {{"bbox_2d": null}}."""


def identify_prompt(candidates: list[Template]) -> str:
    lines = "\n".join(f'- "{t.id}": {t.name} ({t.country}); printed anchors: {t.identify.anchors}' for t in candidates)
    return f"""Which of these form templates is shown in the image? Also give the clockwise rotation (0, 90, 180, 270)
needed to make the form's main title upright.
{lines}
Return JSON: {{"template_id": "<id or unknown>", "title_text": "<main printed title>", "rotation": 0}}"""


def adjudicate_prompt(t: Template, f: FieldSpec, candidates: list[dict], problems: list[str], history: list[str],
                      tools: list[str]) -> str:
    return f"""You are resolving a disputed field on a {t.name} ({t.locale}).
Field: {json.dumps(_field_line(f, t), ensure_ascii=False)}
Candidate readings so far: {json.dumps(candidates, ensure_ascii=False)}
Problems: {problems or 'readers disagree'}
The attached image is the current crop of the field.
Previous steps: {history or 'none'}

Choose ONE action. Available tools: {tools}
- To use a tool: {{"thought": "...", "action": "<tool>", "args": {{...}}}}
- To finish:     {{"thought": "...", "action": "final", "args": {{"value": <value or null>, "confidence": 0.0-1.0}}}}
Only finish with confidence >= 0.9 if the handwriting clearly supports the value. Return JSON only."""
