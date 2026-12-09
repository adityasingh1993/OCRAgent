"""Per-type normalisation and comparison keys.

`normalize(value, field, template)` returns (normalised_value, error_or_None).
`compare_key(norm_value, field)` returns a string used for voting / evaluation.
"""
from __future__ import annotations

import datetime as dt
import re
import unicodedata
from typing import Any

from ..templates.model import FieldSpec, FieldType, Template

_NULLS = {"", "null", "none", "n/a", "na", "-", "--", "—", "empty", "blank", "illegible", "?"}


def is_null(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, (list, tuple, set)):
        return len(v) == 0
    if isinstance(v, str):
        return v.strip().lower() in _NULLS
    return False


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


# ---------------------------------------------------------------- dates / times
def _expand_year(y: int, ndigits: int, today: dt.date) -> int:
    if ndigits == 4:
        return y
    pivot = (today.year % 100) + 1
    return 2000 + y if y <= pivot else 1900 + y


def parse_date(raw: str, fmt: str, today: dt.date | None = None) -> dt.date:
    """Parse a handwritten date according to the template format.

    fmt examples: MM/DD/YY, DD/MM/YY, DD.MM.YY, MMDDYY, DD/MM/YYYY. 4-digit years are
    accepted even when the format says YY.
    """
    today = today or dt.date.today()
    order = [t for t in re.findall(r"DD|MM|YYYY|YY", fmt.upper())]
    order = ["Y" if t.startswith("Y") else t for t in order]
    s = raw.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):  # already ISO
        return dt.date.fromisoformat(s)
    groups = re.findall(r"\d+", s)
    if len(groups) == 1:  # comb boxes: 050526 / 05052026
        g = groups[0]
        if len(g) == 6:
            groups = [g[0:2], g[2:4], g[4:6]]
        elif len(g) == 8:
            yi = order.index("Y")
            groups = ([g[0:4], g[4:6], g[6:8]] if yi == 0 else [g[0:2], g[2:4], g[4:8]])
        else:
            raise ValueError(f"cannot split date digits '{g}'")
    if len(groups) != 3:
        raise ValueError(f"date needs 3 parts, got '{raw}'")
    parts = dict(zip(order, groups))
    y_raw = parts["Y"]
    year = _expand_year(int(y_raw), 4 if len(y_raw) >= 3 else 2, today)
    return dt.date(year, int(parts["MM"]), int(parts["DD"]))


def parse_time(raw: str) -> str:
    s = raw.strip().lower().replace("h", ":").replace(".", ":")
    g = re.findall(r"\d+", s)
    if len(g) == 1:
        d = g[0]
        if len(d) in (3, 4):
            g = [d[:-2], d[-2:]]
        elif len(d) <= 2:
            g = [d, "0"]
        else:
            raise ValueError(f"bad time '{raw}'")
    hh, mm = int(g[0]), int(g[1])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(f"time out of range '{raw}'")
    return f"{hh:02d}:{mm:02d}"


# ---------------------------------------------------------------- choices
def _norm_label(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", strip_accents(str(s)).lower())


def match_option(v: Any, field: FieldSpec) -> str | None:
    if v is None:
        return None
    opt_vals = {o.value for o in field.options}
    # Yes/no choice fields: accept booleans and localized yes/no words (Sim/Não/Ja/Nein)
    if {"yes", "no"} <= opt_vals:
        if isinstance(v, bool):
            return "yes" if v else "no"
        sv = str(v).strip().lower()
        if sv in _TRUE:
            return "yes"
        if sv in _FALSE:
            return "no"
    nv = _norm_label(v)
    for o in field.options:
        if nv in (_norm_label(o.value), _norm_label(o.label)):
            return o.value
    for o in field.options:  # prefix / containment fallback
        nl = _norm_label(o.label)
        if nv and (nl.startswith(nv) or nv.startswith(nl)) and min(len(nv), len(nl)) >= 2:
            return o.value
    return None


_TRUE = {"true", "yes", "y", "1", "x", "checked", "marked", "ja", "sim", "s", "on"}
_FALSE = {"false", "no", "n", "0", "unchecked", "nein", "nao", "não", "off"}


def normalize(value: Any, field: FieldSpec, template: Template, text_case: str = "preserve") -> tuple[Any, str | None]:
    t = field.type
    if t == FieldType.checkbox:
        if isinstance(value, bool):
            return value, None
        if is_null(value):
            return False, None
        s = str(value).strip().lower()
        if s in _TRUE:
            return True, None
        if s in _FALSE:
            return False, None
        return None, f"not a checkbox value: {value!r}"
    if t == FieldType.multi_choice:
        items = value if isinstance(value, (list, tuple)) else re.split(r"[,;|]", str(value))
        out, bad = [], []
        for it in items:
            m = match_option(it, field)
            if m:
                out.append(m)
            elif not is_null(it):
                bad.append(str(it))
        out = sorted(set(out), key=field.option_values.index)
        return (out or None), (f"unknown option(s) {bad}" if bad else None)
    if t == FieldType.choice:
        if isinstance(value, (list, tuple)):
            vals = [v for v in value if match_option(v, field) or not is_null(v)]
            if len(vals) > 1:
                return None, f"multiple options marked {vals}"
            if not vals:
                return None, None
            value = vals[0]
        m = match_option(value, field)
        if m:
            return m, None
        return (None, None) if is_null(value) else (None, f"unknown option {value!r}")
    if is_null(value):
        return None, None

    s = re.sub(r"\s+", " ", str(value)).strip()
    if t == FieldType.date:
        try:
            return parse_date(s, field.format or template.date_format).isoformat(), None
        except Exception as e:
            return s, f"invalid date: {e}"
    if t == FieldType.time:
        try:
            return parse_time(s), None
        except Exception as e:
            return s, f"invalid time: {e}"
    if t in (FieldType.integer,):
        d = _digits(s)
        return (int(d), None) if d else (s, "not an integer")
    if t == FieldType.number:
        try:
            return float(s.replace(",", ".")), None
        except ValueError:
            return s, "not a number"
    if t == FieldType.phone:
        d = _digits(s)
        return (d, None) if d else (s, "no digits in phone")
    if t == FieldType.postcode:
        d = re.sub(r"[^0-9A-Za-z]", "", s).upper()
        return d, None
    if t == FieldType.state:
        return re.sub(r"\s+", "", s).upper().replace(".", ""), None
    if t == FieldType.id:
        return re.sub(r"\s+", "", s), None
    # text / name: collapse spaced single-character comb-box output like "F R A N K"
    if field.style == "comb":
        tokens = s.split(" ")
        if len(tokens) >= 3 and sum(len(tok) == 1 for tok in tokens) >= 0.8 * len(tokens):
            s = "".join(tokens)
    if text_case == "upper":
        s = s.upper()
    elif text_case == "title":
        s = s.title()
    return s, None


def compare_key(v: Any, field: FieldSpec) -> str:
    """Canonical string used to decide whether two readings agree."""
    if v is None or v == [] or v == "":
        return "∅"
    t = field.type
    if t == FieldType.checkbox:
        return "1" if v else "0"
    if isinstance(v, list):
        return "|".join(sorted(map(str, v)))
    if t in (FieldType.text, FieldType.name):
        return re.sub(r"[^a-z0-9]+", "", strip_accents(str(v)).lower().replace("ß", "ss"))
    if t in (FieldType.id, FieldType.postcode):
        return re.sub(r"[^A-Za-z0-9]", "", str(v)).upper()
    if t == FieldType.phone:
        return _digits(str(v))
    return str(v).strip().lower()
