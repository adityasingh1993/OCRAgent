"""Field validators (checksums, formats, ranges) and cross-field rules."""
from __future__ import annotations

import datetime as dt
import re
from typing import Any, Callable

from ..templates.model import FieldSpec, FieldType, Template

US_STATES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC "
                "ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC PR GU VI AS MP".split())
BR_UF = set("AC AL AP AM BA CE DF ES GO MA MT MS MG PA PB PR PE PI RJ RN RS RO RR SC SP SE TO".split())


def cpf_valid(v: str) -> bool:
    d = re.sub(r"\D", "", str(v))
    if len(d) != 11 or d == d[0] * 11:
        return False
    nums = list(map(int, d))
    for n in (9, 10):
        s = sum(nums[i] * (n + 1 - i) for i in range(n))
        check = (s * 10) % 11 % 10
        if check != nums[n]:
            return False
    return True


def cns_valid(v: str) -> bool:
    """Cartão Nacional de Saúde (15 digits): weighted sum (15..1) % 11 == 0."""
    d = re.sub(r"\D", "", str(v))
    if len(d) != 15 or d[0] not in "12789":
        return False
    return sum(int(c) * (15 - i) for i, c in enumerate(d)) % 11 == 0


def _len_digits(v, lo, hi) -> bool:
    n = len(re.sub(r"\D", "", str(v)))
    return lo <= n <= hi


VALIDATORS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "cpf": (cpf_valid, "CPF checksum failed"),
    "cns": (cns_valid, "CNS (Cartão SUS) checksum failed"),
    "us_zip": (lambda v: bool(re.fullmatch(r"\d{5}(\d{4})?", str(v))), "not a US ZIP"),
    "br_cep": (lambda v: bool(re.fullmatch(r"\d{8}", str(v))), "not a CEP (8 digits)"),
    "de_plz": (lambda v: bool(re.fullmatch(r"\d{5}", str(v))), "not a PLZ (5 digits)"),
    "us_state": (lambda v: str(v).upper() in US_STATES, "unknown US state"),
    "br_uf": (lambda v: str(v).upper() in BR_UF, "unknown Brazilian UF"),
    "us_phone": (lambda v: _len_digits(v, 10, 11), "US phone must have 10 digits"),
    "br_phone": (lambda v: _len_digits(v, 8, 13), "BR phone must have 8-13 digits"),
    "de_phone": (lambda v: _len_digits(v, 6, 15), "DE phone must have 6-15 digits"),
}

CHECKSUM_VALIDATORS = {"cpf", "cns"}
NAME_DIGIT_ERROR = "name contains digits (possible OCR error or field shift)"


def validate_field(value: Any, field: FieldSpec, today: dt.date | None = None) -> list[str]:
    """Return a list of error messages ([] = OK). `value` is already normalised."""
    if value is None or value == [] or (field.type == FieldType.checkbox and value is False):
        return ["required field is empty"] if field.required and field.type != FieldType.checkbox else []
    errs = []
    for name in field.validators:
        fn, msg = VALIDATORS.get(name, (None, None))
        if fn is None:
            errs.append(f"unknown validator {name}")
        elif not fn(value):
            errs.append(msg)
    if field.regex and isinstance(value, str) and not re.fullmatch(field.regex, value):
        errs.append(f"does not match pattern {field.regex}")
    if field.range and isinstance(value, (int, float)):
        lo, hi = field.range
        if not (lo <= value <= hi):
            errs.append(f"out of plausible range [{lo}, {hi}]")
    if field.type == FieldType.name and isinstance(value, str) and any(char.isdigit() for char in value):
        errs.append(NAME_DIGIT_ERROR)
    if field.type == FieldType.date and isinstance(value, str):
        try:
            d = dt.date.fromisoformat(value)
            today = today or dt.date.today()
            if d > today + dt.timedelta(days=1):
                errs.append("date is in the future")
            if d.year < 1900:
                errs.append("date before 1900")
        except ValueError:
            pass  # normaliser already reported
    return errs


_RULE = re.compile(r"^\s*([\w.]+)\s*(>=|<=|==|!=|>|<)\s*([\w.]+)\s*$")
_OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, "==": lambda a, b: a == b,
        "!=": lambda a, b: a != b, ">": lambda a, b: a > b, "<": lambda a, b: a < b}


def check_rules(values: dict[str, Any], template: Template, max_collection_age_days: int | None = None) -> list[dict]:
    """Evaluate `a OP b` rules on normalised values. Skips rules with missing operands."""
    out = []
    birth, collection = "baby.birth_date", "specimen.collection_date"
    if max_collection_age_days is not None and values.get(birth) and values.get(collection):
        try:
            age = (dt.date.fromisoformat(values[collection]) - dt.date.fromisoformat(values[birth])).days
        except (TypeError, ValueError):
            pass  # malformed dates are handled by field validation
        else:
            if age > max_collection_age_days:
                out.append({"rule": "collection_age_days", "fields": [birth, collection],
                            "error": f"Collection {age} days after birth exceeds review limit of {max_collection_age_days}"})
    for rule in template.rules:
        m = _RULE.match(rule)
        if not m:
            out.append({"rule": rule, "fields": [], "error": "unparseable rule"})
            continue
        a, op, b = m.groups()
        va = values.get(a)
        vb = values.get(b) if b in values else _literal(b)
        if va is None or vb is None:
            continue
        try:
            if not _OPS[op](va, vb):
                out.append({"rule": rule, "fields": [k for k in (a, b) if k in values], "error": "rule violated"})
        except TypeError:
            continue
    return out


def _literal(s: str):
    try:
        return float(s)
    except ValueError:
        return None
