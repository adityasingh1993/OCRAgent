"""Output contract (stable JSON for downstream data entry)."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

Status = Literal["verified", "low_confidence", "empty"]


class SourceReading(BaseModel):
    reader: str
    value: Any = None
    raw: Any = None


class FieldResult(BaseModel):
    key: str
    label: str
    type: str
    value: Any = None                      # normalised (ISO dates, HH:MM, digits for phones...)
    native_value: Any = None               # value in the form's native language/format (printed option label / raw text)
    raw: Any = None                        # as written (winning reading)
    status: Status = "low_confidence"
    confidence: float = 0.0                # heuristic score until calibrated on labelled data
    verification_eligible: bool | None = None  # passes verification rules before the category threshold
    alternatives: list[Any] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)   # overwritten, cancelled, checksum_failed, rule:...
    errors: list[str] = Field(default_factory=list)
    sources: list[SourceReading] = Field(default_factory=list)
    bbox: Optional[list[float]] = None     # normalised, in the (registered) page frame


class TemplateInfo(BaseModel):
    id: str
    version: int
    name: str
    match_method: str                      # registration | vlm | forced
    match_score: float = 0.0


class FormResult(BaseModel):
    file: str
    page: int
    status: Literal["ok", "has_low_confidence", "unknown_template", "error"]
    template: Optional[TemplateInfo] = None
    orientation_deg: int = 0
    registered: bool = False
    data: dict[str, Any] = Field(default_factory=dict)          # canonical key -> normalised value
    native_data: dict[str, Any] = Field(default_factory=dict)   # native printed label -> native value
    english_data: dict[str, dict[str, Any]] | None = None      # unknown form: field key -> translated label/value
    low_confidence_fields: list[str] = Field(default_factory=list)
    fields: dict[str, FieldResult] = Field(default_factory=dict)
    rule_violations: list[dict] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
