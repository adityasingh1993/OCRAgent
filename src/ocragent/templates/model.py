"""Template schema: one YAML file per form layout (region/hospital/version)."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class FieldType(str, Enum):
    text = "text"
    name = "name"
    date = "date"
    time = "time"
    integer = "integer"
    number = "number"
    phone = "phone"
    id = "id"
    postcode = "postcode"
    state = "state"
    choice = "choice"            # exactly one option
    multi_choice = "multi_choice"  # zero or more options
    checkbox = "checkbox"        # single box: true / false


TEXTUAL = {FieldType.text, FieldType.name, FieldType.id, FieldType.postcode, FieldType.state}
NUMERIC = {FieldType.integer, FieldType.number}
CHOICES = {FieldType.choice, FieldType.multi_choice, FieldType.checkbox}


class Option(BaseModel):
    value: str                   # canonical code written to JSON
    label: str                   # printed text on the form
    roi: Optional[list[float]] = None  # normalised [x0,y0,x1,y1] in reference image


class FieldSpec(BaseModel):
    key: str                     # canonical key from master schema, e.g. baby.last_name
    label: str                   # printed label (in form language)
    type: FieldType = FieldType.text
    section: Optional[str] = None
    format: Optional[str] = None  # e.g. MM/DD/YY, DD.MM.YY, MMDDYY, HH:MM
    hint: Optional[str] = None    # extra instructions for the reader
    required: bool = False
    validators: list[str] = Field(default_factory=list)  # cpf, cns, us_zip, br_cep, de_plz, us_state, br_uf
    range: Optional[list[float]] = None  # numeric plausibility [min, max]
    regex: Optional[str] = None
    lexicon: Optional[str] = None        # name of a lexicon file (lexicons/<name>.txt)
    style: Optional[str] = None          # free | comb | line | printed
    roi: Optional[list[float]] = None    # normalised [x0,y0,x1,y1] in reference image
    options: list[Option] = Field(default_factory=list)

    @field_validator("roi")
    @classmethod
    def _roi_ok(cls, v):
        if v is not None:
            if len(v) != 4 or not all(0 <= x <= 1.0001 for x in v) or v[0] >= v[2] or v[1] >= v[3]:
                raise ValueError(f"roi must be normalised [x0,y0,x1,y1], got {v}")
        return v

    @property
    def option_values(self) -> list[str]:
        return [o.value for o in self.options]


class Identify(BaseModel):
    anchors: list[str] = Field(default_factory=list)     # printed text unique to this form
    serial_regex: Optional[str] = None


class DropoutColor(BaseModel):
    """HSV range of printed ink to remove before reading (OpenCV H: 0-179)."""
    name: str
    h: list[int]                  # [h_min, h_max]; if h_min > h_max the range wraps (reds)
    s_min: int = 60
    v_min: int = 80


class Template(BaseModel):
    id: str
    version: int = 1
    name: str
    country: str
    locale: str
    date_format: str = "DD/MM/YY"
    phone_country: Optional[str] = None
    description: Optional[str] = None
    layout_notes: list[str] = Field(default_factory=list)   # given to the VLM
    mark_semantics: list[str] = Field(default_factory=lambda: ["x", "tick", "fill"])
    identify: Identify = Field(default_factory=Identify)
    reference_image: Optional[str] = None   # path relative to assets dir (git-ignored)
    dropout_colors: list[DropoutColor] = Field(default_factory=list)
    fields: list[FieldSpec]
    rules: list[str] = Field(default_factory=list)

    @property
    def uid(self) -> str:
        return f"{self.id}@v{self.version}"

    def field(self, key: str) -> FieldSpec:
        for f in self.fields:
            if f.key == key:
                return f
        raise KeyError(key)

    @field_validator("fields")
    @classmethod
    def _unique_keys(cls, v):
        seen = set()
        for f in v:
            if f.key in seen:
                raise ValueError(f"duplicate field key {f.key}")
            seen.add(f.key)
        return v
