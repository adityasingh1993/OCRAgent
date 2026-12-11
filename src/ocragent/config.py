"""Settings loading (YAML + local override + env)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class OpenAISettings(BaseModel):
    base_url: str = "http://localhost:11434/v1"
    primary_url: Optional[str] = None      # optional per-model server port override (e.g. mlx_vlm.server / vLLM)
    escalation_url: Optional[str] = None
    ocr_url: Optional[str] = None
    api_key: str = "local"
    timeout_s: float = 600
    fast_disable_thinking: bool = False


class ModelSettings(BaseModel):
    primary: str = "mlx-community/Qwen3.5-9B-8bit"
    escalation: Optional[str] = None
    ocr: Optional[str] = None
    ocr_prompt: str = "OCR:"


class ReadingSettings(BaseModel):
    structured_unknown_forms: bool = False
    translate_unknown_to_english: bool = True
    page_votes: int = 3
    page_chunk_size: int = 18
    crop_votes: int = 2
    sample_temperature: float = 0.4
    max_tokens_page: int = 6144
    max_tokens_unknown_page: int = 3072
    max_unknown_page_side: int = 2304
    max_tokens_crop: int = 512
    max_page_side: int = 2048
    crop_padding: float = 0.25
    grounding_coords: Literal["rel1000", "abs"] = "rel1000"


class DecisionSettings(BaseModel):
    max_collection_age_days: int | None = Field(default=30, ge=0)
    verified_min_share: float = 0.75
    verified_min_families: int = 2
    strict_checksums: bool = True
    category_min_confidence: dict[str, float] = Field(default_factory=dict)  # optional calibrated thresholds


class AdjudicatorSettings(BaseModel):
    strategy: Literal["ladder", "react", "whole_page_retry"] = "ladder"
    max_steps: int = 4
    whole_page_retry: bool = False
    printed_label_retry: bool = False

    @property
    def retry_enabled(self) -> bool:
        return self.printed_label_retry or self.whole_page_retry or self.strategy == "whole_page_retry"


class RegistrationSettings(BaseModel):
    min_inliers: int = 40
    min_inlier_ratio: float = 0.25


class OutputSettings(BaseModel):
    unknown_annotation_dir: str | None = None
    text_case: Literal["preserve", "upper", "title"] = "preserve"
    save_debug_crops: bool = False


class PathSettings(BaseModel):
    templates: str = "templates"
    master_schema: str = "schema/master_schema.yaml"


class Settings(BaseModel):
    backend: Literal["mlx", "openai"] = "mlx"
    openai: OpenAISettings = Field(default_factory=OpenAISettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    mode: Literal["fast", "accurate", "max"] = "max"
    reading: ReadingSettings = Field(default_factory=ReadingSettings)
    decision: DecisionSettings = Field(default_factory=DecisionSettings)
    adjudicator: AdjudicatorSettings = Field(default_factory=AdjudicatorSettings)
    registration: RegistrationSettings = Field(default_factory=RegistrationSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)
    paths: PathSettings = Field(default_factory=PathSettings)

    def resolve(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_settings(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Settings:
    data: dict = {}
    candidates = []
    if path:
        candidates.append(Path(path))
    else:
        candidates.append(PROJECT_ROOT / "config" / "settings.yaml")
        if os.environ.get("OCRAGENT_SETTINGS"):
            candidates.append(Path(os.environ["OCRAGENT_SETTINGS"]))
        candidates.append(PROJECT_ROOT / "config" / "settings.local.yaml")
    for c in candidates:
        if c.exists():
            data = _deep_merge(data, yaml.safe_load(c.read_text(encoding="utf-8")) or {})
    if overrides:
        data = _deep_merge(data, overrides)
    return Settings.model_validate(data)
