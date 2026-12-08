from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..config import Settings
from .base import VLM, parse_json_loose


@dataclass
class ModelSet:
    primary: VLM
    escalation: Optional[VLM]
    ocr: Optional[VLM]
    ocr_prompt: str = "OCR:"


def make_vlm(model_id: str, settings: Settings) -> VLM:
    if settings.backend == "mlx":
        from .mlx_backend import MLXVLM

        return MLXVLM(model_id)
    from .openai_compat import OpenAICompatVLM

    o = settings.openai
    return OpenAICompatVLM(model_id, o.base_url, o.api_key, o.timeout_s)


def build_models(settings: Settings) -> ModelSet:
    m = settings.models
    return ModelSet(
        primary=make_vlm(m.primary, settings),
        escalation=make_vlm(m.escalation, settings) if m.escalation else None,
        ocr=make_vlm(m.ocr, settings) if m.ocr else None,
        ocr_prompt=m.ocr_prompt,
    )


__all__ = ["VLM", "ModelSet", "make_vlm", "build_models", "parse_json_loose"]
