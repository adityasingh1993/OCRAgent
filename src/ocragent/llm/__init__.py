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


def make_vlm(model_id: str, settings: Settings, base_url: str | None = None, *, disable_thinking: bool = False) -> VLM:
    if settings.backend == "mlx":
        from .mlx_backend import MLXVLM

        return MLXVLM(model_id)
    from .openai_compat import OpenAICompatVLM

    o = settings.openai
    return OpenAICompatVLM(model_id, base_url or o.base_url, o.api_key, o.timeout_s, disable_thinking=disable_thinking)


def build_models(settings: Settings) -> ModelSet:
    m, o = settings.models, settings.openai
    return ModelSet(
        primary=make_vlm(m.primary, settings, o.primary_url,
                         disable_thinking=settings.mode == "fast" and o.fast_disable_thinking),
        escalation=make_vlm(m.escalation, settings, o.escalation_url) if m.escalation else None,
        ocr=make_vlm(m.ocr, settings, o.ocr_url) if m.ocr else None,
        ocr_prompt=m.ocr_prompt,
    )


__all__ = ["VLM", "ModelSet", "make_vlm", "build_models", "parse_json_loose"]
