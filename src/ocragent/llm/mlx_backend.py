"""In-process Apple Silicon backend using mlx-vlm.

Models are loaded lazily and cached, so primary / escalation / OCR models can share
one process (all fit in 64 GB unified memory).
"""
from __future__ import annotations

import os
import tempfile
import threading
from typing import Any

from PIL import Image

from .base import VLM, strip_thinking

_CACHE: dict[str, tuple[Any, Any, Any]] = {}
_LOCK = threading.Lock()


def _load(model_id: str):
    with _LOCK:
        if model_id not in _CACHE:
            from mlx_vlm import load  # type: ignore
            from mlx_vlm.utils import load_config  # type: ignore

            model, processor = load(model_id)
            try:
                config = load_config(model_id)
            except Exception:
                config = getattr(model, "config", None)
            _CACHE[model_id] = (model, processor, config)
        return _CACHE[model_id]


class MLXVLM(VLM):
    def __init__(self, model: str):
        self.name = model
        self.model_id = model

    def generate(self, prompt, images=None, system=None, max_tokens=512, temperature=0.0, json_mode=False) -> str:
        from mlx_vlm import generate  # type: ignore
        from mlx_vlm.prompt_utils import apply_chat_template  # type: ignore

        model, processor, config = _load(self.model_id)
        images = images or []
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        if json_mode:
            full_prompt += "\n\nRespond with JSON only."
        formatted = apply_chat_template(processor, config, full_prompt, num_images=len(images))

        tmp_paths = []
        try:
            for img in images:  # mlx-vlm is most robust with file paths
                fd, p = tempfile.mkstemp(suffix=".png")
                os.close(fd)
                img.save(p)
                tmp_paths.append(p)
            kwargs = dict(max_tokens=max_tokens, verbose=False)
            if temperature and temperature > 0:
                kwargs["temperature"] = temperature
            else:
                kwargs["temperature"] = 0.0
            out = generate(model, processor, formatted, tmp_paths or None, **kwargs)
        finally:
            for p in tmp_paths:
                try:
                    os.remove(p)
                except OSError:
                    pass
        # mlx-vlm returns str (old) or GenerationResult with .text (new)
        raw = getattr(out, "text", out) if not isinstance(out, str) else out
        return strip_thinking(raw or "")
