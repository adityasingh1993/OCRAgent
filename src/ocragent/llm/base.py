"""Backend-agnostic VLM client interface."""
from __future__ import annotations

import base64
import io
import json
import re
from abc import ABC, abstractmethod
from contextlib import nullcontext
from typing import Any

from PIL import Image


class VLM(ABC):
    """A vision-language model that maps (images, prompt) -> text."""

    name: str

    def cache_image(self, image: Image.Image):
        """Scope reuse of a prepared image to a batch of requests."""
        return nullcontext()

    @abstractmethod
    def generate(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str: ...

    def generate_json(self, prompt: str, images=None, system=None, max_tokens=512, temperature=0.0,
                      retries: int = 1) -> Any:
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            text = self.generate(prompt, images, system, max_tokens, temperature if attempt == 0 else max(temperature, 0.2),
                                 json_mode=True)
            try:
                return parse_json_loose(text)
            except ValueError as e:
                last_err = e
        raise ValueError(f"{self.name}: could not parse JSON: {last_err}")

    def generate_schema_json(self, prompt, images, system, schema, max_tokens):
        """Use prompt-guided JSON on backends without native schema constraints."""
        return self.generate_json(prompt, images, system, max_tokens=max_tokens, retries=0)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` blocks emitted by reasoning VLMs."""
    if not text:
        return ""
    t = _THINK.sub("", text)
    if "</think>" in t:  # opening tag omitted by chat template
        t = t.split("</think>", 1)[1]
    return t.strip()


def parse_json_loose(text: str) -> Any:
    """Parse JSON from model output, tolerating thinking blocks, code fences, prose and trailing commas."""
    if text is None:
        raise ValueError("empty output")
    t = strip_thinking(text)
    m = _FENCE.search(t)
    if m:
        t = m.group(1).strip()
    for candidate in (t, _extract_braced(t)):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON found in: {text[:200]!r}")


def _extract_braced(t: str) -> str | None:
    start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
    if start < 0:
        return None
    open_c = t[start]
    close_c = "}" if open_c == "{" else "]"
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        c = t[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return t[start:i + 1]
    return t[start:]  # truncated output; json will likely still fail


def image_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()
