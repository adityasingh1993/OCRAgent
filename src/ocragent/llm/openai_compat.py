"""OpenAI-compatible HTTP backend (Ollama, LM Studio, vLLM, SGLang, mlx_vlm.server)."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import httpx
from PIL import Image

from .base import VLM, image_to_data_url, parse_json_loose, strip_thinking


class OpenAICompatVLM(VLM):
    def __init__(self, model: str, base_url: str, api_key: str = "local", timeout_s: float = 600,
                 *, disable_thinking: bool = False):
        self.name = model
        self.model = model
        self.disable_thinking = disable_thinking
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=timeout_s, headers={"Authorization": f"Bearer {api_key}"})
        self._cached_image: ContextVar[tuple[Image.Image, str] | None] = ContextVar("http_image", default=None)

    @contextmanager
    def cache_image(self, image: Image.Image):
        token = self._cached_image.set((image, image_to_data_url(image)))
        try:
            yield
        finally:
            self._cached_image.reset(token)

    def generate_schema_json(self, prompt, images, system, schema, max_tokens):
        response_format = {"type": "json_schema", "json_schema": {"name": "review", "strict": True, "schema": schema}}
        return parse_json_loose(self.generate(prompt, images, system, max_tokens, json_mode=True,
                                              response_format=response_format))

    def generate(self, prompt, images=None, system=None, max_tokens=512, temperature=0.0, json_mode=False,
                 *, response_format=None) -> str:
        text_prompt = f"{prompt}\n\nRespond with JSON only." if json_mode else prompt
        content: list[dict] = []
        cached = self._cached_image.get()
        for img in images or []:
            url = cached[1] if cached and cached[0] is img else image_to_data_url(img)
            content.append({"type": "image_url", "image_url": {"url": url}})
        content.append({"type": "text", "text": text_prompt})
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if response_format is not None:
            body["response_format"] = response_format
        url = f"{self.base_url}/chat/completions"
        try:
            r = self.client.post(url, json=body)
        except httpx.RemoteProtocolError:
            # A model server can close a pooled connection between pages before
            # sending response headers. Retry this stateless inference request once.
            r = self.client.post(url, json=body)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        out = strip_thinking(msg.get("content") or "")
        if not out and msg.get("reasoning"):
            out = strip_thinking(msg["reasoning"])
        return out

    def ping(self) -> bool:
        try:
            r = self.client.get(f"{self.base_url}/models")
            return r.status_code < 400
        except Exception:
            return False
