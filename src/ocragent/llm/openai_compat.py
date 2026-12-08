"""OpenAI-compatible HTTP backend (Ollama, LM Studio, vLLM, SGLang, mlx_vlm.server)."""
from __future__ import annotations

import httpx
from PIL import Image

from .base import VLM, image_to_data_url


class OpenAICompatVLM(VLM):
    def __init__(self, model: str, base_url: str, api_key: str = "local", timeout_s: float = 600):
        self.name = model
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=timeout_s, headers={"Authorization": f"Bearer {api_key}"})

    def generate(self, prompt, images=None, system=None, max_tokens=512, temperature=0.0, json_mode=False) -> str:
        content: list[dict] = []
        for img in images or []:
            content.append({"type": "image_url", "image_url": {"url": image_to_data_url(img)}})
        content.append({"type": "text", "text": prompt})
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
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = self.client.post(f"{self.base_url}/chat/completions", json=body)
        if r.status_code >= 400 and json_mode:
            body.pop("response_format", None)  # some servers reject response_format
            r = self.client.post(f"{self.base_url}/chat/completions", json=body)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""

    def ping(self) -> bool:
        try:
            r = self.client.get(f"{self.base_url}/models")
            return r.status_code < 400
        except Exception:
            return False
