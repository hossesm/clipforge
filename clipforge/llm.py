"""Minimal Ollama client (local only) with JSON-schema structured output and images."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import requests

from .utils import log


class OllamaError(RuntimeError):
    pass


class Ollama:
    def __init__(self, host: str, timeout: float = 600.0):
        self.host = host.rstrip("/")
        self.timeout = timeout

    def available(self) -> bool:
        try:
            requests.get(f"{self.host}/api/tags", timeout=3).raise_for_status()
            return True
        except Exception:
            return False

    def has_model(self, model: str) -> bool:
        r = requests.get(f"{self.host}/api/tags", timeout=10)
        r.raise_for_status()
        names = {m["name"] for m in r.json().get("models", [])}
        return model in names or f"{model}:latest" in names

    def ensure_model(self, model: str) -> None:
        if self.has_model(model):
            return
        log.info("Pulling %s with Ollama (first run only, may take a while)...", model)
        with requests.post(f"{self.host}/api/pull", json={"model": model, "stream": True},
                           stream=True, timeout=None) as r:
            r.raise_for_status()
            last = ""
            for line in r.iter_lines():
                if not line:
                    continue
                st = json.loads(line)
                if "error" in st:
                    raise OllamaError(st["error"])
                s = st.get("status", "")
                if s != last:
                    log.info("  ollama: %s", s)
                    last = s

    def chat_json(self, model: str, system: str, user: str, schema: dict[str, Any],
                  images: list[Path] | None = None, temperature: float = 0.2,
                  num_ctx: int = 16384, think: bool = False, retries: int = 2) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "user", "content": user}
        if images:
            msg["images"] = [base64.b64encode(Path(p).read_bytes()).decode() for p in images]
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system}, msg],
            "format": schema,
            "stream": False,
            "think": think,
            "keep_alive": "15m",
            "options": {"temperature": temperature, "num_ctx": num_ctx},
        }
        err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
                if r.status_code == 400 and "think" in r.text and payload.get("think") is not None:
                    payload.pop("think")  # model without thinking support
                    continue
                r.raise_for_status()
                content = r.json()["message"]["content"]
                return json.loads(content)
            except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
                err = e
                log.warning("LLM call failed (attempt %d): %s", attempt + 1, e)
        raise OllamaError(f"LLM call failed: {err}")
