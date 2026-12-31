"""Inference adapter for one llama-server instance.

Not yet connected to the application or its deployment.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class RemoteLLMManager:
    """Provide ice_brain's inference interface without loading another model."""

    def __init__(self, base_url: str, model: str, timeout: float = 600) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("The llama-server URL must use HTTP or HTTPS")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.lock = threading.Lock()

    def _open(self, path: str, data: dict | None = None, timeout: float | None = None):
        body = json.dumps(data).encode("utf-8") if data is not None else None
        request = Request(
            self.base_url + path,
            data=body,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            return urlopen(request, timeout=timeout or self.timeout)
        except HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"llama-server is unavailable: {exc.reason}") from exc

    def is_ready(self, model_name: str) -> bool:
        if model_name not in ("main", "router"):
            return False
        try:
            with self._open("/health", timeout=5) as response:
                return json.load(response).get("status") == "ok"
        except (RuntimeError, ValueError, OSError):
            return False

    def get_status(self) -> dict[str, dict[str, Any]]:
        ready = self.is_ready("main")
        return {
            role: {"loaded": ready, "model": self.model, "backend": "llama-server"}
            for role in ("main", "router")
        }

    def _payload(
        self,
        messages: list,
        temperature: float,
        max_tokens: int,
        stream: bool,
        thinking: bool,
    ) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "reasoning_format": "deepseek",
        }

    def chat_completion(
        self,
        model_name: str,
        messages: list,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        *,
        thinking: bool = False,
    ) -> str:
        if model_name not in ("main", "router"):
            raise ValueError(f"Unknown model role: {model_name}")
        payload = self._payload(messages, temperature, max_tokens, False, thinking)
        with self.lock, self._open("/v1/chat/completions", payload) as response:
            result = json.load(response)
        return result["choices"][0]["message"]["content"]

    def chat_completion_stream(
        self,
        model_name: str,
        messages: list,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        *,
        thinking: bool = True,
    ) -> Iterator[str]:
        if model_name not in ("main", "router"):
            raise ValueError(f"Unknown model role: {model_name}")
        payload = self._payload(messages, temperature, max_tokens, True, thinking)
        with self.lock, self._open("/v1/chat/completions", payload) as response:
            event: list[str] = []
            for raw_line in response:
                line = raw_line.decode("utf-8").rstrip("\r\n")
                if line:
                    event.append(line)
                elif event:
                    yield "\n".join(event) + "\n\n"
                    if "data: [DONE]" in event:
                        return
                    event.clear()
            if event:
                yield "\n".join(event) + "\n\n"
                if "data: [DONE]" in event:
                    return
            raise RuntimeError("llama-server stream ended without a completion marker")
