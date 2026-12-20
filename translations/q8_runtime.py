from __future__ import annotations

import threading
import time
from typing import Callable

from runtime import (
    MAX_OUTPUT_TOKENS,
    TranslationCancelled,
    TranslationResult,
    TranslationRuntime,
    TranslationTruncated,
    logger,
)

MODEL_FILENAME = "Hy-MT2-7B-Q8_0.gguf"


class Q8TranslationRuntime(TranslationRuntime):
    def __init__(self, model_id: str, context_tokens: int = 8192) -> None:
        super().__init__(model_id, "q8")
        self.context_tokens = context_tokens

    def load(self) -> None:
        try:
            if self.context_tokens <= MAX_OUTPUT_TOKENS:
                raise ValueError("Q8_CONTEXT_TOKENS must exceed the 4096 output-token limit.")
            self._set_phase("imports", "Importing CUDA and llama.cpp.")
            import torch
            from huggingface_hub import hf_hub_download
            from llama_cpp import Llama, llama_supports_gpu_offload

            if not torch.cuda.is_available() or not llama_supports_gpu_offload():
                raise RuntimeError("Q8 requires a CUDA-enabled llama.cpp build and an available GPU.")
            self._set_phase("model", f"Downloading {self.model_id}/{MODEL_FILENAME} and loading Q8 on CUDA.")
            model_path = hf_hub_download(repo_id=self.model_id, filename=MODEL_FILENAME)
            self._model = Llama(
                model_path=model_path,
                n_gpu_layers=-1,
                n_ctx=self.context_tokens,
                verbose=True,
            )
            if not self._model.metadata.get("tokenizer.chat_template"):
                self._model.close()
                self._model = None
                raise RuntimeError("The GGUF model has no chat template; refusing to use a fallback.")
            with self._status_lock:
                self._state = "ready"
                self._phase = "ready"
                self._error = None
            logger.info("Q8 translation model is ready.")
        except Exception as exc:
            with self._status_lock:
                self._state = "error"
                self._error = str(exc)
            logger.exception("Could not load Q8 translation model.")

    def translate(
        self,
        text: str,
        system_message: str,
        cancel_event: threading.Event | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> TranslationResult:
        if self._model is None or self.status["state"] != "ready":
            raise RuntimeError("Translation model is not loaded.")
        while not self._lock.acquire(timeout=0.1):
            if cancel_event is not None and cancel_event.is_set():
                raise TranslationCancelled()
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise TranslationCancelled()
            started = time.monotonic()
            stream = self._model.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": text},
                ],
                max_tokens=MAX_OUTPUT_TOKENS,
                temperature=0.7,
                top_p=0.6,
                top_k=20,
                min_p=0.0,
                repeat_penalty=1.05,
                stream=True,
            )
            parts: list[str] = []
            prompt_tokens = None
            finish_reason = None
            try:
                for event in stream:
                    if cancel_event is not None and cancel_event.is_set():
                        raise TranslationCancelled()
                    if prompt_tokens is None:
                        prompt_tokens = self._model.n_tokens
                    choice = event["choices"][0]
                    content = choice["delta"].get("content", "")
                    if content:
                        parts.append(content)
                        if on_text is not None:
                            on_text(content)
                    if choice["finish_reason"] is not None:
                        finish_reason = choice["finish_reason"]
            except ValueError as exc:
                if "exceed context window" in str(exc):
                    raise TranslationTruncated("".join(parts).strip()) from exc
                raise
            finally:
                stream.close()
            if cancel_event is not None and cancel_event.is_set():
                raise TranslationCancelled()
            translated = "".join(parts).strip()
            if finish_reason == "length":
                raise TranslationTruncated(translated)
            if finish_reason != "stop":
                raise RuntimeError(f"Unexpected completion status: {finish_reason!r}")
            if not translated:
                raise RuntimeError("The model returned an empty translation.")
            if prompt_tokens is None:
                raise RuntimeError("The model returned no token statistics.")
            return TranslationResult(
                text=translated,
                input_tokens=prompt_tokens,
                output_tokens=self._model.n_tokens - prompt_tokens + 1,
                elapsed_seconds=time.monotonic() - started,
            )
        finally:
            self._lock.release()
