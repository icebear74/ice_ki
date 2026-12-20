from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("uvicorn.error")

SUPPORTED_LANGUAGES = {
    "de": "German",
    "en": "English",
}
MAX_TEXT_CHARS = 100_000
MAX_CHUNK_CHARS = 4_000
MAX_ALLOWED_CHUNK_CHARS = 12_000
MAX_OUTPUT_TOKENS = 4096


class TranslationCancelled(Exception):
    pass


class TranslationTruncated(Exception):
    def __init__(self, partial: str) -> None:
        super().__init__("The output token limit was reached; the translation may be incomplete.")
        self.partial = partial


@dataclass(frozen=True)
class TranslationResult:
    text: str
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float


def load_prompts(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8") as prompt_file:
        prompts = json.load(prompt_file)

    if not isinstance(prompts, list) or not prompts:
        raise ValueError("System prompt configuration must be a non-empty JSON list.")

    result: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for prompt in prompts:
        if not isinstance(prompt, dict):
            raise ValueError("Each system prompt must be a JSON object.")
        prompt_id = prompt.get("id")
        name = prompt.get("name")
        content = prompt.get("prompt")
        if not all(isinstance(value, str) and value.strip() for value in (prompt_id, name, content)):
            raise ValueError("Each system prompt needs non-empty string id, name, and prompt fields.")
        if prompt_id in seen_ids:
            raise ValueError(f"Duplicate system prompt id: {prompt_id}")
        seen_ids.add(prompt_id)
        result.append({"id": prompt_id, "name": name, "prompt": content})
    return result


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[tuple[str, str]]:
    """Split long input and retain the original whitespace between chunks."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive.")
    if len(text) <= max_chars:
        return [(text, "")]

    chunks: list[tuple[str, str]] = []
    start = 0
    while start < len(text):
        limit = min(start + max_chars, len(text))
        if limit == len(text):
            chunks.append((text[start:], ""))
            break

        candidate = text[start:limit]
        boundary = None
        # Avoid tiny chunks just because an early paragraph boundary exists.
        for pattern in (r"\n\s*\n", r"(?<=[.!?])\s+", r"\s+"):
            matches = list(re.finditer(pattern, candidate))
            if matches and (matches[-1].start() >= max_chars // 2 or pattern == r"\s+"):
                boundary = matches[-1]
                break
        if boundary is None or boundary.start() == 0:
            cut = limit
            separator = ""
            next_start = limit
        else:
            cut = start + boundary.start()
            separator = boundary.group()
            next_start = start + boundary.end()

        chunk = text[start:cut]
        if not chunk:
            cut = limit
            separator = ""
            next_start = limit
            chunk = text[start:cut]
        chunks.append((chunk, separator))
        start = next_start
    return chunks


def build_system_message(source_language: str, target_language: str, style_prompt: str) -> str:
    target = SUPPORTED_LANGUAGES[target_language]
    source = (
        "the detected source language (automatically identify it)"
        if source_language == "auto"
        else SUPPORTED_LANGUAGES[source_language]
    )
    return (
        f"Translate the provided text from {source} to {target}. "
        "Preserve its meaning, formatting, names, technical terms, tone, slang, humor, "
        "and level of explicitness. Do not omit, censor, soften, embellish, or explain "
        "any content. Output only the translation.\n\n"
        f"Selected translation style:\n{style_prompt}"
    )


class TranslationRuntime:
    def __init__(self, model_id: str = "tencent/Hy-MT2-7B", precision: str = "4bit") -> None:
        self.model_id = model_id
        self.precision = precision
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._status_lock = threading.Lock()
        self._state = "loading"
        self._phase = "starting"
        self._error: str | None = None

    def _set_phase(self, phase: str, message: str) -> None:
        with self._status_lock:
            self._phase = phase
        logger.info("%s", message)

    @property
    def status(self) -> dict[str, str | bool | None]:
        with self._status_lock:
            return {
                "state": self._state,
                "phase": self._phase,
                "loaded": self._state == "ready",
                "error": self._error,
                "model": self.model_id,
                "precision": self.precision,
            }

    def load(self) -> None:
        try:
            if self.precision not in ("4bit", "fp16"):
                raise ValueError(f"Unsupported MODEL_PRECISION: {self.precision!r}; use 4bit or fp16.")
            self._set_phase("imports", "Importing PyTorch and Transformers.")
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            self._set_phase(
                "tokenizer",
                f"Loading tokenizer for {self.model_id}; files may need to be downloaded.",
            )
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                trust_remote_code=True,
            )
            if torch.cuda.is_available():
                precision_label = "4-bit" if self.precision == "4bit" else "FP16"
                self._set_phase(
                    "model",
                    f"Loading {self.model_id} on CUDA in {precision_label}; model files may need to be downloaded.",
                )
                model_options = {}
                if self.precision == "4bit":
                    model_options["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.float16,
                    )
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    dtype=torch.float16,
                    device_map={"": 0},
                    trust_remote_code=True,
                    **model_options,
                )
            else:
                if self.precision == "fp16":
                    raise RuntimeError("MODEL_PRECISION=fp16 requires CUDA; no GPU is available.")
                logger.warning("CUDA is unavailable; loading the model on CPU in float32.")
                self._set_phase(
                    "model",
                    f"Loading {self.model_id} on CPU in float32; model files may need to be downloaded.",
                )
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    dtype=torch.float32,
                    device_map="cpu",
                    trust_remote_code=True,
                )
            self._model.eval()
            with self._status_lock:
                self._state = "ready"
                self._phase = "ready"
                self._error = None
            logger.info("Translation model is ready.")
        except Exception as exc:
            with self._status_lock:
                self._state = "error"
                self._error = str(exc)
            logger.exception("Could not load translation model.")

    def translate(
        self,
        text: str,
        system_message: str,
        cancel_event: threading.Event | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> TranslationResult:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Translation model is not loaded.")

        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class CancelCriteria(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                return cancel_event is not None and cancel_event.is_set()

        streamer = None
        if on_text is not None:
            from transformers import TextStreamer

            class LiveStreamer(TextStreamer):
                def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
                    if text:
                        on_text(text)

            streamer = LiveStreamer(self._tokenizer, skip_prompt=True, skip_special_tokens=True)

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": text},
        ]
        while not self._lock.acquire(timeout=0.1):
            if cancel_event is not None and cancel_event.is_set():
                raise TranslationCancelled()
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise TranslationCancelled()
            started = time.monotonic()
            with torch.inference_mode():
                inputs = self._tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    return_tensors="pt",
                ).to(self._model.device)
                output = self._model.generate(
                    inputs,
                    max_new_tokens=MAX_OUTPUT_TOKENS,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.6,
                    top_k=20,
                    repetition_penalty=1.05,
                    stopping_criteria=StoppingCriteriaList([CancelCriteria()]),
                    streamer=streamer,
                )
            if cancel_event is not None and cancel_event.is_set():
                raise TranslationCancelled()
            generated = output[0][inputs.shape[-1]:]
            translated = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
            eos = self._model.generation_config.eos_token_id
            eos_ids = eos if isinstance(eos, (list, tuple)) else [eos]
            if len(generated) >= MAX_OUTPUT_TOKENS and generated[-1].item() not in eos_ids:
                raise TranslationTruncated(translated)
            result = TranslationResult(
                text=translated,
                input_tokens=inputs.shape[-1],
                output_tokens=len(generated),
                elapsed_seconds=time.monotonic() - started,
            )
        finally:
            self._lock.release()
        if not translated:
            raise RuntimeError("The model returned an empty translation.")
        return result
