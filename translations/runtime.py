from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger("uvicorn.error")

SUPPORTED_LANGUAGES = {
    "de": "German",
    "en": "English",
}
MAX_TEXT_CHARS = 100_000
MAX_CHUNK_CHARS = 4_000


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
        paragraph_boundaries = list(re.finditer(r"\n\s*\n", candidate))
        sentence_boundaries = list(re.finditer(r"(?<=[.!?])\s+", candidate))
        whitespace_boundaries = list(re.finditer(r"\s+", candidate))
        boundary = (
            paragraph_boundaries[-1]
            if paragraph_boundaries
            else sentence_boundaries[-1]
            if sentence_boundaries
            else whitespace_boundaries[-1]
            if whitespace_boundaries
            else None
        )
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
    def __init__(self, model_id: str = "tencent/Hy-MT2-7B") -> None:
        self.model_id = model_id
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
            }

    def load(self) -> None:
        try:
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
                self._set_phase(
                    "model",
                    f"Loading {self.model_id} on CUDA in 4-bit; model files may need to be downloaded.",
                )
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    dtype=torch.float16,
                    device_map={"": 0},
                    quantization_config=quantization_config,
                    trust_remote_code=True,
                )
            else:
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

    def translate(self, text: str, system_message: str) -> str:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Translation model is not loaded.")

        import torch

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": text},
        ]
        with self._lock, torch.inference_mode():
            inputs = self._tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(self._model.device)
            output = self._model.generate(
                inputs,
                max_new_tokens=4096,
                do_sample=True,
                temperature=0.7,
                top_p=0.6,
                top_k=20,
                repetition_penalty=1.05,
            )
        translated = self._tokenizer.decode(
            output[0][inputs.shape[-1]:],
            skip_special_tokens=True,
        ).strip()
        if not translated:
            raise RuntimeError("The model returned an empty translation.")
        return translated
