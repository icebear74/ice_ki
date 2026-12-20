from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from runtime import (
    MAX_CHUNK_CHARS,
    MAX_ALLOWED_CHUNK_CHARS,
    MAX_TEXT_CHARS,
    SUPPORTED_LANGUAGES,
    TranslationCancelled,
    TranslationRuntime,
    TranslationTruncated,
    build_system_message,
    chunk_text,
    load_prompts,
)

APP_DIR = Path(__file__).resolve().parent
PROMPTS_FILE = Path(os.getenv("PROMPTS_FILE", str(APP_DIR / "config" / "prompts.json")))
MODEL_ID = os.getenv("MODEL_ID", "tencent/Hy-MT2-7B")
MODEL_PRECISION = os.getenv("MODEL_PRECISION", "4bit")
logger = logging.getLogger(__name__)
if MODEL_PRECISION == "q8":
    from q8_runtime import Q8TranslationRuntime

    runtime = Q8TranslationRuntime(MODEL_ID, int(os.getenv("Q8_CONTEXT_TOKENS", "8192")))
else:
    runtime = TranslationRuntime(MODEL_ID, MODEL_PRECISION)
active_translations: dict[str, threading.Event] = {}


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    source_language: str = "de"
    target_language: str = "en"
    system_prompt_id: str = Field(min_length=1)
    chunk_chars: int = Field(default=MAX_CHUNK_CHARS, ge=1000, le=MAX_ALLOWED_CHUNK_CHARS)


@asynccontextmanager
async def lifespan(_: FastAPI):
    asyncio.create_task(asyncio.to_thread(runtime.load))
    yield


app = FastAPI(title="Ice KI Übersetzungen", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(APP_DIR / "static" / "index.html")


@app.get("/health/live")
async def liveness() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
async def readiness() -> dict[str, str]:
    if not runtime.status["loaded"]:
        raise HTTPException(status_code=503, detail=runtime.status)
    return {"status": "ready"}


@app.get("/api/status")
async def status() -> dict[str, str | bool | None]:
    return runtime.status


@app.get("/api/config")
async def config() -> dict[str, object]:
    try:
        prompts = load_prompts(PROMPTS_FILE)
    except (OSError, ValueError) as exc:
        logger.exception("Could not read system prompts from %s", PROMPTS_FILE)
        raise HTTPException(status_code=503, detail=f"System prompt configuration unavailable: {exc}") from exc
    return {
        "prompts": [{"id": prompt["id"], "name": prompt["name"]} for prompt in prompts],
        "languages": [{"code": code, "name": name} for code, name in SUPPORTED_LANGUAGES.items()],
        "max_text_chars": MAX_TEXT_CHARS,
        "max_chunk_chars": MAX_ALLOWED_CHUNK_CHARS,
    }


def prepare_translation(payload: TranslateRequest) -> tuple[str, list[tuple[str, str]]]:
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="Text must not be blank.")
    if payload.source_language not in (*SUPPORTED_LANGUAGES, "auto"):
        raise HTTPException(status_code=422, detail="Unsupported source language.")
    if payload.target_language not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=422, detail="Unsupported target language.")
    if payload.source_language == payload.target_language:
        raise HTTPException(status_code=422, detail="Source and target languages must differ.")

    try:
        prompts = load_prompts(PROMPTS_FILE)
    except (OSError, ValueError) as exc:
        logger.exception("Could not read system prompts from %s", PROMPTS_FILE)
        raise HTTPException(status_code=503, detail=f"System prompt configuration unavailable: {exc}") from exc
    style_prompt = next(
        (prompt["prompt"] for prompt in prompts if prompt["id"] == payload.system_prompt_id),
        None,
    )
    if style_prompt is None:
        raise HTTPException(status_code=422, detail="Selected system prompt does not exist.")
    if not runtime.status["loaded"]:
        raise HTTPException(status_code=503, detail=runtime.status)

    system_message = build_system_message(
        payload.source_language,
        payload.target_language,
        style_prompt,
    )
    return system_message, chunk_text(payload.text.strip(), payload.chunk_chars)


@app.post("/api/translate")
async def translate(payload: TranslateRequest) -> dict[str, object]:
    system_message, chunks = prepare_translation(payload)
    started = time.monotonic()
    try:
        translated_chunks = [
            await run_in_threadpool(runtime.translate, chunk, system_message)
            for chunk, _ in chunks
        ]
    except TranslationTruncated as exc:
        raise HTTPException(
            status_code=422,
            detail="Die Ausgabe- oder Kontextgrenze wurde erreicht; bitte eine kleinere Abschnittslänge wählen.",
        ) from exc
    except Exception as exc:
        logger.exception("Translation failed.")
        raise HTTPException(status_code=500, detail=f"Translation failed: {exc}") from exc

    return {
        "translation": "".join(
            translated.text + separator
            for translated, (_, separator) in zip(translated_chunks, chunks)
        ),
        "chunks": len(chunks),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }


@app.post("/api/translate/stream")
async def translate_stream(payload: TranslateRequest) -> StreamingResponse:
    system_message, chunks = prepare_translation(payload)

    async def events():
        job_id = uuid.uuid4().hex
        cancel_event = threading.Event()
        active_translations[job_id] = cancel_event
        started = time.monotonic()
        try:
            yield json.dumps({
                "type": "start",
                "total": len(chunks),
                "job_id": job_id,
                "chunk_lengths": [len(chunk) + len(separator) for chunk, separator in chunks],
            }) + "\n"
            for index, (chunk, separator) in enumerate(chunks, 1):
                try:
                    loop = asyncio.get_running_loop()
                    updates: asyncio.Queue[str] = asyncio.Queue()

                    def on_text(text: str) -> None:
                        loop.call_soon_threadsafe(updates.put_nowait, text)

                    task = asyncio.create_task(
                        run_in_threadpool(runtime.translate, chunk, system_message, cancel_event, on_text)
                    )
                    try:
                        while not task.done():
                            try:
                                text = await asyncio.wait_for(updates.get(), timeout=0.1)
                                yield json.dumps({"type": "partial", "text": text}, ensure_ascii=False) + "\n"
                            except asyncio.TimeoutError:
                                continue
                        translated = await asyncio.shield(task)
                        while not updates.empty():
                            yield json.dumps({"type": "partial", "text": updates.get_nowait()}, ensure_ascii=False) + "\n"
                    except asyncio.CancelledError:
                        cancel_event.set()
                        try:
                            await task
                        except TranslationCancelled:
                            pass
                        except Exception:
                            logger.exception("Translation failed after client disconnected.")
                        raise
                except TranslationCancelled:
                    yield json.dumps({"type": "cancelled"}) + "\n"
                    return
                except TranslationTruncated as exc:
                    yield json.dumps({
                        "type": "truncated",
                        "translation": exc.partial,
                        "detail": f"Abschnitt {index} hat die Ausgabe- oder Kontextgrenze erreicht und ist möglicherweise unvollständig. Bitte mit kleinerer Abschnittslänge erneut übersetzen.",
                    }, ensure_ascii=False) + "\n"
                    return
                except Exception:
                    logger.exception("Translation failed.")
                    yield json.dumps({
                        "type": "error",
                        "detail": f"Übersetzung von Abschnitt {index} fehlgeschlagen. Siehe Server-Log.",
                    }, ensure_ascii=False) + "\n"
                    return
                if cancel_event.is_set():
                    yield json.dumps({"type": "cancelled"}) + "\n"
                    return
                yield json.dumps({
                    "type": "chunk",
                    "completed": index,
                    "total": len(chunks),
                    "translation": translated.text + separator,
                    "input_tokens": translated.input_tokens,
                    "output_tokens": translated.output_tokens,
                    "elapsed_seconds": translated.elapsed_seconds,
                }, ensure_ascii=False) + "\n"
            yield json.dumps({
                "type": "done",
                "total": len(chunks),
                "elapsed_seconds": round(time.monotonic() - started, 2),
            }) + "\n"
        finally:
            cancel_event.set()
            active_translations.pop(job_id, None)

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.post("/api/translate/{job_id}/cancel")
async def cancel_translation(job_id: str) -> dict[str, str]:
    cancel_event = active_translations.get(job_id)
    if cancel_event is None:
        raise HTTPException(status_code=404, detail="Translation not found or already finished.")
    cancel_event.set()
    return {"status": "cancelling"}
