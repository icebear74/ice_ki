from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from runtime import (
    MAX_CHUNK_CHARS,
    MAX_TEXT_CHARS,
    SUPPORTED_LANGUAGES,
    TranslationRuntime,
    build_system_message,
    chunk_text,
    load_prompts,
)

APP_DIR = Path(__file__).resolve().parent
PROMPTS_FILE = Path(os.getenv("PROMPTS_FILE", str(APP_DIR / "config" / "prompts.json")))
MODEL_ID = os.getenv("MODEL_ID", "tencent/Hy-MT2-7B")
logger = logging.getLogger(__name__)
runtime = TranslationRuntime(MODEL_ID)


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    source_language: str = "de"
    target_language: str = "en"
    system_prompt_id: str = Field(min_length=1)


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
        "max_chunk_chars": MAX_CHUNK_CHARS,
    }


@app.post("/api/translate")
async def translate(payload: TranslateRequest) -> dict[str, object]:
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
    chunks = chunk_text(payload.text.strip())
    started = time.monotonic()
    try:
        translated_chunks = [
            await run_in_threadpool(runtime.translate, chunk, system_message)
            for chunk, _ in chunks
        ]
    except Exception as exc:
        logger.exception("Translation failed.")
        raise HTTPException(status_code=500, detail=f"Translation failed: {exc}") from exc

    return {
        "translation": "".join(
            translated + separator
            for translated, (_, separator) in zip(translated_chunks, chunks)
        ),
        "chunks": len(chunks),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
