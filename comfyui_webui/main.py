from __future__ import annotations

import asyncio
import json
import logging
import logging.handlers
import os
import re
import secrets
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator
from urllib.parse import urlencode

import httpx
import websockets
from fastapi import Cookie, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import auth as _auth
import mapping_registry as _mappings
import template_registry as _registry
import workflow_analyzer as _analyzer

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
DATA_DIR = APP_DIR / "data"

logger = logging.getLogger(__name__)

_QUOTED_LITERAL_PATTERN = re.compile(r'"[^"\n]*"|(?<!\w)\'[^\'\n]+\'(?!\w)')
_QUOTED_LITERAL_PLACEHOLDER_PREFIX = "__ICEKI_LITERAL_"

# ---------------------------------------------------------------------------
# File-based generation logger – logs requests, workflow mutations, responses
# ---------------------------------------------------------------------------

_gen_logger = logging.getLogger("comfyui_webui.generation")


def _setup_file_logging() -> None:
    """Configure a rotating file handler for generation logs in data/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log_path = DATA_DIR / "generation.log"
    try:
        handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        handler.setLevel(logging.DEBUG)
        fmt = logging.Formatter(
            "%(asctime)s.%(msecs)03d | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        _gen_logger.addHandler(handler)
        _gen_logger.setLevel(logging.DEBUG)
        _gen_logger.propagate = False  # don't duplicate to root logger
    except OSError as exc:
        logger.warning("_setup_file_logging: konnte Log-Datei nicht öffnen: %s", exc)


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
COMFYUI_BASE_URL = os.getenv("COMFYUI_BASE_URL", "http://127.0.0.1:8188").rstrip("/")
OLLAMA_CPU_THREADS = int(os.getenv("OLLAMA_CPU_THREADS", "14"))
# Optional: absolute path to ComfyUI's output folder (e.g. /home/user/ComfyUI/output).
# When set, generated images are deleted from ComfyUI after being saved to the local gallery.
COMFYUI_OUTPUT_DIR = os.getenv("COMFYUI_OUTPUT_DIR", "").strip()
COMFYUI_INPUT_DIR = os.getenv("COMFYUI_INPUT_DIR", "").strip()
MAX_EDIT_IMAGE_BYTES = 20 * 1024 * 1024
MAX_EDIT_IMAGE_EDGE = 1024

GALLERY_DIR = DATA_DIR / "gallery"

# In-memory store for generation payload data keyed by prompt_id.
# Allows the SSE progress handler to access prompts/settings for gallery saving.
_pending_generations: dict[str, dict[str, Any]] = {}

DEFAULT_WORKFLOW = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ""}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
    "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
    "4": {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": 1024, "height": 1024, "batch_size": 1},
    },
    "5": {
        "class_type": "KSampler",
        "inputs": {
            "seed": 0,
            "steps": 30,
            "cfg": 7.0,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
            "model": ["1", 0],
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["4", 0],
        },
    },
    "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
    "7": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ollama_comfyui", "images": ["6", 0]}},
}
WORKFLOW_TEMPLATE_PATH = APP_DIR / "workflow_template.json"


class TranslateRequest(BaseModel):
    prompt_de: str = Field(min_length=1)
    model: str = Field(min_length=1)
    context_prompt: str | None = None


class GenerateRequest(BaseModel):
    prompt_de: str = Field(min_length=1)
    negative_prompt: str = ""
    ollama_model: str = Field(min_length=1)
    translated_prompt: str | None = None
    translated_negative_prompt: str | None = None
    context_prompt: str | None = None
    checkpoint: str | None = None
    workflow_template: str | None = None  # name of template from registry
    steps: int = 30
    cfg: float = 7.0
    seed: int = -1
    width: int = 1024
    height: int = 1024
    sampler: str = "euler"
    scheduler: str = "normal"
    image_count: int = 1
    denoise_strength: float | None = None


app = FastAPI(title="ComfyUI Ollama WebUI", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ---------------------------------------------------------------------------
# In-memory session store  {token: {"username": str, "role": str}}
# Sessions are intentionally not persisted – users must log in again after
# a server restart.  This is fine for a local self-hosted app.
# ---------------------------------------------------------------------------
_SESSION_COOKIE = "ki_session"
_sessions: dict[str, dict[str, str]] = {}
_edit_cleanup_tasks: set[asyncio.Task[None]] = set()


def _seed_deployment_mappings() -> None:
    if os.getenv("COMFYUI_DEPLOY_PRESETS") != "1":
        return
    catalog = json.loads((APP_DIR / "deploy" / "models.json").read_text(encoding="utf-8"))
    existing = _mappings.get_all_mappings()
    existing_names = {mapping.get("name") for mapping in existing}
    now = datetime.now(timezone.utc).isoformat()
    records = [
        {
            "name": model["name"],
            "display_name": model["display_name"],
            "template_name": "default",
            "checkpoint": model["filename"],
            "ollama_model": catalog["ollama_model"],
            "steps": 30,
            "cfg": 5.0,
            "seed": -1,
            "width": 1024,
            "height": 1024,
            "sampler": "dpmpp_2m",
            "scheduler": "karras",
            "image_count": 1,
            "enabled": True,
            "created_at": now,
            "updated_at": now,
        }
        for model in catalog["checkpoints"]
        if model["name"] not in existing_names
    ]
    if records:
        _mappings.save_mappings([*existing, *records])


@app.on_event("startup")
async def _startup() -> None:
    """Bootstrap admin account and seed example templates on first run."""
    _setup_file_logging()
    _gen_logger.info("=== ComfyUI WebUI gestartet ===")
    _cleanup_stale_edit_uploads()
    bootstrap_credential = _auth.bootstrap_admin()
    if bootstrap_credential:
        # Print the one-time bootstrap credential to stdout only.
        # We deliberately avoid logger.* here so it is not captured in log files.
        _lines = [
            "=" * 60,
            "  FIRST START – admin account created",
            "  username   : admin",
            "  credential : " + bootstrap_credential,
            "  See comfyui_webui/data/bootstrap_credentials.txt",
            "  Delete that file after first login!",
            "=" * 60,
        ]
        print("\n" + "\n".join(_lines) + "\n", flush=True)
    # Always ensure the built-in "default" template exists
    if _registry.get_template("default") is None:
        _registry.register_template(
            name="default",
            display_name="Standard (CheckpointLoaderSimple)",
            source="local",
            description="Built-in default workflow (CheckpointLoaderSimple + KSampler).",
            filename=None,
            approved=True,
            enabled=True,
            model_type="checkpoint",
        )
    # Auto-discover workflow JSON files placed in data/templates/
    local_found = _registry.discover_local_templates()
    if local_found:
        logger.info("startup: discovered %d local template(s)", len(local_found))
    _seed_deployment_mappings()


# ---------------------------------------------------------------------------
# Auth helpers / FastAPI dependencies
# ---------------------------------------------------------------------------

def _get_session(ki_session: str | None = Cookie(default=None)) -> dict[str, str] | None:
    if ki_session and ki_session in _sessions:
        return _sessions[ki_session]
    return None


def require_user(session: dict[str, str] | None = Depends(_get_session)) -> dict[str, str]:
    if session is None:
        raise HTTPException(status_code=401, detail="Nicht eingeloggt.")
    return session


def require_admin(session: dict[str, str] = Depends(require_user)) -> dict[str, str]:
    if session.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin-Berechtigung erforderlich.")
    return session


# ---------------------------------------------------------------------------
# Auth request/response models
# ---------------------------------------------------------------------------

class LoginRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class CreateUserRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=8)
    role: str = "user"


class UpdateUserRequest(BaseModel):
    disabled: bool | None = None
    role: str | None = None
    can_advanced: bool | None = None


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1)
    new_password: str = Field(min_length=8)


# ---------------------------------------------------------------------------
# Auth endpoints
# ---------------------------------------------------------------------------

@app.post("/api/auth/login")
async def login(payload: LoginRequest, response: Response) -> dict[str, Any]:
    user = _auth.authenticate(payload.username, payload.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Ungültige Anmeldedaten.")
    token = secrets.token_urlsafe(32)
    _sessions[token] = {"username": user["username"], "role": user["role"]}
    response.set_cookie(
        key=_SESSION_COOKIE,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=86400,  # 24 h
    )
    return {"username": user["username"], "role": user["role"]}


@app.post("/api/auth/logout")
async def logout(
    response: Response,
    ki_session: str | None = Cookie(default=None),
) -> dict[str, str]:
    if ki_session and ki_session in _sessions:
        del _sessions[ki_session]
    response.delete_cookie(_SESSION_COOKIE)
    return {"status": "ok"}


@app.get("/api/auth/me")
async def me(session: dict[str, str] | None = Depends(_get_session)) -> dict[str, Any]:
    if session is None:
        raise HTTPException(status_code=401, detail="Nicht eingeloggt.")
    user = _auth.get_user(session["username"])
    can_advanced = (user.get("can_advanced", False) if user else False) or session.get("role") == "admin"
    return {"username": session["username"], "role": session["role"], "can_advanced": can_advanced}


@app.post("/api/auth/change_password")
async def change_password(
    payload: ChangePasswordRequest,
    session: dict[str, str] = Depends(require_user),
) -> dict[str, str]:
    username = session["username"]
    # Verify the current password before allowing the change
    if _auth.authenticate(username, payload.current_password) is None:
        raise HTTPException(status_code=400, detail="Aktuelles Passwort ist falsch.")
    if not _auth.change_password(username, payload.new_password):
        raise HTTPException(status_code=404, detail="Benutzer nicht gefunden.")
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Admin – user management
# ---------------------------------------------------------------------------

@app.get("/api/admin/users")
async def admin_list_users(
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    users = [_auth.public_user(u) for u in _auth.load_users()]
    return {"users": users}


@app.post("/api/admin/users", status_code=201)
async def admin_create_user(
    payload: CreateUserRequest,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    if payload.role not in ("admin", "user"):
        raise HTTPException(status_code=400, detail="Ungültige Rolle. Erlaubt: admin, user")
    try:
        user = _auth.create_user(payload.username, payload.password, payload.role)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _auth.public_user(user)


@app.patch("/api/admin/users/{username}")
async def admin_update_user(
    username: str,
    payload: UpdateUserRequest,
    current: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    # Prevent admin from disabling themselves
    if username == current["username"] and payload.disabled is True:
        raise HTTPException(status_code=400, detail="Du kannst dich nicht selbst deaktivieren.")
    fields: dict[str, Any] = {}
    if payload.disabled is not None:
        fields["disabled"] = payload.disabled
    if payload.role is not None:
        if payload.role not in ("admin", "user"):
            raise HTTPException(status_code=400, detail="Ungültige Rolle.")
        fields["role"] = payload.role
    if payload.can_advanced is not None:
        fields["can_advanced"] = payload.can_advanced
    updated = _auth.update_user(username, **fields)
    if updated is None:
        raise HTTPException(status_code=404, detail="Benutzer nicht gefunden.")
    return _auth.public_user(updated)


# ---------------------------------------------------------------------------
# Template registry endpoints
# ---------------------------------------------------------------------------

class RegisterTemplateRequest(BaseModel):
    name: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    source: str = "local"
    description: str = ""
    approved: bool = False
    enabled: bool = True
    model_type: str = "any"


class UpdateTemplateRequest(BaseModel):
    approved: bool | None = None
    enabled: bool | None = None
    display_name: str | None = None
    description: str | None = None
    model_type: str | None = None


@app.get("/api/templates")
async def list_templates_for_user(
    session: dict[str, str] = Depends(require_user),
) -> dict[str, Any]:
    """Return templates for the current user.

    Admin users receive *all* templates (including inactive/unapproved) so they
    can use them when creating mappings.  Each template record gets an extra
    ``_inactive`` flag set to ``True`` when the template is not both approved
    and enabled – the UI uses this to show the ``(x)`` marker.

    Regular users only see approved + enabled templates (unchanged behaviour).
    """
    if session.get("role") == "admin":
        all_tpls = _registry.get_all_templates()
        for t in all_tpls:
            t["_inactive"] = not (t.get("approved") and t.get("enabled", True))
        return {"templates": all_tpls}
    templates = _registry.get_approved_templates()
    for t in templates:
        t["_inactive"] = False
    return {"templates": templates}


@app.get("/api/admin/templates")
async def admin_list_templates(
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    """Return all templates including unapproved ones (admin only)."""
    templates = _registry.get_all_templates()
    return {"templates": templates}


@app.post("/api/admin/templates", status_code=201)
async def admin_register_template(
    payload: RegisterTemplateRequest,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    record = _registry.register_template(
        name=payload.name,
        display_name=payload.display_name,
        source=payload.source,
        description=payload.description,
        approved=payload.approved,
        enabled=payload.enabled,
        model_type=payload.model_type,
    )
    return record


@app.patch("/api/admin/templates/{name}")
async def admin_update_template(
    name: str,
    payload: UpdateTemplateRequest,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        k: v for k, v in payload.model_dump().items() if v is not None
    }
    updated = _registry.update_template(name, **fields)
    if updated is None:
        raise HTTPException(status_code=404, detail="Template nicht gefunden.")
    return updated


@app.delete("/api/admin/templates/{name}")
async def admin_delete_template(
    name: str,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, str]:
    if not _registry.delete_template(name):
        raise HTTPException(status_code=404, detail="Template nicht gefunden.")
    return {"status": "deleted"}


@app.post("/api/admin/templates/discover")
async def admin_discover_templates(
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    """Attempt to fetch workflow templates from ComfyUI and add unseen ones."""
    discovered, error_msg = await _registry.discover_comfyui_templates(COMFYUI_BASE_URL)
    added = 0
    for item in discovered:
        existing = _registry.get_template(item["name"])
        if existing is None:
            _registry.register_template(
                name=item["name"],
                display_name=item["display_name"],
                source=item["source"],
                description=item.get("description", ""),
            )
            added += 1
    result: dict[str, Any] = {"discovered": len(discovered), "added": added}
    if error_msg:
        result["error"] = error_msg
    return result


@app.post("/api/admin/templates/discover_local")
async def admin_discover_local_templates(
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    """Scan ``data/templates/`` for workflow JSON files and auto-register them.

    Drop any ``.json`` ComfyUI workflow file into the ``comfyui_webui/data/templates/``
    directory and click this button – the file will be registered as an approved
    template immediately.
    """
    registered = _registry.discover_local_templates()
    return {"found": len(registered), "templates": [t["name"] for t in registered]}


@app.post("/api/admin/templates/upload", status_code=201)
async def admin_upload_template(
    file: UploadFile = File(...),
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    """Upload a ComfyUI workflow JSON file and register it as a template.

    The file is saved to ``data/templates/`` and immediately registered as an
    approved + enabled template (same behaviour as *Lokale Templates laden*).
    """
    if not file.filename or not file.filename.lower().endswith(".json"):
        raise HTTPException(status_code=400, detail="Nur JSON-Dateien erlaubt.")

    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:  # 10 MB safety limit
        raise HTTPException(status_code=413, detail="Datei zu groß (max. 10 MB).")

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Ungültige JSON-Datei: {exc}") from exc

    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="JSON muss ein Objekt sein (ComfyUI workflow).")

    # Sanitise filename: keep only safe chars
    safe_name = Path(file.filename).name
    safe_name = "".join(c for c in safe_name if c.isalnum() or c in ("_", "-", "."))
    if not safe_name:
        safe_name = "workflow.json"
    if not safe_name.lower().endswith(".json"):
        safe_name += ".json"

    dest = _registry.TEMPLATES_DIR / safe_name
    _registry.TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)

    # Deep-analyze the uploaded file
    validation = _registry.analyze_template_file(dest)
    model_type = validation.get("model_type", "any")
    analysis_meta = _build_analysis_meta(validation)

    # Register (same logic as discover_local_templates for a single file)
    stem = Path(safe_name).stem
    slug = stem.lower().replace(" ", "_").replace("-", "_")
    display_name = stem.replace("_", " ").replace("-", " ").title()
    existing = _registry.get_template(slug)
    if existing is None:
        record = _registry.register_template(
            name=slug,
            display_name=display_name,
            source="local",
            description=f"Hochgeladen: {safe_name}",
            filename=safe_name,
            approved=True,
            enabled=True,
            model_type=model_type,
            analysis=analysis_meta,
        )
    else:
        record = _registry.register_template(
            name=slug,
            display_name=existing.get("display_name", display_name),
            source=existing.get("source", "local"),
            filename=safe_name,
            model_type=model_type,
            analysis=analysis_meta,
        )
    return record


def _build_analysis_meta(validation: dict[str, Any]) -> dict[str, Any]:
    """Convert analyze_template_file() result to compact template metadata."""
    ana = validation.get("analysis") or {}
    return {
        "is_usable": ana.get("is_usable", False),
        "model_type": validation.get("model_type", "any"),
        "sampler_count": ana.get("sampler_count", 0),
        "model_loader_count": ana.get("model_loader_count", 0),
        "positive_clip_count": ana.get("positive_clip_count", 0),
        "negative_is_zero_out": ana.get("negative_is_zero_out", False),
        "is_potentially_img2img": ana.get("is_potentially_img2img", False),
        "warnings": ana.get("warnings", []),
        "errors": (
            ana.get("errors", [])
            if validation.get("valid")
            else [validation.get("parse_error") or "Datei konnte nicht geparst werden"]
        ),
        "analyzed_at": validation.get("analyzed_at"),
        "parse_error": validation.get("parse_error"),
        "workflow_defaults": validation.get("defaults"),
    }


@app.get("/api/admin/templates/{name}/analysis")
async def admin_template_analysis(
    name: str,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    """Re-run deep analysis for a specific template and return the result.

    Also updates the stored ``analysis`` field in the template record.
    """
    record = _registry.get_template(name)
    if record is None:
        raise HTTPException(status_code=404, detail="Template nicht gefunden.")
    if not record.get("filename"):
        raise HTTPException(
            status_code=400,
            detail="Kein Workflow-JSON für dieses Template gespeichert (nur Metadaten-Eintrag).",
        )
    tpath = _registry.TEMPLATES_DIR / record["filename"]
    if not tpath.exists():
        raise HTTPException(status_code=404, detail=f"Workflow-Datei nicht gefunden: {record['filename']}")

    validation = _registry.analyze_template_file(tpath)
    analysis_meta = _build_analysis_meta(validation)
    _registry.update_template(name, analysis=analysis_meta, model_type=validation.get("model_type", "any"))
    return {"name": name, "validation": validation, "analysis": analysis_meta}


def _load_default_workflow() -> dict[str, dict[str, Any]]:
    if not WORKFLOW_TEMPLATE_PATH.exists():
        return DEFAULT_WORKFLOW
    try:
        data = json.loads(WORKFLOW_TEMPLATE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data  # type: ignore[return-value]
    except (OSError, json.JSONDecodeError):
        pass
    return DEFAULT_WORKFLOW


# ---------------------------------------------------------------------------
# Workflow mappings  (template + all generation defaults, with a friendly name)
# ---------------------------------------------------------------------------

class RegisterMappingRequest(BaseModel):
    name: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    template_name: str = "default"
    checkpoint: str = ""
    ollama_model: str = ""
    steps: int = 30
    cfg: float = 7.0
    seed: int = -1
    width: int = 1024
    height: int = 1024
    sampler: str = "euler"
    scheduler: str = "normal"
    image_count: int = 1
    enabled: bool = True


class UpdateMappingRequest(BaseModel):
    display_name: str | None = None
    template_name: str | None = None
    checkpoint: str | None = None
    ollama_model: str | None = None
    steps: int | None = None
    cfg: float | None = None
    seed: int | None = None
    width: int | None = None
    height: int | None = None
    sampler: str | None = None
    scheduler: str | None = None
    image_count: int | None = None
    enabled: bool | None = None


@app.get("/api/mappings")
async def list_mappings(
    _: dict[str, str] = Depends(require_user),
) -> dict[str, Any]:
    """Return enabled mappings visible to all authenticated users."""
    return {"mappings": _mappings.get_enabled_mappings()}


@app.get("/api/admin/mappings")
async def admin_list_mappings(
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    return {"mappings": _mappings.get_all_mappings()}


@app.post("/api/admin/mappings", status_code=201)
async def admin_create_mapping(
    payload: RegisterMappingRequest,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    slug = payload.name.lower().replace(" ", "_").replace("-", "_")
    if _mappings.get_mapping(slug) is not None:
        raise HTTPException(status_code=409, detail="Mapping mit diesem Namen existiert bereits.")
    return _mappings.register_mapping(
        name=slug,
        display_name=payload.display_name,
        template_name=payload.template_name,
        checkpoint=payload.checkpoint,
        ollama_model=payload.ollama_model,
        steps=payload.steps,
        cfg=payload.cfg,
        seed=payload.seed,
        width=payload.width,
        height=payload.height,
        sampler=payload.sampler,
        scheduler=payload.scheduler,
        image_count=payload.image_count,
        enabled=payload.enabled,
    )


@app.patch("/api/admin/mappings/{name}")
async def admin_update_mapping(
    name: str,
    payload: UpdateMappingRequest,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    fields = {k: v for k, v in payload.model_dump().items() if v is not None}
    updated = _mappings.update_mapping(name, **fields)
    if updated is None:
        raise HTTPException(status_code=404, detail="Mapping nicht gefunden.")
    return updated


@app.delete("/api/admin/mappings/{name}")
async def admin_delete_mapping(
    name: str,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, str]:
    if not _mappings.delete_mapping(name):
        raise HTTPException(status_code=404, detail="Mapping nicht gefunden.")
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# Model aliases  {technical_filename: display_alias}
# ---------------------------------------------------------------------------

_ALIASES_FILE = APP_DIR / "data" / "model_aliases.json"


def _load_aliases() -> dict[str, str]:
    if not _ALIASES_FILE.exists():
        return {}
    try:
        data = json.loads(_ALIASES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _save_aliases(aliases: dict[str, str]) -> None:
    _ALIASES_FILE.parent.mkdir(parents=True, exist_ok=True)
    _ALIASES_FILE.write_text(json.dumps(aliases, indent=2, ensure_ascii=False), encoding="utf-8")


class ModelAliasRequest(BaseModel):
    name: str = Field(min_length=1)   # technical model filename
    alias: str = Field(min_length=1)  # human-readable display name


@app.get("/api/admin/model_aliases")
async def admin_get_model_aliases(
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    return {"aliases": _load_aliases()}


@app.put("/api/admin/model_aliases")
async def admin_set_model_alias(
    payload: ModelAliasRequest,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, str]:
    aliases = _load_aliases()
    aliases[payload.name] = payload.alias
    _save_aliases(aliases)
    return {"name": payload.name, "alias": payload.alias}


@app.delete("/api/admin/model_aliases/{name:path}")
async def admin_delete_model_alias(
    name: str,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, str]:
    aliases = _load_aliases()
    if name not in aliases:
        raise HTTPException(status_code=404, detail="Alias nicht gefunden.")
    del aliases[name]
    _save_aliases(aliases)
    return {"status": "deleted"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def get_config() -> dict[str, str]:
    return {
        "ollama_base_url": OLLAMA_BASE_URL,
        "comfyui_base_url": COMFYUI_BASE_URL,
    }


@app.get("/api/ollama/models")
async def get_ollama_models(
    _: dict[str, str] = Depends(require_user),
) -> dict[str, list[str]]:
    logger.info("get_ollama_models: querying %s/api/tags", OLLAMA_BASE_URL)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
        response.raise_for_status()
        models = [item.get("name", "") for item in response.json().get("models", [])]
        models = [name for name in models if name]
        logger.info("get_ollama_models: found %d models", len(models))
    except httpx.HTTPError as exc:
        logger.warning("get_ollama_models: HTTP error: %s", exc)
        raise HTTPException(status_code=502, detail=f"Ollama nicht erreichbar: {exc}") from exc
    except Exception as exc:
        logger.warning("get_ollama_models: unexpected error: %s", exc)
        raise HTTPException(status_code=502, detail=f"Ollama-Antwort konnte nicht gelesen werden: {exc}") from exc

    return {"models": models}


@app.post("/api/translate")
async def translate_prompt(
    payload: TranslateRequest,
    _: dict[str, str] = Depends(require_user),
) -> dict[str, str]:
    translated = await _translate_german_to_english(payload.prompt_de, payload.model, payload.context_prompt)
    return {"translated_prompt": translated}


class RefinePromptRequest(BaseModel):
    base_prompt_de: str = Field(min_length=1)
    changes_de: str = Field(min_length=1)
    model: str = Field(min_length=1)


@app.post("/api/refine_prompt")
async def refine_prompt_endpoint(
    payload: RefinePromptRequest,
    _: dict[str, str] = Depends(require_user),
) -> dict[str, str]:
    """Merge a base German prompt with change instructions into a new German prompt."""
    instruction = (
        "Du bist ein Experte für Bild-Prompts für KI-Bildgeneratoren. "
        "Gegeben ist ein Basis-Prompt und eine Beschreibung der gewünschten Änderungen. "
        "Erstelle daraus einen einzigen, vollständigen, klaren deutschen Bild-Prompt, "
        "der alle Anforderungen präzise enthält. "
        "Antworte NUR mit dem neuen deutschen Prompt, ohne Erklärungen, ohne Anführungszeichen.\n\n"
        f"Basis-Prompt: {payload.base_prompt_de}\n"
        f"Gewünschte Änderungen: {payload.changes_de}"
    )
    new_prompt = await _call_ollama_raw(instruction, payload.model)
    return {"refined_prompt_de": new_prompt}


def _extract_object_info_names(data: Any, node_key: str, input_key: str) -> list[str]:
    """Extract the name list from a ComfyUI /object_info/<NodeType> response."""
    raw = (
        data.get(node_key, {})
        .get("input", {})
        .get("required", {})
        .get(input_key, [[]])[0]
    )
    if isinstance(raw, list):
        return [str(item) for item in raw if item]
    return []


@app.get("/api/comfy/checkpoints")
async def get_comfy_checkpoints(
    _: dict[str, str] = Depends(require_user),
) -> dict[str, Any]:
    sources: list[str] = []
    checkpoints: list[str] = []
    unet_models: list[str] = []

    # ── Checkpoints (CheckpointLoaderSimple) ──────────────────────────────
    logger.info("get_comfy_checkpoints: trying %s/object_info/CheckpointLoaderSimple", COMFYUI_BASE_URL)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{COMFYUI_BASE_URL}/object_info/CheckpointLoaderSimple")
        response.raise_for_status()
        names = _extract_object_info_names(response.json(), "CheckpointLoaderSimple", "ckpt_name")
        if names:
            checkpoints = names
            sources.append("/object_info/CheckpointLoaderSimple")
            logger.info("get_comfy_checkpoints: found %d checkpoints via object_info", len(checkpoints))
    except Exception as exc:
        logger.warning("get_comfy_checkpoints: object_info failed: %s", exc)

    # Newer ComfyUI API – checkpoints
    if not checkpoints:
        logger.info("get_comfy_checkpoints: trying %s/api/models/checkpoints", COMFYUI_BASE_URL)
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{COMFYUI_BASE_URL}/api/models/checkpoints")
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list):
                checkpoints = [str(item) for item in data if item]
                sources.append("/api/models/checkpoints")
                logger.info("get_comfy_checkpoints: found %d checkpoints via /api/models/checkpoints", len(checkpoints))
        except Exception as exc:
            logger.warning("get_comfy_checkpoints: /api/models/checkpoints failed: %s", exc)

    if not checkpoints:
        logger.info("get_comfy_checkpoints: trying %s/models", COMFYUI_BASE_URL)
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{COMFYUI_BASE_URL}/models")
            response.raise_for_status()
            ckpt_names = response.json().get("checkpoints", [])
            if isinstance(ckpt_names, list):
                checkpoints = [str(item) for item in ckpt_names if item]
                sources.append("/models")
                logger.info("get_comfy_checkpoints: found %d checkpoints via /models", len(checkpoints))
        except Exception as exc:
            logger.warning("get_comfy_checkpoints: /models failed: %s", exc)

    # ── UNet / Diffusion models (UNETLoader / DiffusionModelLoader) ───────
    logger.info("get_comfy_checkpoints: trying %s/object_info/UNETLoader", COMFYUI_BASE_URL)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{COMFYUI_BASE_URL}/object_info/UNETLoader")
        response.raise_for_status()
        names = _extract_object_info_names(response.json(), "UNETLoader", "unet_name")
        if names:
            unet_models = names
            sources.append("/object_info/UNETLoader")
            logger.info("get_comfy_checkpoints: found %d unet models via UNETLoader object_info", len(unet_models))
    except Exception as exc:
        logger.warning("get_comfy_checkpoints: UNETLoader object_info failed: %s", exc)

    # Newer ComfyUI API – unet models
    if not unet_models:
        logger.info("get_comfy_checkpoints: trying %s/api/models/unet", COMFYUI_BASE_URL)
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{COMFYUI_BASE_URL}/api/models/unet")
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list):
                unet_models = [str(item) for item in data if item]
                sources.append("/api/models/unet")
                logger.info("get_comfy_checkpoints: found %d unet models via /api/models/unet", len(unet_models))
        except Exception as exc:
            logger.warning("get_comfy_checkpoints: /api/models/unet failed: %s", exc)

    # ── Merge: unet models are shown tagged so the UI can distinguish them ─
    unet_set = set(unet_models)
    all_models = checkpoints + [f"[unet] {name}" for name in unet_models if name not in set(checkpoints)]

    note = ""
    if not all_models:
        logger.warning("get_comfy_checkpoints: no models found via any source (ComfyUI URL: %s)", COMFYUI_BASE_URL)
        note = (
            "Keine Modelle gefunden. "
            "Checkpoints müssen in ComfyUI/models/checkpoints/ liegen, "
            "UNet-Modelle (FLUX/Zimage) in ComfyUI/models/unet/ – "
            "oder über extra_model_paths.yaml eingebunden sein."
        )
    elif unet_models:
        logger.info(
            "get_comfy_checkpoints: total %d checkpoints + %d unet models",
            len(checkpoints), len(unet_models),
        )

    return {
        "checkpoints": all_models,
        "unet_models": list(unet_set),
        "sources": sources,
        "note": note,
        "aliases": _load_aliases(),
    }


_DEFAULT_SAMPLERS = [
    "euler", "euler_cfg_pp", "euler_ancestral", "euler_ancestral_cfg_pp",
    "heun", "heunpp2", "dpm_2", "dpm_2_ancestral", "lms", "dpm_fast",
    "dpm_adaptive", "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_sde_gpu",
    "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_3m_sde",
    "dpmpp_3m_sde_gpu", "ddpm", "lcm", "ipndm", "ipndm_v", "deis",
    "ddim", "uni_pc", "uni_pc_bh2",
]
_DEFAULT_SCHEDULERS = [
    "normal", "karras", "exponential", "sgm_uniform", "simple",
    "ddim_uniform", "beta", "linear_quadratic", "kl_optimal",
]


@app.get("/api/comfy/samplers")
async def get_comfy_samplers(
    _: dict[str, str] = Depends(require_user),
) -> dict[str, list[str]]:
    samplers = list(_DEFAULT_SAMPLERS)
    schedulers = list(_DEFAULT_SCHEDULERS)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{COMFYUI_BASE_URL}/object_info/KSampler")
        response.raise_for_status()
        info = response.json().get("KSampler", {}).get("input", {}).get("required", {})
        s = info.get("sampler_name", [[]])[0]
        sc = info.get("scheduler", [[]])[0]
        if isinstance(s, list) and s:
            samplers = [str(x) for x in s if x]
        if isinstance(sc, list) and sc:
            schedulers = [str(x) for x in sc if x]
    except Exception:
        pass
    return {"samplers": samplers, "schedulers": schedulers}


def _edit_image_dimensions(content: bytes) -> tuple[int, int]:
    if len(content) < 24 or content[:8] != b"\x89PNG\r\n\x1a\n" or content[12:16] != b"IHDR":
        raise ValueError("Bitte ein gueltiges PNG-Bild hochladen.")
    width = int.from_bytes(content[16:20], "big")
    height = int.from_bytes(content[20:24], "big")
    if (
        width < 64 or height < 64
        or width > MAX_EDIT_IMAGE_EDGE or height > MAX_EDIT_IMAGE_EDGE
        or width % 8 != 0 or height % 8 != 0
    ):
        raise ValueError(
            f"Das Bild muss zwischen 64 und {MAX_EDIT_IMAGE_EDGE} Pixel pro Seite "
            "gross sein; beide Abmessungen muessen durch 8 teilbar sein."
        )
    return width, height


def _build_img2img_workflow(
    *,
    image_name: str,
    checkpoint: str,
    translated_prompt: str,
    translated_negative_prompt: str,
    seed: int,
    steps: int,
    cfg: float,
    sampler: str,
    scheduler: str,
    denoise_strength: float,
) -> dict[str, dict[str, Any]]:
    if Path(image_name).name != image_name or not image_name.startswith("iceki-edit-") or not image_name.endswith(".png"):
        raise ValueError("Ungueltiger hochgeladener Bildname.")
    if checkpoint.startswith("[unet] "):
        raise ValueError("Bildbearbeitung benoetigt einen SDXL-Checkpoint, kein UNet-Modell.")
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "3": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["2", 0], "vae": ["1", 2]},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": translated_prompt, "clip": ["1", 1]},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": translated_negative_prompt, "clip": ["1", 1]},
        },
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": max(1, min(steps, 200)),
                "cfg": max(0.0, min(cfg, 30.0)),
                "sampler_name": sampler,
                "scheduler": scheduler,
                "denoise": max(0.05, min(denoise_strength, 0.95)),
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["3", 0],
            },
        },
        "7": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["6", 0], "vae": ["1", 2]},
        },
        "8": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "iceki_edit", "images": ["7", 0]},
        },
    }


def _edit_upload_path(image_name: str) -> Path:
    if not COMFYUI_INPUT_DIR:
        raise HTTPException(status_code=503, detail="Bildbearbeitung ist nicht konfiguriert.")
    if Path(image_name).name != image_name or not re.fullmatch(r"iceki-edit-[a-f0-9]{32}\.png", image_name):
        raise ValueError("Ungueltiger Bildname.")
    input_dir = Path(COMFYUI_INPUT_DIR).resolve()
    path = (input_dir / image_name).resolve()
    if path.parent != input_dir:
        raise ValueError("Ungueltiger Bildpfad.")
    return path


def _delete_edit_upload(image_name: str) -> None:
    try:
        path = _edit_upload_path(image_name)
        path.unlink(missing_ok=True)
    except (OSError, ValueError, HTTPException) as exc:
        _gen_logger.warning("EDIT_UPLOAD_CLEANUP_ERROR image=%r error=%s", image_name, exc)


def _cleanup_stale_edit_uploads() -> None:
    if not COMFYUI_INPUT_DIR:
        return
    input_dir = Path(COMFYUI_INPUT_DIR)
    try:
        cutoff = datetime.now(timezone.utc).timestamp() - 7 * 24 * 60 * 60
        stale_files = [
            *input_dir.glob("iceki-edit-*.png"),
            *input_dir.glob(".iceki-edit-*.part"),
        ]
        for path in stale_files:
            if path.is_file() and not path.is_symlink() and path.stat().st_mtime < cutoff:
                path.unlink()
    except OSError as exc:
        logger.warning("Could not clean stale image-edit uploads: %s", exc)


async def _cleanup_edit_upload_after_job(prompt_id: str, image_name: str) -> None:
    deadline = asyncio.get_running_loop().time() + 8 * 60 * 60
    while asyncio.get_running_loop().time() < deadline:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{COMFYUI_BASE_URL}/history/{prompt_id}")
            response.raise_for_status()
            if response.json().get(prompt_id):
                _delete_edit_upload(image_name)
                return
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            _gen_logger.warning("EDIT_UPLOAD_STATUS_ERROR prompt_id=%s error=%s", prompt_id, exc)
        await asyncio.sleep(10)
    _gen_logger.error("EDIT_UPLOAD_NOT_CLEANED prompt_id=%s image=%s job did not finish in time", prompt_id, image_name)


async def _queue_workflow(
    workflow: dict[str, dict[str, Any]],
    payload: GenerateRequest,
    session: dict[str, str],
    translated_prompt: str,
    translated_negative_prompt: str,
    actual_seed: int,
    req_id: str,
    *,
    edit_upload: str | None = None,
) -> dict[str, Any]:
    client_id = f"comfyui-webui-{uuid.uuid4()}"
    _gen_logger.debug(
        "PROMPT_JSON id=%s client_id=%s payload=%s",
        req_id,
        client_id,
        json.dumps(workflow, ensure_ascii=False)[:2000],
    )
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(
                f"{COMFYUI_BASE_URL}/prompt",
                json={"prompt": workflow, "client_id": client_id},
            )
        if not response.is_success:
            try:
                body = response.json()
                comfy_error = (
                    body.get("error", {}).get("message")
                    or body.get("error")
                    or body.get("detail")
                    or str(body)
                )
            except Exception:
                comfy_error = response.text[:500] or f"HTTP {response.status_code}"
            _gen_logger.error(
                "COMFYUI_REJECT id=%s status=%d error=%r",
                req_id, response.status_code, comfy_error,
            )
            raise HTTPException(
                status_code=502,
                detail=f"ComfyUI-Fehler ({response.status_code}): {comfy_error}",
            )
        prompt_id = response.json().get("prompt_id")
        if not prompt_id:
            raise HTTPException(status_code=502, detail="ComfyUI hat keine prompt_id zurueckgegeben.")
        _gen_logger.info("QUEUED id=%s prompt_id=%s", req_id, prompt_id)
    except HTTPException:
        if edit_upload:
            _delete_edit_upload(edit_upload)
        raise
    except httpx.HTTPError as exc:
        if edit_upload:
            _delete_edit_upload(edit_upload)
        _gen_logger.error("COMFYUI_UNREACHABLE id=%s error=%r", req_id, str(exc))
        raise HTTPException(status_code=502, detail=f"ComfyUI nicht erreichbar: {exc}") from exc

    _pending_generations[prompt_id] = {
        "username": session["username"],
        "payload": payload,
        "actual_seed": actual_seed,
        "translated_prompt": translated_prompt,
        "translated_negative_prompt": translated_negative_prompt,
    }
    if edit_upload:
        task = asyncio.create_task(_cleanup_edit_upload_after_job(prompt_id, edit_upload))
        _edit_cleanup_tasks.add(task)
        task.add_done_callback(_edit_cleanup_tasks.discard)
    return {
        "translated_prompt": translated_prompt,
        "translated_negative_prompt": translated_negative_prompt,
        "prompt_id": prompt_id,
        "client_id": client_id,
        "actual_seed": actual_seed,
    }


@app.post("/api/generate")
async def generate_images(
    payload: GenerateRequest,
    session: dict[str, str] = Depends(require_user),
) -> dict[str, Any]:
    req_id = uuid.uuid4().hex[:8]
    _gen_logger.info(
        "REQUEST id=%s template=%r checkpoint=%r ollama=%r steps=%d cfg=%.1f "
        "seed=%d width=%d height=%d sampler=%r scheduler=%r image_count=%d "
        "prompt_de=%r",
        req_id,
        payload.workflow_template,
        payload.checkpoint,
        payload.ollama_model,
        payload.steps,
        payload.cfg,
        payload.seed,
        payload.width,
        payload.height,
        payload.sampler,
        payload.scheduler,
        payload.image_count,
        payload.prompt_de[:120] if payload.prompt_de else "",
    )

    translated_prompt = payload.translated_prompt
    if not translated_prompt:
        translated_prompt = await _translate_german_to_english(
            payload.prompt_de, payload.ollama_model, payload.context_prompt
        )

    translated_negative = payload.translated_negative_prompt
    if payload.negative_prompt and not translated_negative:
        translated_negative = await _translate_german_to_english(
            payload.negative_prompt, payload.ollama_model
        )

    _gen_logger.info(
        "TRANSLATED id=%s positive=%r negative=%r",
        req_id,
        translated_prompt[:120] if translated_prompt else "",
        (translated_negative or "")[:80],
    )

    try:
        workflow, actual_seed = _build_workflow(payload, translated_prompt, translated_negative or "", req_id=req_id)
    except ValueError as exc:
        _gen_logger.error("BUILD_WORKFLOW_ERROR id=%s error=%r", req_id, str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return await _queue_workflow(
        workflow,
        payload,
        session,
        translated_prompt,
        translated_negative or "",
        actual_seed,
        req_id,
    )


@app.post("/api/edit-image")
async def edit_image(
    image: UploadFile = File(...),
    prompt_de: str = Form(min_length=1, max_length=4000),
    checkpoint: str = Form(min_length=1),
    ollama_model: str = Form(min_length=1),
    negative_prompt: str = Form(default="", max_length=2000),
    steps: int = Form(default=30, ge=1, le=200),
    cfg: float = Form(default=5.0, ge=0.0, le=30.0),
    seed: int = Form(default=-1, ge=-1, le=2**63 - 1),
    sampler: str = Form(default="dpmpp_2m", min_length=1, max_length=64),
    scheduler: str = Form(default="karras", min_length=1, max_length=64),
    denoise_strength: float = Form(default=0.55, ge=0.05, le=0.95),
    session: dict[str, str] = Depends(require_user),
) -> dict[str, Any]:
    if not COMFYUI_INPUT_DIR:
        raise HTTPException(status_code=503, detail="Bildbearbeitung ist nicht konfiguriert.")
    if not checkpoint or checkpoint.startswith("[unet] "):
        raise HTTPException(status_code=400, detail="Bitte ein SDXL-Checkpoint-Modell auswaehlen.")
    if image.content_type != "image/png":
        raise HTTPException(status_code=415, detail="Das Bild muss als PNG hochgeladen werden.")

    content = await image.read(MAX_EDIT_IMAGE_BYTES + 1)
    if len(content) > MAX_EDIT_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Das hochgeladene PNG ist groesser als 20 MiB.")
    try:
        width, height = _edit_image_dimensions(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(f"{COMFYUI_BASE_URL}/object_info/CheckpointLoaderSimple")
        response.raise_for_status()
        available = _extract_object_info_names(response.json(), "CheckpointLoaderSimple", "ckpt_name")
    except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(status_code=502, detail=f"ComfyUI-Modellliste nicht erreichbar: {exc}") from exc
    if checkpoint not in available:
        raise HTTPException(status_code=400, detail="Das ausgewaehlte Checkpoint-Modell ist in ComfyUI nicht verfuegbar.")
    if sampler not in _DEFAULT_SAMPLERS or scheduler not in _DEFAULT_SCHEDULERS:
        raise HTTPException(status_code=400, detail="Sampler oder Scheduler ist nicht unterstuetzt.")

    image_name = f"iceki-edit-{uuid.uuid4().hex}.png"
    image_path = _edit_upload_path(image_name)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=image_path.parent, prefix=".iceki-edit-", suffix=".part", delete=False
        ) as temp:
            temp_path = Path(temp.name)
            temp.write(content)
        os.replace(temp_path, image_path)
    except OSError as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Hochgeladenes Bild konnte nicht gespeichert werden: {exc}") from exc

    payload = GenerateRequest(
        prompt_de=prompt_de,
        negative_prompt=negative_prompt,
        ollama_model=ollama_model,
        checkpoint=checkpoint,
        workflow_template="image_to_image",
        steps=steps,
        cfg=cfg,
        seed=seed,
        width=width,
        height=height,
        sampler=sampler,
        scheduler=scheduler,
        image_count=1,
        denoise_strength=denoise_strength,
    )
    req_id = uuid.uuid4().hex[:8]
    queued = False
    try:
        translated_prompt = await _translate_german_to_english(prompt_de, ollama_model)
        translated_negative = (
            await _translate_german_to_english(negative_prompt, ollama_model)
            if negative_prompt else ""
        )
        actual_seed = seed if seed >= 0 else int.from_bytes(os.urandom(4), "big")
        workflow = _build_img2img_workflow(
            image_name=image_name,
            checkpoint=checkpoint,
            translated_prompt=translated_prompt,
            translated_negative_prompt=translated_negative,
            seed=actual_seed,
            steps=steps,
            cfg=cfg,
            sampler=sampler,
            scheduler=scheduler,
            denoise_strength=denoise_strength,
        )
        result = await _queue_workflow(
            workflow,
            payload,
            session,
            translated_prompt,
            translated_negative,
            actual_seed,
            req_id,
            edit_upload=image_name,
        )
        queued = True
    finally:
        if not queued:
            _delete_edit_upload(image_name)
    _gen_logger.info(
        "IMAGE_EDIT_QUEUED id=%s prompt_id=%s model=%s denoise=%.2f dimensions=%dx%d",
        req_id, result["prompt_id"], checkpoint, denoise_strength, width, height,
    )
    return result


@app.get("/api/comfy/progress/{prompt_id}")
async def comfy_progress_sse(
    prompt_id: str,
    client_id: str,
    request: Request,
    session: dict[str, str] = Depends(require_user),
) -> StreamingResponse:
    async def event_stream() -> AsyncGenerator[str, None]:
        # ── Fast path: images already saved to gallery (duplicate reconnect) ─────
        existing = _find_gallery_by_prompt_id(session["username"], prompt_id)
        if existing:
            urls = [f"/api/gallery/image/{id}" for id in existing]
            yield f"data: {json.dumps({'type': 'done', 'images': urls, 'gallery_ids': existing})}\n\n"
            return

        # ── Initial queue-position check via REST ─────────────────────────────────
        try:
            async with httpx.AsyncClient(timeout=5.0) as http:
                q = await http.get(f"{COMFYUI_BASE_URL}/queue")
                pending = [item[1] for item in q.json().get("queue_pending", [])]
                pos: int | None = (pending.index(prompt_id) + 1) if prompt_id in pending else None
                yield f"data: {json.dumps({'type': 'queued', 'position': pos})}\n\n"
        except Exception:
            yield f"data: {json.dumps({'type': 'queued'})}\n\n"

        # ── Check if job already completed (finished while client was reconnecting) ─
        already_done = False
        try:
            async with httpx.AsyncClient(timeout=5.0) as http:
                hist_check = await http.get(f"{COMFYUI_BASE_URL}/history/{prompt_id}")
                if hist_check.status_code == 200 and hist_check.json().get(prompt_id):
                    already_done = True
        except Exception:
            pass

        # ── WebSocket progress tracking (skipped when job already finished) ───────
        if not already_done:
            ws_url = (
                COMFYUI_BASE_URL.replace("http://", "ws://").replace("https://", "wss://")
                + f"/ws?clientId={client_id}"
            )
            start_time: float | None = None

            try:
                async with websockets.connect(ws_url, ping_interval=20) as ws:
                    while True:
                        if await request.is_disconnected():
                            return
                        # Use a 15-second timeout so we can send SSE keepalives while
                        # the job sits in a long queue (prevents proxy/mobile timeouts).
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except asyncio.TimeoutError:
                            yield ": keepalive\n\n"
                            continue
                        except Exception:
                            break

                        if isinstance(raw, bytes):
                            continue  # skip binary preview frames
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue

                        mtype = msg.get("type", "")
                        mdata = msg.get("data") or {}
                        mpid = mdata.get("prompt_id") if isinstance(mdata, dict) else None

                        # Filter messages for other prompts
                        if mpid and mpid != prompt_id:
                            continue

                        if mtype == "execution_start":
                            start_time = asyncio.get_event_loop().time()
                            yield f"data: {json.dumps({'type': 'start'})}\n\n"

                        elif mtype == "progress":
                            step = int(mdata.get("value", 0))
                            total = int(mdata.get("max", 1))
                            eta: int | None = None
                            if start_time and step > 0 and step < total:
                                elapsed = asyncio.get_event_loop().time() - start_time
                                eta = round(elapsed / step * (total - step))
                            yield f"data: {json.dumps({'type': 'progress', 'step': step, 'max': total, 'eta': eta})}\n\n"

                        elif mtype == "execution_success" or (
                            mtype == "executing" and isinstance(mdata, dict) and mdata.get("node") is None
                        ):
                            break

                        elif mtype == "execution_error":
                            err = mdata.get("exception_message", "Unbekannter Fehler") if isinstance(mdata, dict) else "Fehler"
                            yield f"data: {json.dumps({'type': 'error', 'message': str(err)})}\n\n"
                            return

            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': f'WebSocket-Fehler: {exc}'})}\n\n"
                return

        # ── Fetch images from history, save to local gallery, delete from ComfyUI ─
        try:
            async with httpx.AsyncClient(timeout=10.0) as http:
                for _ in range(20):
                    resp = await http.get(f"{COMFYUI_BASE_URL}/history/{prompt_id}")
                    resp.raise_for_status()
                    data = resp.json()
                    if data.get(prompt_id):
                        images = _extract_images(data[prompt_id])
                        gen_data = _pending_generations.pop(prompt_id, None)
                        username = gen_data["username"] if gen_data else session["username"]

                        gallery_ids: list[str] = []
                        image_urls: list[str] = []

                        for img in images:
                            comfy_params = {
                                "filename": img["filename"],
                                "subfolder": img.get("subfolder", ""),
                                "type": img.get("type", "output"),
                            }
                            try:
                                async with httpx.AsyncClient(timeout=60.0) as img_http:
                                    img_resp = await img_http.get(
                                        f"{COMFYUI_BASE_URL}/view",
                                        params=comfy_params,
                                    )
                                img_resp.raise_for_status()
                                ct = img_resp.headers.get("content-type", "image/png")

                                meta: dict[str, Any] = {"prompt_id": prompt_id}
                                if gen_data:
                                    p = gen_data["payload"]
                                    meta.update({
                                        "prompt_de": p.prompt_de,
                                        "negative_prompt_de": p.negative_prompt,
                                        "translated_prompt": gen_data["translated_prompt"],
                                        "translated_negative_prompt": gen_data["translated_negative_prompt"],
                                        "workflow_template": p.workflow_template or "default",
                                        "checkpoint": p.checkpoint or "",
                                        "ollama_model": p.ollama_model,
                                        "steps": p.steps,
                                        "cfg": p.cfg,
                                        "actual_seed": gen_data["actual_seed"],
                                        "width": p.width,
                                        "height": p.height,
                                        "sampler": p.sampler,
                                        "scheduler": p.scheduler,
                                        "image_count": p.image_count,
                                        "denoise_strength": p.denoise_strength,
                                        "username": username,
                                    })

                                image_id = _save_to_gallery(username, img_resp.content, ct, meta)
                                gallery_ids.append(image_id)
                                image_urls.append(f"/api/gallery/image/{image_id}")

                                # Best-effort: delete the file from ComfyUI's output folder
                                _delete_comfyui_output(
                                    img["filename"],
                                    img.get("subfolder", ""),
                                    img.get("type", "output"),
                                )
                            except Exception as exc:
                                _gen_logger.warning("GALLERY_SAVE_ERROR: %s", exc)
                                # Fallback: serve via existing proxy so the user still sees the image
                                image_urls.append(
                                    f"/api/comfy/image?{urlencode(comfy_params)}"
                                )

                        yield f"data: {json.dumps({'type': 'done', 'images': image_urls, 'gallery_ids': gallery_ids})}\n\n"
                        return
                    await asyncio.sleep(0.5)
            yield f"data: {json.dumps({'type': 'error', 'message': 'Bilder nicht in History gefunden.'})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/comfy/image")
async def comfy_image_proxy(
    filename: str,
    subfolder: str = "",
    type: str = "output",
    _: dict[str, str] = Depends(require_user),
) -> Response:
    params = {"filename": filename, "subfolder": subfolder, "type": type}
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(f"{COMFYUI_BASE_URL}/view", params=params)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Bild konnte nicht geladen werden: {exc}") from exc

    content_type = response.headers.get("content-type", "image/png")
    return Response(content=response.content, media_type=content_type)


async def _call_ollama_raw(instruction: str, model: str) -> str:
    """Send *instruction* to Ollama and return the response text.

    Tries ``/api/chat`` first (modern Ollama ≥ 0.1.14), then falls back to
    ``/api/generate`` for older installations.  Raises ``HTTPException(502)``
    on any failure so callers don't need to handle Ollama errors themselves.
    """
    chat_url = f"{OLLAMA_BASE_URL}/api/chat"
    generate_url = f"{OLLAMA_BASE_URL}/api/generate"

    # --- Primary: /api/chat ---
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                chat_url,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": instruction}],
                    "stream": False,
                    "keep_alive": -1,
                    "options": {"temperature": 0.1, "num_gpu": 0, "num_thread": OLLAMA_CPU_THREADS},
                },
            )
        if response.status_code < 400:
            text = response.json().get("message", {}).get("content", "").strip()
            if text:
                return text
    except httpx.HTTPError:
        pass  # fall through to /api/generate

    # --- Fallback: /api/generate ---
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                generate_url,
                json={
                    "model": model,
                    "prompt": instruction,
                    "stream": False,
                    "keep_alive": -1,
                    "options": {"temperature": 0.1, "num_gpu": 0, "num_thread": OLLAMA_CPU_THREADS},
                },
            )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Ollama nicht erreichbar oder Fehler. "
                f"Geprüfte URLs: {chat_url} und {generate_url}. Fehler: {exc}"
            ),
        ) from exc

    text = response.json().get("response", "").strip()
    if not text:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama lieferte keinen Text (Modell: {model}, URL: {generate_url}).",
        )
    return text


def _mask_quoted_literals(text: str, replacements: dict[str, str]) -> str:
    """Replace quoted literal text with stable placeholders before translation."""
    if not text:
        return text

    def _replace(match: re.Match[str]) -> str:
        placeholder = f"{_QUOTED_LITERAL_PLACEHOLDER_PREFIX}{len(replacements)}__"
        replacements[placeholder] = match.group(0)
        return placeholder

    return _QUOTED_LITERAL_PATTERN.sub(_replace, text)


def _restore_quoted_literals(text: str, replacements: dict[str, str]) -> str:
    """Restore previously masked quoted literal text after translation."""
    restored = text
    for placeholder, literal in replacements.items():
        restored = restored.replace(placeholder, literal)
    return restored


async def _translate_german_to_english(prompt_de: str, model: str, context_prompt: str | None = None) -> str:
    """Translate German prompt to English via Ollama, optionally refining an existing prompt."""
    quoted_literals: dict[str, str] = {}
    masked_prompt_de = _mask_quoted_literals(prompt_de, quoted_literals)
    masked_context_prompt = (
        _mask_quoted_literals(context_prompt, quoted_literals) if context_prompt else None
    )

    if context_prompt:
        instruction = (
            "You previously created an image with this English prompt:\n"
            f"{masked_context_prompt}\n\n"
            "The user wants to modify it with this German instruction:\n"
            f"{masked_prompt_de}\n\n"
            "Any text inside quotes, and any placeholder like __ICEKI_LITERAL_0__, represents visible text, "
            "signage, or lettering in the image and must remain exactly unchanged. "
            "Return only the updated English image prompt. No explanations, no additional text."
        )
    else:
        instruction = (
            "Translate the following German image prompt into natural, precise English "
            "for text-to-image models. Any text inside quotes, and any placeholder like __ICEKI_LITERAL_0__, "
            "represents visible text, signage, or lettering in the image and must remain exactly unchanged. "
            "Return only the English prompt, no explanations, no additional text.\n\n"
            f"German: {masked_prompt_de}"
        )
    translated = await _call_ollama_raw(instruction, model)
    return _restore_quoted_literals(translated, quoted_literals)


def _inject_custom_advanced_params(
    workflow: dict[str, dict[str, Any]],
    sampler_node: dict[str, Any],
    seed: int,
    payload: "GenerateRequest",
    req_id: str,
    *,
    set_steps: bool,
    set_cfg: bool,
    set_sampler: bool,
    set_scheduler: bool,
) -> None:
    """Inject generation parameters for a ``SamplerCustomAdvanced`` node.

    ``SamplerCustomAdvanced`` (used in FLUX / Zimage-style workflows) does not
    hold seed, steps, cfg, or sampler_name directly.  Instead these values live
    on dedicated upstream nodes that are wired to the sampler:

    * **seed**        → ``RandomNoise.noise_seed``
    * **steps**       → scheduler node (``BasicScheduler``, ``SDTurboScheduler``, …)
    * **sampler_name** → ``KSamplerSelect.sampler_name``
    * **cfg**         → ``CFGGuider.cfg``
    * **scheduler**   → ``BasicScheduler.scheduler`` (when present)

    Individual overrides can be toggled to preserve imported templates and only
    apply explicit user-selected changes.
    """
    inputs = sampler_node.get("inputs", {})

    # ── Seed → RandomNoise.noise_seed ────────────────────────────────────────
    noise_ref = inputs.get("noise")
    if isinstance(noise_ref, list) and noise_ref:
        noise_id = str(noise_ref[0])
        noise_node = workflow.get(noise_id)
        if noise_node and noise_node.get("class_type") == "RandomNoise":
            noise_node["inputs"]["noise_seed"] = seed
            _gen_logger.debug(
                "SET_SEED_NOISE id=%s noise_node=%r seed=%d", req_id, noise_id, seed
            )

    # ── Steps (+ scheduler name) → scheduler node ────────────────────────────
    sigmas_ref = inputs.get("sigmas")
    if isinstance(sigmas_ref, list) and sigmas_ref:
        sigmas_id = str(sigmas_ref[0])
        sigmas_node = workflow.get(sigmas_id)
        if sigmas_node:
            sct = sigmas_node.get("class_type", "")
            sig_inputs = sigmas_node.get("inputs", {})
            steps = max(1, min(payload.steps, 200))
            if set_steps and "steps" in sig_inputs:
                sig_inputs["steps"] = steps
                _gen_logger.debug(
                    "SET_STEPS id=%s sigmas_node=%r steps=%d", req_id, sigmas_id, steps
                )
            # BasicScheduler additionally accepts a scheduler name
            if set_scheduler and sct == "BasicScheduler" and "scheduler" in sig_inputs:
                sig_inputs["scheduler"] = payload.scheduler
                _gen_logger.debug(
                    "SET_SCHEDULER id=%s sigmas_node=%r scheduler=%r",
                    req_id, sigmas_id, payload.scheduler,
                )

    # ── Sampler name → KSamplerSelect.sampler_name ───────────────────────────
    sampler_select_ref = inputs.get("sampler")
    if isinstance(sampler_select_ref, list) and sampler_select_ref:
        select_id = str(sampler_select_ref[0])
        select_node = workflow.get(select_id)
        if set_sampler and select_node and select_node.get("class_type") == "KSamplerSelect":
            select_node["inputs"]["sampler_name"] = payload.sampler
            _gen_logger.debug(
                "SET_SAMPLER_NAME id=%s select_node=%r sampler=%r",
                req_id, select_id, payload.sampler,
            )

    # ── CFG → CFGGuider.cfg ──────────────────────────────────────────────────
    guider_ref = inputs.get("guider")
    if isinstance(guider_ref, list) and guider_ref:
        guider_id = str(guider_ref[0])
        guider_node = workflow.get(guider_id)
        if set_cfg and guider_node and guider_node.get("class_type") == "CFGGuider":
            cfg = max(0.0, min(payload.cfg, 30.0))
            guider_node["inputs"]["cfg"] = cfg
            _gen_logger.debug(
                "SET_CFG id=%s guider_node=%r cfg=%.1f", req_id, guider_id, cfg
            )


def _build_workflow(
    payload: GenerateRequest,
    translated_prompt: str,
    translated_negative: str,
    req_id: str = "",
) -> tuple[dict[str, dict[str, Any]], int]:
    """Build the final ComfyUI prompt dict for a generation request.

    Uses :mod:`workflow_analyzer` to locate graph roles by following node
    connections rather than relying on fixed IDs.  Logs every mutation step
    to the generation log.
    """
    # ── Load template ────────────────────────────────────────────────────────
    template_source = "default"
    workflow_json: dict[str, Any] | None = None
    if payload.workflow_template and payload.workflow_template != "default":
        record = _registry.get_template(payload.workflow_template)
        if not record or not record.get("filename"):
            raise ValueError(f"Workflow '{payload.workflow_template}' hat keine ausführbare Template-Datei.")
        tpath = _registry.TEMPLATES_DIR / record["filename"]
        try:
            data = json.loads(tpath.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Workflow '{payload.workflow_template}' konnte nicht geladen werden: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Workflow '{payload.workflow_template}' ist kein JSON-Objekt.")
        workflow_json = data
        template_source = payload.workflow_template

    if workflow_json is None:
        workflow_json = _load_default_workflow()

    _gen_logger.info("TEMPLATE id=%s source=%r", req_id, template_source)

    # ── Strip UI-only keys (keep only class_type + inputs) ──────────────────
    workflow: dict[str, dict[str, Any]] = {
        key: {"class_type": node["class_type"], "inputs": dict(node["inputs"])}
        for key, node in workflow_json.items()
        if isinstance(node, dict) and "class_type" in node and "inputs" in node
    }

    # ── Graph analysis ───────────────────────────────────────────────────────
    roles = _analyzer.analyze_workflow(workflow)
    _gen_logger.info(
        "ANALYSIS id=%s usable=%s sampler=%r model_type=%s pos_clips=%s "
        "neg_clips=%s neg_zero_out=%s latent=%r model_loader=%r warnings=%s",
        req_id,
        roles.is_usable,
        roles.primary_sampler_id,
        roles.model_type,
        roles.positive_clip_ids,
        roles.negative_clip_ids,
        roles.negative_is_zero_out,
        roles.primary_latent_id,
        roles.primary_model_loader_id,
        roles.warnings or "[]",
    )

    if not roles.is_usable:
        raise ValueError(
            "Workflow-Template nicht verwendbar: "
            + ("; ".join(roles.errors) or "unbekannter Fehler")
        )

    is_default_template = template_source == "default"
    preserve_imported = not is_default_template
    _gen_logger.info(
        "OVERRIDE_POLICY id=%s template=%r mode=%s",
        req_id,
        template_source,
        "full" if is_default_template else "preserve_imported",
    )

    default_steps = 30
    default_cfg = 7.0
    default_sampler = "euler"
    default_scheduler = "normal"
    default_width = 1024
    default_height = 1024
    default_image_count = 1

    override_steps = is_default_template or payload.steps != default_steps
    override_cfg = is_default_template or payload.cfg != default_cfg
    override_sampler = is_default_template or payload.sampler != default_sampler
    override_scheduler = is_default_template or payload.scheduler != default_scheduler
    override_latent = (
        is_default_template
        or payload.width != default_width
        or payload.height != default_height
        or payload.image_count != default_image_count
    )

    sampler_node = workflow[roles.primary_sampler_id]

    # ── Inject positive prompt ───────────────────────────────────────────────
    if roles.positive_clip_ids:
        for clip_id in roles.positive_clip_ids:
            clip_node = workflow.get(clip_id)
            if clip_node and clip_node.get("class_type") == "CLIPTextEncode":
                clip_node["inputs"]["text"] = translated_prompt
                _gen_logger.debug(
                    "SET_POSITIVE id=%s clip_node=%r text=%r",
                    req_id, clip_id, translated_prompt[:80],
                )
    elif len(roles.clip_text_encode_ids) == 1:
        nid = roles.clip_text_encode_ids[0]
        node = workflow.get(nid)
        if node and node.get("class_type") == "CLIPTextEncode":
            node["inputs"]["text"] = translated_prompt
            _gen_logger.warning(
                "SET_POSITIVE_SINGLE_FALLBACK id=%s clip_node=%r text=%r",
                req_id, nid, translated_prompt[:80],
            )
    else:
        raise ValueError(
            "Positiver Prompt kann nicht sicher injiziert werden "
            "(kein eindeutiger positiver Conditioning-Pfad erkannt)."
        )

    # ── Inject negative prompt ───────────────────────────────────────────────
    if roles.negative_is_zero_out:
        _gen_logger.debug(
            "SKIP_NEGATIVE id=%s reason=ConditioningZeroOut", req_id,
        )
    elif roles.negative_clip_ids:
        for clip_id in roles.negative_clip_ids:
            clip_node = workflow.get(clip_id)
            if clip_node and clip_node.get("class_type") == "CLIPTextEncode":
                clip_node["inputs"]["text"] = translated_negative
                _gen_logger.debug(
                    "SET_NEGATIVE id=%s clip_node=%r text=%r",
                    req_id, clip_id, translated_negative[:80],
                )
    elif translated_negative:
        _gen_logger.warning(
            "SET_NEGATIVE_SKIP id=%s reason=no_negative_target",
            req_id,
        )

    # ── KSampler generation parameters ──────────────────────────────────────
    seed = payload.seed if payload.seed >= 0 else int.from_bytes(os.urandom(4), "big")
    is_custom_advanced = sampler_node.get("class_type") == "SamplerCustomAdvanced"
    if is_custom_advanced:
        # SamplerCustomAdvanced (FLUX / Zimage-style): seed, steps, cfg, sampler_name
        # and scheduler live on dedicated upstream nodes, not on the sampler itself.
        _inject_custom_advanced_params(
            workflow,
            sampler_node,
            seed,
            payload,
            req_id,
            set_steps=override_steps,
            set_cfg=override_cfg,
            set_sampler=override_sampler,
            set_scheduler=override_scheduler,
        )
    else:
        is_advanced = sampler_node.get("class_type") == "KSamplerAdvanced"
        sampler_updates: dict[str, Any] = {("noise_seed" if is_advanced else "seed"): seed}
        if override_steps:
            sampler_updates["steps"] = max(1, min(payload.steps, 200))
        elif preserve_imported:
            _gen_logger.warning("SET_STEPS_SKIP id=%s reason=preserve_imported", req_id)
        if override_cfg:
            sampler_updates["cfg"] = max(0.0, min(payload.cfg, 30.0))
        elif preserve_imported:
            _gen_logger.warning("SET_CFG_SKIP id=%s reason=preserve_imported", req_id)
        if override_sampler:
            sampler_updates["sampler_name"] = payload.sampler
        elif preserve_imported:
            _gen_logger.warning("SET_SAMPLER_NAME_SKIP id=%s reason=preserve_imported", req_id)
        if override_scheduler:
            sampler_updates["scheduler"] = payload.scheduler
        elif preserve_imported:
            _gen_logger.warning("SET_SCHEDULER_SKIP id=%s reason=preserve_imported", req_id)
        sampler_node["inputs"].update(sampler_updates)
        _gen_logger.debug(
            "SET_SAMPLER id=%s sampler_node=%r updates=%s",
            req_id, roles.primary_sampler_id, sampler_updates,
        )

    # ── Latent image dimensions ──────────────────────────────────────────────
    width = max(64, payload.width // 8 * 8)
    height = max(64, payload.height // 8 * 8)
    batch = max(1, min(payload.image_count, 8))

    latent_target: dict[str, Any] | None = None
    if roles.primary_latent_id and roles.primary_latent_id in workflow:
        latent_target = workflow[roles.primary_latent_id]

    if latent_target is not None and override_latent:
        latent_target["inputs"]["width"] = width
        latent_target["inputs"]["height"] = height
        latent_target["inputs"]["batch_size"] = batch
        _gen_logger.debug(
            "SET_LATENT id=%s latent_node=%r w=%d h=%d batch=%d",
            req_id, roles.primary_latent_id, width, height, batch,
        )
    elif latent_target is not None:
        _gen_logger.warning("SET_LATENT_SKIP id=%s reason=preserve_imported", req_id)
    else:
        _gen_logger.warning("SET_LATENT_SKIP id=%s – kein Latent-Knoten gefunden", req_id)

    # ── Model loader ─────────────────────────────────────────────────────────
    if payload.checkpoint:
        is_unet_model = payload.checkpoint.startswith("[unet] ")
        model_name = payload.checkpoint.removeprefix("[unet] ")

        # Use graph-analysis result first; fall back to first loader of correct type
        loader_id = roles.primary_model_loader_id
        loader_node = workflow.get(loader_id) if loader_id else None

        if loader_node is None:
            # Fallback: find first node of matching loader type
            for nid, node in workflow.items():
                ct = node.get("class_type", "")
                if is_unet_model and ct in ("UNETLoader", "DiffusionModelLoader"):
                    loader_node = node
                    loader_id = nid
                    break
                if not is_unet_model and ct == "CheckpointLoaderSimple":
                    loader_node = node
                    loader_id = nid
                    break

        if loader_node is not None:
            loader_ct = loader_node.get("class_type", "")
            if loader_ct in ("UNETLoader", "DiffusionModelLoader"):
                if not is_unet_model:
                    raise ValueError(
                        f"Das Modell '{model_name}' ist ein Checkpoint und lässt sich nicht mit "
                        f"{loader_ct} laden. Bitte ein passendes Workflow-Template auswählen."
                    )
                loader_node["inputs"]["unet_name"] = model_name
                _gen_logger.debug(
                    "SET_MODEL id=%s loader_node=%r type=%s model=%r",
                    req_id, loader_id, loader_ct, model_name,
                )
            elif loader_ct == "CheckpointLoaderSimple":
                if is_unet_model:
                    raise ValueError(
                        f"Das Modell '{model_name}' ist ein UNet-/Diffusion-Modell (z. B. FLUX, Zimage) "
                        "und lässt sich nicht mit CheckpointLoaderSimple laden. "
                        "Bitte ein Template mit einem UNETLoader- oder DiffusionModelLoader-Knoten verwenden."
                    )
                loader_node["inputs"]["ckpt_name"] = model_name
                _gen_logger.debug(
                    "SET_MODEL id=%s loader_node=%r type=CheckpointLoaderSimple model=%r",
                    req_id, loader_id, model_name,
                )
            else:
                raise ValueError(f"Modell kann nicht gesetzt werden: nicht unterstützter Loader '{loader_ct}'.")
        else:
            raise ValueError(f"Kein passender Modell-Loader für '{model_name}' im Workflow gefunden.")

    return workflow, seed


def _extract_images(history_data: dict[str, Any]) -> list[dict[str, str]]:
    images: list[dict[str, str]] = []
    outputs = history_data.get("outputs", {})
    if not isinstance(outputs, dict):
        return images

    for node_output in outputs.values():
        node_images = node_output.get("images", []) if isinstance(node_output, dict) else []
        for image in node_images:
            filename = image.get("filename")
            if filename:
                images.append(
                    {
                        "filename": str(filename),
                        "subfolder": str(image.get("subfolder", "")),
                        "type": str(image.get("type", "output")),
                    }
                )
    return images


# ---------------------------------------------------------------------------
# Gallery helpers
# ---------------------------------------------------------------------------

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_\-]")


def _safe_username(username: str) -> str:
    """Return a filesystem-safe version of *username* (strip all path chars)."""
    safe = _SAFE_NAME_RE.sub("", username)
    if not safe:
        raise ValueError(f"Invalid username for gallery path: {username!r}")
    return safe


def _safe_image_id(image_id: str) -> str:
    """Return a filesystem-safe image ID (alphanumeric, underscore, hyphen only)."""
    safe = _SAFE_NAME_RE.sub("", image_id)
    if not safe:
        raise ValueError(f"Invalid image_id for gallery path: {image_id!r}")
    return safe


def _check_gallery_path(path: Path) -> Path:
    """Resolve *path* and raise if it escapes GALLERY_DIR (path-traversal guard)."""
    resolved = path.resolve()
    try:
        resolved.relative_to(GALLERY_DIR.resolve())
    except ValueError:
        raise ValueError(f"Path escapes gallery directory: {path}") from None
    return resolved


def _gallery_dir(username: str) -> Path:
    safe = _safe_username(username)
    d = _check_gallery_path(GALLERY_DIR / safe)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_to_gallery(
    username: str,
    image_data: bytes,
    content_type: str,
    metadata: dict[str, Any],
) -> str:
    """Save image bytes + metadata JSON to the user gallery. Returns image_id."""
    now = datetime.now(timezone.utc)
    image_id = now.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    ext = "jpg" if ("jpeg" in content_type or "jpg" in content_type) else "png"
    gdir = _gallery_dir(username)
    img_path = _check_gallery_path(gdir / f"{image_id}.{ext}")
    meta_path = _check_gallery_path(gdir / f"{image_id}.json")
    img_path.write_bytes(image_data)
    metadata["id"] = image_id
    metadata["filename"] = img_path.name
    metadata["ext"] = ext
    metadata.setdefault("created_at", now.isoformat())
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return image_id


def _list_gallery(username: str) -> list[dict[str, Any]]:
    """Return all gallery metadata entries for *username*, newest first."""
    safe = _safe_username(username)
    try:
        gdir = _check_gallery_path(GALLERY_DIR / safe)
    except ValueError:
        return []
    if not gdir.exists():
        return []
    items: list[dict[str, Any]] = []
    for meta_path in sorted(gdir.glob("*.json"), reverse=True):
        try:
            items.append(json.loads(meta_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return items


def _find_gallery_by_prompt_id(username: str, prompt_id: str) -> list[str]:
    """Return gallery image IDs that were created for *prompt_id* (newest first).

    Relies on ``prompt_id`` being stored in each gallery metadata file by the
    SSE progress handler.  Returns an empty list when no match is found.
    """
    return [item["id"] for item in _list_gallery(username) if item.get("prompt_id") == prompt_id]


def _delete_gallery_dir(username: str) -> None:
    """Delete the entire gallery directory for *username* (best-effort)."""
    try:
        safe = _safe_username(username)
        gdir = _check_gallery_path(GALLERY_DIR / safe)
        if gdir.exists():
            shutil.rmtree(str(gdir))
            logger.info("Deleted gallery directory for user %r", username)
    except ValueError as exc:
        logger.warning("Path check failed for gallery dir of %r: %s", username, exc)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not delete gallery dir for %r: %s", username, exc)


def _delete_comfyui_output(filename: str, subfolder: str = "", type_: str = "output") -> None:
    """Best-effort deletion of a ComfyUI output image file.

    Only runs when ``COMFYUI_OUTPUT_DIR`` is configured in the environment.
    """
    if not COMFYUI_OUTPUT_DIR:
        return
    try:
        base = Path(COMFYUI_OUTPUT_DIR)
        img_path = (base / subfolder / filename) if subfolder else (base / filename)
        if img_path.exists():
            img_path.unlink()
            logger.info("Deleted ComfyUI output: %s", img_path)
    except OSError as exc:
        logger.warning("Could not delete ComfyUI output %s: %s", filename, exc)


# ---------------------------------------------------------------------------
# Gallery API endpoints
# ---------------------------------------------------------------------------

@app.get("/api/gallery")
async def gallery_list(
    session: dict[str, str] = Depends(require_user),
) -> dict[str, Any]:
    """Return the current user's gallery items (newest first)."""
    items = _list_gallery(session["username"])
    return {"items": items, "username": session["username"]}


@app.get("/api/gallery/image/{image_id}")
async def gallery_image_serve(
    image_id: str,
    session: dict[str, str] = Depends(require_user),
) -> Response:
    """Serve a gallery image.  Regular users can only access their own images;
    admins can access any user's image (search across all gallery directories)."""
    try:
        safe_id = _safe_image_id(image_id)
        username = session["username"]
        safe_user = _safe_username(username)
    except ValueError:
        raise HTTPException(status_code=400, detail="Ungültige Parameter.")
    is_admin = session.get("role") == "admin"

    # Own images first
    user_dir = GALLERY_DIR / safe_user
    for ext in ("png", "jpg", "jpeg", "webp"):
        try:
            img_path = _check_gallery_path(user_dir / f"{safe_id}.{ext}")
        except ValueError:
            continue
        if img_path.exists():
            return FileResponse(str(img_path), media_type=f"image/{ext}")

    # Admin: search all user dirs
    if is_admin and GALLERY_DIR.exists():
        for sub in GALLERY_DIR.iterdir():
            if not sub.is_dir():
                continue
            for ext in ("png", "jpg", "jpeg", "webp"):
                try:
                    img_path = _check_gallery_path(sub / f"{safe_id}.{ext}")
                except ValueError:
                    continue
                if img_path.exists():
                    return FileResponse(str(img_path), media_type=f"image/{ext}")

    raise HTTPException(status_code=404, detail="Bild nicht gefunden.")


@app.delete("/api/gallery/{image_id}")
async def gallery_delete(
    image_id: str,
    session: dict[str, str] = Depends(require_user),
) -> dict[str, str]:
    """Delete a gallery image (own images only)."""
    try:
        safe_id = _safe_image_id(image_id)
        user_dir = GALLERY_DIR / _safe_username(session["username"])
    except ValueError:
        raise HTTPException(status_code=400, detail="Ungültige Parameter.")
    deleted = False
    for ext in ("png", "jpg", "jpeg", "webp"):
        try:
            p = _check_gallery_path(user_dir / f"{safe_id}.{ext}")
        except ValueError:
            continue
        if p.exists():
            p.unlink()
            deleted = True
    try:
        meta_p = _check_gallery_path(user_dir / f"{safe_id}.json")
    except ValueError:
        meta_p = None
    if meta_p and meta_p.exists():
        meta_p.unlink()
        deleted = True
    if not deleted:
        raise HTTPException(status_code=404, detail="Bild nicht gefunden.")
    return {"status": "deleted"}


@app.delete("/api/gallery")
async def gallery_delete_all(
    session: dict[str, str] = Depends(require_user),
) -> dict[str, Any]:
    """Delete **all** gallery images for the current user."""
    _delete_gallery_dir(session["username"])
    return {"status": "deleted", "username": session["username"]}


@app.get("/api/admin/gallery")
async def admin_gallery_overview(
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    """List all users that have gallery entries with counts."""
    users: list[dict[str, Any]] = []
    if GALLERY_DIR.exists():
        for sub in sorted(GALLERY_DIR.iterdir()):
            if sub.is_dir():
                count = sum(1 for _ in sub.glob("*.json"))
                if count > 0:
                    users.append({"username": sub.name, "count": count})
    return {"users": users}


@app.get("/api/admin/gallery/{username}")
async def admin_gallery_user(
    username: str,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    """Return gallery items for a specific user (admin only)."""
    try:
        safe = _safe_username(username)
    except ValueError:
        raise HTTPException(status_code=400, detail="Ungültiger Benutzername.")
    items = _list_gallery(safe)
    return {"items": items, "username": safe}


@app.delete("/api/admin/gallery/{username}/{image_id}")
async def admin_gallery_delete(
    username: str,
    image_id: str,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, str]:
    """Admin: delete any user's gallery image."""
    try:
        safe_id = _safe_image_id(image_id)
        user_dir = GALLERY_DIR / _safe_username(username)
    except ValueError:
        raise HTTPException(status_code=400, detail="Ungültige Parameter.")
    deleted = False
    for ext in ("png", "jpg", "jpeg", "webp"):
        try:
            p = _check_gallery_path(user_dir / f"{safe_id}.{ext}")
        except ValueError:
            continue
        if p.exists():
            p.unlink()
            deleted = True
    try:
        meta_p = _check_gallery_path(user_dir / f"{safe_id}.json")
    except ValueError:
        meta_p = None
    if meta_p and meta_p.exists():
        meta_p.unlink()
        deleted = True
    if not deleted:
        raise HTTPException(status_code=404, detail="Bild nicht gefunden.")
    return {"status": "deleted"}


@app.delete("/api/admin/gallery/{username}")
async def admin_gallery_delete_all(
    username: str,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    """Admin: delete **all** gallery images for a specific user."""
    try:
        safe = _safe_username(username)
    except ValueError:
        raise HTTPException(status_code=400, detail="Ungültiger Benutzername.")
    _delete_gallery_dir(safe)
    return {"status": "deleted", "username": safe}


# ---------------------------------------------------------------------------
# Admin – User deletion
# ---------------------------------------------------------------------------

@app.delete("/api/admin/users/{username}")
async def admin_delete_user(
    username: str,
    current: dict[str, str] = Depends(require_admin),
) -> dict[str, str]:
    """Admin: permanently delete a user account and their gallery."""
    if username == current["username"]:
        raise HTTPException(status_code=400, detail="Du kannst dein eigenes Konto nicht löschen.")
    try:
        found = _auth.delete_user(username)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not found:
        raise HTTPException(status_code=404, detail="Benutzer nicht gefunden.")
    _delete_gallery_dir(username)
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# Admin – Test-Run (parametric sweep over steps and/or cfg)
# ---------------------------------------------------------------------------

class TestRunRequest(BaseModel):
    """Request body for starting an admin test run.

    All generation settings are inherited from the current generate form.
    The test run sweeps every (steps, cfg) combination formed by iterating
    from ``steps_from`` to ``steps_to`` (inclusive, step 1) and from
    ``cfg_from`` to ``cfg_to`` (inclusive, step ``cfg_step``).
    """
    prompt_de: str = Field(min_length=1)
    negative_prompt: str = ""
    ollama_model: str = Field(min_length=1)
    translated_prompt: str | None = None
    translated_negative_prompt: str | None = None
    checkpoint: str | None = None
    workflow_template: str | None = None
    seed: int = -1
    width: int = 1024
    height: int = 1024
    sampler: str = "euler"
    scheduler: str = "normal"
    image_count: int = 1
    # Range parameters
    steps_from: int = Field(default=20, ge=1, le=200)
    steps_to: int = Field(default=20, ge=1, le=200)
    cfg_from: float = Field(default=7.0, ge=0.0, le=30.0)
    cfg_to: float = Field(default=7.0, ge=0.0, le=30.0)
    cfg_step: float = Field(default=0.5, gt=0.0, le=10.0)


# In-memory store for active/recently-finished test runs.
_test_runs: dict[str, dict[str, Any]] = {}


def _build_cfg_list(cfg_from: float, cfg_to: float, cfg_step: float) -> list[float]:
    """Return a list of cfg values from cfg_from to cfg_to inclusive."""
    values: list[float] = []
    v = cfg_from
    while v <= cfg_to + 1e-9:
        values.append(round(v, 4))
        v = round(v + cfg_step, 4)
        if cfg_step <= 0:
            break
    return values


async def _test_run_worker(run_id: str, run: dict[str, Any]) -> None:
    """Background async task – survives browser disconnects."""
    try:
        req: TestRunRequest = run["request"]
        username: str = run["username"]

        # ── Translate prompts once ───────────────────────────────────────────
        translated_prompt = run.get("translated_prompt") or ""
        if not translated_prompt:
            try:
                translated_prompt = await _translate_german_to_english(
                    req.prompt_de, req.ollama_model
                )
            except Exception as exc:
                run["status"] = "error"
                run["error"] = f"Übersetzung fehlgeschlagen: {exc}"
                return
        run["translated_prompt"] = translated_prompt

        translated_negative = run.get("translated_negative") or ""
        if req.negative_prompt and not translated_negative:
            try:
                translated_negative = await _translate_german_to_english(
                    req.negative_prompt, req.ollama_model
                )
            except Exception:
                translated_negative = ""
        run["translated_negative"] = translated_negative

        # ── Build combinations ───────────────────────────────────────────────
        steps_list = list(range(req.steps_from, req.steps_to + 1))
        cfg_list = _build_cfg_list(req.cfg_from, req.cfg_to, req.cfg_step)
        combinations = [(s, c) for s in steps_list for c in cfg_list]
        run["total"] = len(combinations)
        run["current"] = 0
        run["status"] = "running"

        # Fix seed once so all images are comparable
        seed = req.seed if req.seed >= 0 else int.from_bytes(os.urandom(4), "big")
        run["seed_used"] = seed

        _gen_logger.info(
            "TEST_RUN_START run_id=%s user=%s combinations=%d seed=%d",
            run_id, username, len(combinations), seed,
        )

        for steps, cfg in combinations:
            if run.get("cancelled"):
                run["status"] = "cancelled"
                _gen_logger.info("TEST_RUN_CANCELLED run_id=%s", run_id)
                return

            req_id = f"tr_{run_id}_{steps}s_{cfg}c"

            combo_req = GenerateRequest(
                prompt_de=req.prompt_de,
                negative_prompt=req.negative_prompt,
                ollama_model=req.ollama_model,
                checkpoint=req.checkpoint,
                workflow_template=req.workflow_template,
                steps=steps,
                cfg=cfg,
                seed=seed,
                width=req.width,
                height=req.height,
                sampler=req.sampler,
                scheduler=req.scheduler,
                image_count=req.image_count,
            )

            try:
                workflow, actual_seed = _build_workflow(
                    combo_req, translated_prompt, translated_negative, req_id=req_id
                )
            except ValueError as exc:
                run["errors"].append(f"steps={steps}, cfg={cfg}: Workflow-Fehler: {exc}")
                run["current"] += 1
                continue

            client_id = f"testrun-{uuid.uuid4()}"
            prompt_id: str | None = None
            try:
                async with httpx.AsyncClient(timeout=20.0) as client:
                    resp = await client.post(
                        f"{COMFYUI_BASE_URL}/prompt",
                        json={"prompt": workflow, "client_id": client_id},
                    )
                if not resp.is_success:
                    try:
                        body = resp.json()
                        comfy_error = (
                            body.get("error", {}).get("message")
                            or body.get("error")
                            or str(body)
                        )
                    except Exception:
                        comfy_error = resp.text[:200] or f"HTTP {resp.status_code}"
                    run["errors"].append(f"steps={steps}, cfg={cfg}: ComfyUI: {comfy_error}")
                    run["current"] += 1
                    continue
                prompt_id = resp.json().get("prompt_id")
                if not prompt_id:
                    run["errors"].append(f"steps={steps}, cfg={cfg}: Keine prompt_id erhalten")
                    run["current"] += 1
                    continue
            except Exception as exc:
                run["errors"].append(f"steps={steps}, cfg={cfg}: Anfragefehler: {exc}")
                run["current"] += 1
                continue

            _gen_logger.info(
                "TEST_RUN_QUEUED run_id=%s steps=%d cfg=%.2f prompt_id=%s",
                run_id, steps, cfg, prompt_id,
            )

            # Poll for completion (up to 5 minutes)
            images: list[dict[str, str]] = []
            timed_out = False
            try:
                async with httpx.AsyncClient(timeout=10.0) as http:
                    for _ in range(300):
                        if run.get("cancelled"):
                            break
                        await asyncio.sleep(1.0)
                        try:
                            hist = await http.get(
                                f"{COMFYUI_BASE_URL}/history/{prompt_id}"
                            )
                            if hist.status_code == 200:
                                hdata = hist.json()
                                if hdata.get(prompt_id):
                                    images = _extract_images(hdata[prompt_id])
                                    break
                        except Exception:
                            pass
                    else:
                        timed_out = True
            except Exception as exc:
                run["errors"].append(f"steps={steps}, cfg={cfg}: Poll-Fehler: {exc}")
                run["current"] += 1
                continue

            if run.get("cancelled"):
                run["status"] = "cancelled"
                return

            if timed_out:
                run["errors"].append(
                    f"steps={steps}, cfg={cfg}: Timeout – kein Ergebnis nach 5 Minuten"
                )
                run["current"] += 1
                continue

            for img in images:
                comfy_params = {
                    "filename": img["filename"],
                    "subfolder": img.get("subfolder", ""),
                    "type": img.get("type", "output"),
                }
                try:
                    async with httpx.AsyncClient(timeout=60.0) as img_http:
                        img_resp = await img_http.get(
                            f"{COMFYUI_BASE_URL}/view", params=comfy_params
                        )
                    img_resp.raise_for_status()
                    ct = img_resp.headers.get("content-type", "image/png")
                    meta: dict[str, Any] = {
                        "prompt_id": prompt_id,
                        "test_run_id": run_id,
                        "prompt_de": req.prompt_de,
                        "negative_prompt_de": req.negative_prompt,
                        "translated_prompt": translated_prompt,
                        "translated_negative_prompt": translated_negative,
                        "workflow_template": req.workflow_template or "default",
                        "checkpoint": req.checkpoint or "",
                        "ollama_model": req.ollama_model,
                        "steps": steps,
                        "cfg": cfg,
                        "actual_seed": actual_seed,
                        "width": req.width,
                        "height": req.height,
                        "sampler": req.sampler,
                        "scheduler": req.scheduler,
                        "image_count": req.image_count,
                        "username": username,
                    }
                    image_id = _save_to_gallery(username, img_resp.content, ct, meta)
                    run["gallery_ids"].append(image_id)
                    _delete_comfyui_output(
                        img["filename"], img.get("subfolder", ""), img.get("type", "output")
                    )
                except Exception as exc:
                    run["errors"].append(
                        f"steps={steps}, cfg={cfg}: Galerie-Fehler: {exc}"
                    )

            run["current"] += 1

        if not run.get("cancelled"):
            run["status"] = "done"
            _gen_logger.info(
                "TEST_RUN_DONE run_id=%s images=%d errors=%d",
                run_id, len(run["gallery_ids"]), len(run["errors"]),
            )

    except asyncio.CancelledError:
        run["status"] = "cancelled"
        raise
    except Exception as exc:
        run["status"] = "error"
        run["error"] = str(exc)
        _gen_logger.error("TEST_RUN_ERROR run_id=%s error=%r", run_id, str(exc))


@app.post("/api/admin/testrun", status_code=201)
async def admin_start_testrun(
    payload: TestRunRequest,
    session: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    """Start a parametric test run (admin only).

    Executes as an asyncio background task – continues even after browser close.
    Use ``GET /api/admin/testrun/{run_id}`` to poll for progress.
    """
    if payload.steps_from > payload.steps_to:
        raise HTTPException(
            status_code=400, detail="steps_from darf nicht größer als steps_to sein."
        )
    if payload.cfg_from > payload.cfg_to:
        raise HTTPException(
            status_code=400, detail="cfg_from darf nicht größer als cfg_to sein."
        )

    run_id = uuid.uuid4().hex[:12]
    run: dict[str, Any] = {
        "run_id": run_id,
        "status": "starting",
        "current": 0,
        "total": 0,
        "gallery_ids": [],
        "errors": [],
        "error": None,
        "cancelled": False,
        "seed_used": None,
        "translated_prompt": payload.translated_prompt or "",
        "translated_negative": payload.translated_negative_prompt or "",
        "request": payload,
        "username": session["username"],
    }
    _test_runs[run_id] = run
    asyncio.create_task(_test_run_worker(run_id, run))
    _gen_logger.info(
        "TEST_RUN_CREATED run_id=%s user=%s steps=%d-%d cfg=%.1f-%.1f step=%.2f",
        run_id, session["username"],
        payload.steps_from, payload.steps_to,
        payload.cfg_from, payload.cfg_to, payload.cfg_step,
    )
    return {"run_id": run_id, "status": "starting"}


@app.get("/api/admin/testrun/{run_id}")
async def admin_get_testrun(
    run_id: str,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, Any]:
    """Return the current status and progress of a test run."""
    run = _test_runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Test-Run nicht gefunden.")
    return {
        "run_id": run_id,
        "status": run["status"],
        "current": run["current"],
        "total": run["total"],
        "gallery_ids": list(run["gallery_ids"]),
        "errors": list(run["errors"]),
        "error": run.get("error"),
        "seed_used": run.get("seed_used"),
    }


@app.delete("/api/admin/testrun/{run_id}")
async def admin_cancel_testrun(
    run_id: str,
    _: dict[str, str] = Depends(require_admin),
) -> dict[str, str]:
    """Request cancellation of a running test run.

    The worker checks the ``cancelled`` flag between iterations – cancellation
    takes effect after the currently-generating image finishes.
    """
    run = _test_runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Test-Run nicht gefunden.")
    run["cancelled"] = True
    return {"status": "cancel_requested"}
