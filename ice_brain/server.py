"""
ice_brain – FastAPI server

Entry point:  python server.py
              uvicorn server:app --host 0.0.0.0 --port 8000

Startup sequence
----------------
1. Load GGUF models (router on P4, main on P100).
2. Initialise MySQL connection pool + run schema if needed.
3. Serve static WebUI from web/.
4. Accept OpenAI-compatible POST /v1/chat/completions.
"""

from __future__ import annotations

import asyncio
import json
import logging
import logging.handlers
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# Ensure the ice_brain directory itself is on sys.path so sibling imports work
# when running as `python server.py` from any directory.
_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import re
import secrets
from dataclasses import dataclass, field

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from db.connection import init_db
from llm_manager import LLMManager
from models import (
    MIN_PASSWORD_LENGTH,
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChangePasswordRequest,
    CreateUserRequest,
    LoginRequest,
    LoginResponse,
    SetPasswordRequest,
    UsageInfo,
)
from router import IntentRouter

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
_LOG_DIR = Path(os.environ.get("ICE_BRAIN_LOG_DIR", _HERE / "logs"))
_LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.handlers.RotatingFileHandler(
            _LOG_DIR / "ice_brain.log",
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        ),
    ],
)
logger = logging.getLogger("ice_brain")

# ---------------------------------------------------------------------------
# App + session store
# ---------------------------------------------------------------------------
app = FastAPI(title="ice_brain", version="0.1.0")


# ---------------------------------------------------------------------------
# Session management mit Timeout
# ---------------------------------------------------------------------------

@dataclass
class _Session:
    user_id: str
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)

    def is_expired(self, timeout_min: int = 30) -> bool:
        return (time.time() - self.last_active) > (timeout_min * 60)

    def touch(self) -> None:
        self.last_active = time.time()


# token → Session  (in-memory; cleared on restart)
_sessions: dict[str, _Session] = {}

# Globals – populated during startup
llm_manager: LLMManager = LLMManager()
background_llm_manager = llm_manager
intent_router: IntentRouter | None = None


def _new_token(user_id: str) -> str:
    token = secrets.token_hex(32)
    _sessions[token] = _Session(user_id=user_id)
    return token


def _resolve_token(token: str | None) -> str | None:
    """Return user_id for *token*, or None if invalid/missing/expired."""
    if not token:
        return None
    session = _sessions.get(token)
    if session is None:
        return None
    # Timeout aus config lesen (Standard: 30 Minuten)
    try:
        import config as _cfg  # noqa: PLC0415
        timeout = getattr(_cfg, "SESSION_TIMEOUT_MIN", 30)
    except ImportError:
        timeout = 30
    if session.is_expired(timeout):
        del _sessions[token]
        logger.debug("Session %s...%s für user %r abgelaufen und entfernt.", token[:8], token[-4:], session.user_id)
        return None
    session.touch()
    return session.user_id


def _cleanup_expired_sessions() -> None:
    """Abgelaufene Sessions aus dem Speicher entfernen."""
    try:
        import config as _cfg  # noqa: PLC0415
        timeout = getattr(_cfg, "SESSION_TIMEOUT_MIN", 30)
    except ImportError:
        timeout = 30
    expired = [t for t, s in _sessions.items() if s.is_expired(timeout)]
    for t in expired:
        del _sessions[t]
    if expired:
        logger.debug("Cleanup: %d abgelaufene Session(s) entfernt.", len(expired))


def _get_user_role(user_id: str) -> str:
    """Return the role of *user_id* from DB, default 'user'."""
    try:
        from db.connection import get_connection  # noqa: PLC0415
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT role FROM users WHERE user_id = %s", (user_id,))
            row = cursor.fetchone()
            cursor.close()
        return row[0] if row else "user"
    except Exception:  # noqa: BLE001
        return "user"


# ---------------------------------------------------------------------------
# Brute-force protection
# ---------------------------------------------------------------------------

@dataclass
class _LoginAttemptTracker:
    """Tracks failed login attempts per IP address."""
    failed_count: int = 0
    first_attempt: float = field(default_factory=time.time)
    blocked_until: float = 0.0


_login_attempts: dict[str, _LoginAttemptTracker] = {}
_blocked_ips_log: list[dict] = []  # Global memory for admin notifications

_MAX_FAILED_ATTEMPTS = 5
_BLOCK_DURATION_SEC = 60 * 60  # 60 minutes


def _get_client_ip(request: Request) -> str:
    """Extract client IP, respecting X-Forwarded-For behind a reverse proxy."""
    forwarded = request.headers.get("X-Forwarded-For") if os.environ.get("ICE_REQUIRE_AUTH") != "1" else None
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _is_ip_blocked(ip: str) -> bool:
    tracker = _login_attempts.get(ip)
    if tracker is None:
        return False
    if tracker.blocked_until > time.time():
        return True
    # Block expired – reset
    if tracker.blocked_until > 0:
        del _login_attempts[ip]
    return False


def _record_failed_login(ip: str, username: str) -> bool:
    """Record a failed attempt. Returns True if the IP is now blocked."""
    now = time.time()
    tracker = _login_attempts.get(ip)
    if tracker is None:
        tracker = _LoginAttemptTracker(failed_count=1, first_attempt=now)
        _login_attempts[ip] = tracker
        return False
    # Reset if older than block duration
    if now - tracker.first_attempt > _BLOCK_DURATION_SEC:
        tracker.failed_count = 1
        tracker.first_attempt = now
        return False
    tracker.failed_count += 1
    if tracker.failed_count >= _MAX_FAILED_ATTEMPTS:
        tracker.blocked_until = now + _BLOCK_DURATION_SEC
        _blocked_ips_log.append({
            "ip": ip,
            "blocked_at": datetime.now(timezone.utc).isoformat(),
            "attempts": tracker.failed_count,
            "last_username": username,
        })
        logger.warning(
            "IP %s blocked for 60 min after %d failed login attempts (last user: %r).",
            ip, tracker.failed_count, username,
        )
        return True
    return False


def _clear_failed_logins(ip: str) -> None:
    """Clear tracker on successful login."""
    _login_attempts.pop(ip, None)


def _pop_blocked_ips_for_admin() -> list[dict]:
    """Return and clear all blocked IP notifications for admin display."""
    if not _blocked_ips_log:
        return []
    items = list(_blocked_ips_log)
    _blocked_ips_log.clear()
    return items


# ---------------------------------------------------------------------------
# Startup / Shutdown
# ---------------------------------------------------------------------------

def _reset_wiki_cache_if_no_images() -> None:
    """One-time migration: clear stale wiki cache so it is rebuilt with image_url.

    Runs only when wiki_cache contains rows but NONE have image_url populated —
    i.e. the first startup after the image pipeline was added.  Subsequent
    startups are no-ops because at least one row will have image_url set.
    """
    from db.connection import get_connection  # noqa: PLC0415
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM wiki_cache")
        total = cursor.fetchone()[0]
        if total == 0:
            cursor.close()
            logger.info("Wiki cache is empty – no reset needed.")
            return
        cursor.execute("SELECT COUNT(*) FROM wiki_cache WHERE image_url IS NOT NULL")
        with_image = cursor.fetchone()[0]
        cursor.close()

    if with_image > 0:
        logger.info(
            "Wiki cache already has %d/%d entries with image_url – skipping one-time reset.",
            with_image, total,
        )
        return

    logger.info(
        "Wiki cache has %d entries but none have image_url – clearing for rebuild.", total
    )
    try:
        from db.connection import get_connection as _gc  # noqa: PLC0415
        with _gc() as conn:
            cursor = conn.cursor()
            # wiki_chunks has no FK cascade, delete explicitly first
            cursor.execute("DELETE FROM wiki_chunks")
            cursor.execute("DELETE FROM wiki_cache")
            # Reset enrichment flags so the enrichment worker rebuilds the cache
            cursor.execute("UPDATE user_memory SET enriched = FALSE, enriched_at = NULL")
            cursor.execute("UPDATE relation_memory SET enriched = FALSE, enriched_at = NULL")
            conn.commit()
            cursor.close()
        logger.info("Wiki cache cleared and enrichment flags reset – rebuild will start automatically.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Wiki cache reset failed: %s", exc)


@app.on_event("startup")
async def startup() -> None:
    global background_llm_manager  # noqa: PLW0603
    # 1. Load config
    try:
        import config  # noqa: PLC0415
        models_cfg = config.MODELS
    except ImportError:
        logger.error(
            "config.py not found!  Run:  cp config.py.example config.py  "
            "and fill in your model paths and MySQL credentials."
        )
        models_cfg = {}

    # Apply HF_TOKEN from config to environment (if set and not already in env)
    try:
        import config as _cfg_hf  # noqa: PLC0415
        hf_token = getattr(_cfg_hf, "HF_TOKEN", "")
        if hf_token and not os.environ.get("HF_TOKEN"):
            os.environ["HF_TOKEN"] = hf_token
            logger.info("HF_TOKEN set from config.py.")
    except ImportError:
        pass

    # Apply DEBUG_LOGGING flag: when True, set all ice_brain-related loggers to DEBUG level.
    try:
        import config as _cfg_debug  # noqa: PLC0415
        if getattr(_cfg_debug, "DEBUG_LOGGING", False):
            for _log_name in ("ice_brain", "router", "db.memory", "db.wiki", "workers.enrichment", "tools.wikipedia"):
                logging.getLogger(_log_name).setLevel(logging.DEBUG)
            # Also lower the root handler threshold so DEBUG messages are actually emitted.
            logging.getLogger().setLevel(logging.DEBUG)
            logger.info("DEBUG_LOGGING enabled – verbose logging active.")
    except ImportError:
        pass

    # 2. Use the existing llama-server when configured, otherwise load local models.
    remote_url = os.environ.get("ICE_REMOTE_LLM_URL")
    if remote_url:
        from remote_llm import RemoteLLMManager  # noqa: PLC0415
        global llm_manager  # noqa: PLW0603
        llm_manager = RemoteLLMManager(remote_url, os.environ.get("ICE_REMOTE_LLM_MODEL", "qwen3-30b-a3b"))
    elif models_cfg:
        failed = llm_manager.load_all(models_cfg)
        if failed:
            logger.critical(
                "ABORTING: %d model(s) could not be loaded: %s. "
                "Fix the errors above and restart the server.",
                len(failed), ", ".join(failed),
            )
            sys.exit(1)
    else:
        logger.warning("No model config – server starts without LLMs.")

    background_llm_manager = llm_manager
    cpu_model = os.environ.get("ICE_CPU_MODEL", "").strip()
    if cpu_model:
        from cpu_llm import CpuLLMManager  # noqa: PLC0415
        cpu_threads = int(os.environ.get("ICE_CPU_THREADS", "4"))
        if cpu_threads < 1:
            raise ValueError("ICE_CPU_THREADS muss mindestens 1 sein.")
        background_device = os.environ.get("ICE_BACKGROUND_DEVICE", "cpu").strip()
        background_llm_manager = CpuLLMManager(
            cpu_model, threads=cpu_threads, device=background_device,
        )

        async def load_cpu_model() -> None:
            while not background_llm_manager.is_ready("main"):
                try:
                    await asyncio.to_thread(background_llm_manager.load)
                except Exception:
                    logger.exception("Small background model load failed; retrying in five minutes.")
                    await asyncio.sleep(300)

        asyncio.create_task(load_cpu_model())

    # 3. Set up router
    global intent_router  # noqa: PLW0603
    intent_router = IntentRouter(background_llm_manager, model_name="router")

    # 4. Init DB (failures are also logged, not fatal for startup)
    try:
        init_db()
    except Exception as exc:  # noqa: BLE001
        if os.environ.get("ICE_REQUIRE_AUTH") == "1":
            raise RuntimeError("Database initialization failed") from exc
        logger.error("DB init failed: %s", exc)
        logger.error(
            "The server will run without database support until MySQL is reachable."
        )

    # 4b. One-time wiki cache rebuild: clear old entries that have no image_url so
    #     the enrichment worker re-fetches them with the new image pipeline.
    #     Only runs when wiki_cache rows exist but NONE have image_url populated yet.
    if os.environ.get("ICE_DB_PRECREATED") != "1":
        try:
            _reset_wiki_cache_if_no_images()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Wiki cache reset check failed (non-fatal): %s", exc)

    # 5. Ensure admin user exists
    try:
        from db.users import create_user, ensure_admin_user  # noqa: PLC0415
        admin_username = getattr(config, "ADMIN_USER", "admin") if "config" in sys.modules else "admin"
        if os.environ.get("ICE_REQUIRE_AUTH") == "1":
            from db.connection import get_connection  # noqa: PLC0415
            with get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND password_hash IS NOT NULL")
                admins = cursor.fetchone()[0]
                cursor.close()
            if not admins:
                password = os.environ.get("ICE_ADMIN_PASSWORD", "")
                if len(password) < MIN_PASSWORD_LENGTH:
                    raise RuntimeError(f"ICE_ADMIN_PASSWORD must contain at least {MIN_PASSWORD_LENGTH} characters")
                create_user(admin_username, role="admin", password=password)
        else:
            ensure_admin_user(admin_username)
    except Exception as exc:  # noqa: BLE001
        if os.environ.get("ICE_REQUIRE_AUTH") == "1":
            raise RuntimeError("Admin initialization failed") from exc
        logger.error("Could not ensure admin user: %s", exc)

    logger.info("ice_brain ready.  Model status: %s", llm_manager.get_status())

    # 6. Start background enrichment loop
    try:
        from workers.enrichment import enrichment_loop  # noqa: PLC0415
        from workers.research import research_loop, requeue_interrupted_jobs  # noqa: PLC0415
        from workers.review import review_loop, requeue_interrupted_reviews  # noqa: PLC0415
        await asyncio.to_thread(requeue_interrupted_jobs)
        await asyncio.to_thread(requeue_interrupted_reviews)
        asyncio.ensure_future(enrichment_loop(background_llm_manager))
        asyncio.ensure_future(research_loop(background_llm_manager))
        asyncio.ensure_future(review_loop(background_llm_manager, llm_manager))
        if not cpu_model:
            logger.info("Small background model unavailable; reviews can still use the main model.")
        logger.info("Enrichment background loop registered.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not start enrichment loop: %s", exc)

    # 7. Start background cleanup loop
    try:
        from workers.cleanup import cleanup_loop  # noqa: PLC0415
        asyncio.ensure_future(cleanup_loop(background_llm_manager))
        logger.info("Cleanup background loop registered.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not start cleanup loop: %s", exc)

    # 7. Pre-load embedding model so download/disk errors surface at startup
    try:
        from tools.embeddings import configure_embedding_device, load_embedding_model  # noqa: PLC0415
        emb_cfg = getattr(config, "EMBEDDING_MODEL", {}) if "config" in sys.modules else {}
        emb_gpu = emb_cfg.get("gpu") if isinstance(emb_cfg, dict) else None
        if emb_gpu is not None:
            configure_embedding_device(f"cuda:{emb_gpu}")
            logger.info("Embedding model will use GPU %d (cuda:%d).", emb_gpu, emb_gpu)
        if not load_embedding_model() and os.environ.get("ICE_REQUIRE_AUTH") == "1":
            raise RuntimeError("Embedding model could not be loaded")
    except Exception as exc:  # noqa: BLE001
        if os.environ.get("ICE_REQUIRE_AUTH") == "1":
            raise RuntimeError("Embedding model initialization failed") from exc
        logger.warning("Embedding model pre-load raised unexpected error: %s", exc)


# ---------------------------------------------------------------------------
# Background helpers
# ---------------------------------------------------------------------------

def _log_conversation_sync(user_id: str, user_msg: str, assistant_msg: str, intent: str) -> None:
    """Write conversation to DB (runs in background thread)."""
    try:
        from db.connection import get_connection  # noqa: PLC0415
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO conversation_log (user_id, role, content, model_used, intent) "
                "VALUES (%s, %s, %s, %s, %s)",
                (user_id, "user", user_msg, "main", intent),
            )
            cursor.execute(
                "INSERT INTO conversation_log (user_id, role, content, model_used, intent) "
                "VALUES (%s, %s, %s, %s, %s)",
                (user_id, "assistant", assistant_msg, "main", intent),
            )
            conn.commit()
            cursor.close()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to log conversation: %s", exc)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "models": llm_manager.get_status()}


@app.get("/ready")
async def readiness() -> Response:
    if not await asyncio.to_thread(llm_manager.is_ready, "main"):
        return JSONResponse(status_code=503, content={"status": "model not ready"})
    return JSONResponse(content={"status": "ok"})


# ---------------------------------------------------------------------------
# Auth routes
# ---------------------------------------------------------------------------

@app.post("/auth/login", response_model=LoginResponse)
async def auth_login(req: LoginRequest, request: Request, response: Response) -> LoginResponse:
    from db.users import authenticate  # noqa: PLC0415
    from db.connection import get_connection  # noqa: PLC0415

    client_ip = _get_client_ip(request)

    # Check if IP is blocked
    if _is_ip_blocked(client_ip):
        logger.warning("Blocked IP %s tried to login as %r.", client_ip, req.username)
        return JSONResponse(
            status_code=429,
            content={"error": "Zu viele fehlgeschlagene Anmeldeversuche. IP für 60 Minuten gesperrt."},
        )

    result = authenticate(req.username, req.password)
    if result is None:
        now_blocked = _record_failed_login(client_ip, req.username)
        if now_blocked:
            return JSONResponse(
                status_code=429,
                content={"error": "Zu viele fehlgeschlagene Anmeldeversuche. IP für 60 Minuten gesperrt."},
            )
        return JSONResponse(status_code=401, content={"error": "Ungültiger Benutzername oder Passwort."})

    # Success – clear attempts
    _clear_failed_logins(client_ip)

    user_id, first_login = result
    if first_login and os.environ.get("ICE_REQUIRE_AUTH") == "1":
        return JSONResponse(status_code=401, content={"error": "Konto nicht eingerichtet."})

    # Fetch role for response
    try:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT role FROM users WHERE user_id = %s", (user_id,))
            row = cursor.fetchone()
            cursor.close()
        role = row[0] if row else "user"
    except Exception:  # noqa: BLE001
        role = "user"

    # Check for blocked IP notifications if user is admin
    blocked_notifications = None
    if role == "admin":
        alerts = _pop_blocked_ips_for_admin()
        if alerts:
            blocked_notifications = alerts

    token = None if first_login else _new_token(user_id)
    if token and os.environ.get("ICE_REQUIRE_AUTH") == "1":
        response.set_cookie("ice_session", token, httponly=True, samesite="strict", path="/")
    return LoginResponse(
        user_id=user_id,
        username=req.username,
        role=role,
        first_login=first_login,
        token=token,
        security_alerts=blocked_notifications,
    )


@app.post("/auth/set-password")
async def auth_set_password(req: SetPasswordRequest) -> dict:
    if os.environ.get("ICE_REQUIRE_AUTH") == "1":
        return JSONResponse(status_code=403, content={"error": "Nicht verfügbar."})
    from db.users import is_first_login, set_password  # noqa: PLC0415
    from db.connection import get_connection  # noqa: PLC0415

    if not req.new_password or len(req.new_password) < MIN_PASSWORD_LENGTH:
        return JSONResponse(status_code=400, content={"error": f"Passwort muss mindestens {MIN_PASSWORD_LENGTH} Zeichen haben."})

    try:
        if not is_first_login(req.user_id):
            return JSONResponse(status_code=403, content={"error": "Passwort bereits gesetzt."})
        set_password(req.user_id, req.new_password)
    except Exception as exc:  # noqa: BLE001
        logger.error("set-password error: %s", exc)
        return JSONResponse(status_code=500, content={"error": str(exc)})

    try:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT username, role FROM users WHERE user_id = %s", (req.user_id,))
            row = cursor.fetchone()
            cursor.close()
        username = row[0] if row else req.user_id
        role = row[1] if row else "user"
    except Exception:  # noqa: BLE001
        username, role = req.user_id, "user"

    token = _new_token(req.user_id)
    return {"ok": True, "user_id": req.user_id, "username": username, "role": role, "token": token}


@app.post("/auth/create-user")
async def auth_create_user(req: CreateUserRequest) -> dict:
    user_id = _resolve_token(req.session_token)
    if not user_id:
        return JSONResponse(status_code=401, content={"error": "Nicht authentifiziert."})
    if _get_user_role(user_id) != "admin":
        return JSONResponse(status_code=403, content={"error": "Nur Administratoren können Benutzer anlegen."})
    username = req.username.strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", username):
        return JSONResponse(status_code=400, content={"error": "Benutzername: nur Buchstaben, Zahlen, Punkt, Unterstrich und Bindestrich."})
    from db.users import create_user  # noqa: PLC0415
    from mysql.connector import IntegrityError  # noqa: PLC0415
    alphabet = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789"
    password = "".join(secrets.choice(alphabet) for _ in range(12))
    try:
        create_user(username, password=password)
    except IntegrityError as exc:
        logger.warning("Cannot create user %r: %s", username, exc)
        return JSONResponse(status_code=409, content={"error": "Benutzer existiert bereits."})
    return {"username": username, "password": password}


@app.post("/auth/logout")
async def auth_logout(req: CreateUserRequest, response: Response) -> dict:
    _sessions.pop(req.session_token, None)
    response.delete_cookie("ice_session", path="/")
    return {"ok": True}


@app.post("/auth/change-password")
async def auth_change_password(req: ChangePasswordRequest, response: Response) -> dict:
    user_id = _resolve_token(req.session_token)
    if not user_id:
        return JSONResponse(status_code=401, content={"error": "Nicht authentifiziert."})
    from db.connection import get_connection  # noqa: PLC0415
    from db.users import set_password, verify_password  # noqa: PLC0415
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT password_hash FROM users WHERE user_id = %s", (user_id,))
        row = cursor.fetchone()
        cursor.close()
    if not row or not row[0] or not verify_password(req.current_password, row[0]):
        return JSONResponse(status_code=403, content={"error": "Aktuelles Passwort ist falsch."})
    set_password(user_id, req.new_password)
    for token, session in list(_sessions.items()):
        if session.user_id == user_id:
            _sessions.pop(token, None)
    response.delete_cookie("ice_session", path="/")
    return {"ok": True}


_WIKI_SNIPPET_MAX_CHARS = 800  # max characters per wiki chunk injected into the system prompt
_MAX_TOPIC_WORDS = 4           # max words to keep when extracting a search topic
_SHORT_MSG_WORD_THRESHOLD = 8  # messages with ≤ this many words are treated as follow-ups

# ---------------------------------------------------------------------------
# Streaming thinking-block filter
# ---------------------------------------------------------------------------

class _StreamThinkingFilter:
    """Stateful filter that strips <think>…</think> blocks from a token stream.

    Chunks arrive one at a time via :meth:`feed`.  A partial tag that straddles
    two chunks is handled by keeping a small look-ahead buffer.  Call
    :meth:`flush` once the stream is done to emit any buffered remainder.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self, strip: bool = True) -> None:
        self._strip = strip
        self._buf = ""
        self._in_think = False

    def feed(self, text: str) -> str:
        if not self._strip:
            return text
        self._buf += text
        out: list[str] = []
        while True:
            if self._in_think:
                end = self._buf.find(self._CLOSE)
                if end == -1:
                    # Still inside a think block – discard everything buffered.
                    self._buf = ""
                    break
                # Found closing tag – discard up to and including </think>.
                self._buf = self._buf[end + len(self._CLOSE):]
                self._in_think = False
            else:
                start = self._buf.find(self._OPEN)
                if start == -1:
                    # No opening tag – but keep the last (len(_OPEN)-1) chars
                    # buffered in case an opening tag straddles two chunks.
                    safe = max(0, len(self._buf) - (len(self._OPEN) - 1))
                    out.append(self._buf[:safe])
                    self._buf = self._buf[safe:]
                    break
                # Emit everything before <think>, then enter think-block mode.
                out.append(self._buf[:start])
                self._buf = self._buf[start + len(self._OPEN):]
                self._in_think = True
        return "".join(out)

    def flush(self) -> str:
        if not self._strip:
            remaining = self._buf
            self._buf = ""
            return remaining
        if self._in_think:
            # Incomplete think block at end of stream – discard.
            self._buf = ""
            self._in_think = False
            return ""
        remaining = self._buf
        self._buf = ""
        return remaining


# ---------------------------------------------------------------------------
# Correction detection + live Wikipedia lookup
# ---------------------------------------------------------------------------

# Anti-Halluzinations-Hinweis für den System-Prompt
_ANTI_HALLUCINATION_NOTE = (
    "\n\n⚠️ WICHTIGE REGELN:"
    "\n- Du hast KEINEN Internetzugang und kannst KEINE Websuchen durchführen."
    "\n- Erfinde NIEMALS URLs, Links, Webseiten oder Suchergebnisse."
    "\n- Wenn du etwas nicht weißt, sage es ehrlich. Halluziniere keine Fakten."
    "\n- Die Erinnerungsextraktion läuft erst nach deiner Antwort im Hintergrund."
    " Behaupte nicht, eine neue Information gespeichert zu haben; du erhältst keine Speicherbestätigung."
    "\n- Du darfst dein Trainingswissen zuerst verwenden. Suche NICHT vorsorglich bei jeder Sachfrage."
    " Suche nur, wenn der Benutzer ausdrücklich aktuelle oder überprüfte Fakten verlangt oder du selbst"
    " bei einer konkreten Tatsachenfrage unsicher bist. Sage bei Unsicherheit offen, was du nicht weißt."
    "\n- Nutze [WIKI_SEARCH: ...] wenn du Fakten nachschlagen musst."
    "\n- Wenn du Wikipedia-Daten erhältst, nutze NUR diese als Faktenquelle."
    "\n- LEBENSTATUS: Falls Wikipedia-Daten ein Sterbedatum oder einen Tod für eine Person enthalten,"
    " ist diese Person VERSTORBEN. Behaupte NIEMALS, dass sie noch lebt – auch nicht wenn dein"
    " Trainingswissen anderes nahelegt. Das Sterbedatum aus Wikipedia hat absolute Priorität."
    "\n- Nutze [WEB_SEARCH: ...] oder [NEWS_SEARCH: ...] für aktuelle Infos, Nachrichten und Sport."
    "\n- Wenn du Informationen aus Tools (Web, Wiki) verwendest, zitiere die Quelle immer"
    " mit einem Markdown-Link, z.B. [Artikelname](https://...) oder [Quelle](https://...)."
    "\n- Gib KEINE erfundenen Quellenangaben oder Links an."
    "\n- Beachte die vorgegebene bevorzugte Sprache des Benutzers."
)

# Detects death mentions in wiki content (German + English).
# Used to add an explicit DECEASED notice so small models don't contradict
# a death date with "still alive" statements from their training data.
_DEATH_RE = re.compile(
    r"(?:"
    r"\bgestorben\b"
    r"|\bstarb\b"
    r"|\bverstorben\b"
    r"|\bTodesdatum\b"
    r"|\bTod(?:estag)?\b"
    r"|\bdied\b"
    r"|\bdeath\b"
    r"|\bdeceased\b"
    r"|\bpassed away\b"
    r"|†"
    r")",
    re.IGNORECASE,
)

# Inserted into the prompt when death is detected in injected wiki content.
_DEATH_NOTICE = (
    "⚠️ LEBENSTATUS: Laut Wikipedia ist die unten beschriebene Person VERSTORBEN."
    " Behaupte NIEMALS, dass sie noch lebt."
)

# Detects a pasted German (or generic) Wikipedia article URL.
# Captures the URL-encoded article title from the path.
# Examples:
#   https://de.wikipedia.org/wiki/Dinslaken
#   https://de.wikipedia.org/wiki/Bürgermeister
#   http://de.wikipedia.org/wiki/Some_Article
_WIKI_URL_RE = re.compile(
    r"https?://(?:[a-z]{2}\.)?wikipedia\.org/wiki/([^\s\"'<>]+)",
    re.IGNORECASE,
)


def _extract_wiki_url_title(message: str) -> str | None:
    """Return the article title when the message contains a Wikipedia URL.

    The URL-encoded title (e.g. 'B%C3%BCrgermeister' or 'Dinslaken') is
    decoded and underscores are replaced with spaces.  Returns None when no
    Wikipedia URL is found.
    """
    m = _WIKI_URL_RE.search(message)
    if not m:
        return None
    try:
        from urllib.parse import unquote  # noqa: PLC0415
        raw = m.group(1)
        return unquote(raw).replace("_", " ").strip()
    except Exception:  # noqa: BLE001
        return None


# Phrases that signal the user is correcting the AI (German + common English)
_CORRECTION_RE = re.compile(
    r"(?:"
    r"da\s+bist\s+du\s+(?:aber\s+)?falsch"
    r"|du\s+liegst\s+(?:da\s+)?falsch"
    r"|das\s+stimmt\s+(?:so\s+)?nicht"
    r"|das\s+ist\s+(?:nicht|falsch|inkorrekt|wrong)"
    r"|du\s+(?:hast|liegst|bist)[^.!?]{0,40}(?:falsch|unrecht|irr(?:st|tu))"
    r"|falsch\s+informiert"
    r"|nicht\s+(?:korrekt|richtig|stimmt)"
    r"|aktualisier(?:e)?\s+dich"
    r"|inform(?:iere?)?\s+dich\s+(?:mal|bitte|doch)?"
    r"|schlag\s+(?:das\s+)?(?:mal\s+)?nach"
    r"|check\s+(?:das\s+)?(?:mal\s+)?nach"
    r"|wiki\s+(?:abfragen|nachschauen|nachschlagen)"
    r"|update\s+(?:dich|dein\s+wissen)"
    r"|korrigier(?:e)?\s+(?:dich|deine\s+(?:info|infos|angaben?))"
    # Death / obituary corrections
    r"|(?:er|sie|es)\s+ist\s+(?:gestorben|tot|verstorben)"
    r"|ist\s+(?:doch\s+)?(?:schon\s+)?(?:gestorben|tot|verstorben)"
    r"|(?:er|sie)\s+starb\b"
    r"|ist\s+(?:letztes?\s+(?:jahr|monat)|letzte\s+woche|kürzlich|neulich|gerade)\s+(?:gestorben|verstorben)"
    # "steht im Wiki / Wikipedia"
    r"|steht\s+(?:doch\s+)?(?:so\s+)?(?:auch\s+)?im\s+(?:wiki|wikipedia)"
    r"|steht\s+(?:auch\s+)?(?:so\s+)?(?:doch\s+)?im\s+(?:wiki|wikipedia)"
    r"|(?:das\s+)?steht\s+im\s+(?:artikel|wiki|wikipedia)"
    # "hast du vergessen"
    r"|hast\s+du\s+(?:das\s+)?vergessen"
    r"|das\s+hast\s+du\s+vergessen"
    r"|du\s+hast\s+(?:das\s+)?(?:wichtigste\s+)?vergessen"
    r")",
    re.IGNORECASE,
)

# Stopwords to strip when extracting a search topic from the correction message
_STOPWORDS = frozenset({
    # Articles
    "ein", "eine", "einer", "einen", "einem", "eines",
    "der", "die", "das", "dem", "den", "des",
    # Pronouns
    "du", "ich", "er", "sie", "es", "wir", "ihr", "man",
    "mich", "mir", "sich", "uns", "euch",
    "dich", "dein", "deine", "deiner", "deinem", "deinen",
    "mein", "meine", "meinem", "meinen", "meiner",
    # Common verbs
    "ist", "sind", "war", "waren", "wird", "werden", "wurde", "wurden",
    "hat", "haben", "hatte", "hatten", "habe", "hast",
    "sein", "bist", "bin", "seid",
    "liegst", "stehen", "steht", "standen", "kommen", "gehen", "machen",
    "sagen", "denk", "denke", "denken", "glaub", "glaube", "glauben",
    "weiß", "weißt", "wissen", "kann", "kannst", "können", "konnten",
    "musst", "muss", "müssen", "soll", "sollst", "sollen",
    "darf", "darfst", "dürfen", "magst", "möchte", "möchtest",
    "stimmt", "stimmen", "stimmst",
    "erzähl", "erzähle", "erzählen", "erzählst",
    "funktioniert", "funktionieren", "funktionierst",
    "bedeutet", "bedeuten", "heißt", "heißen",
    "kennt", "kennst", "kennen", "kenne",
    "erkläre", "erklär", "erklären",
    # Prepositions / conjunctions
    "über", "unter", "nach", "vor", "mit", "ohne", "von", "beim",
    "aus", "bei", "für", "an", "auf", "in", "zu", "zum", "zur",
    "durch", "gegen", "zwischen", "neben", "hinter", "ab", "seit",
    "bis", "außer", "wegen", "trotz",
    "und", "oder", "aber", "doch", "mal", "bitte", "denn", "weil",
    "dass", "wann", "wenn", "ob", "wie", "was", "wer", "wo", "woher",
    # Adjectives / adverbs frequently appearing in corrections
    "nicht", "kein", "keine", "keiner", "nein", "ja",
    "falsch", "falsche", "falschen", "falscher", "falsches",
    "richtig", "richtige", "richtigen", "korrekt", "inkorrekt",
    "wrong", "incorrect", "false",
    "da", "dort", "hier", "hin", "her", "also", "noch", "schon",
    "eben", "doch", "halt", "nur", "sehr", "ganz", "viel", "alle",
    # Generic nouns that are not useful as search topics
    "informationen", "infos", "info", "angaben", "daten", "aussage",
    "fakt", "fakten", "sache", "sachen", "zeug",
    # Correction / update verbs (full conjugated forms too)
    "aktualisier", "aktualisiere", "aktualisierst", "aktualisieren",
    "informier", "informiere", "informierst", "informieren",
    "schlag", "check", "wiki", "update", "korrigier",
    # Life-status verbs that carry no search value
    "lebt", "lebst", "leben", "lebte", "lebten", "lebend",
    "gestorben", "starb", "starben", "verstorben",
    "tot",
})

# Phrases that signal the user wants a refresh/update of information
_UPDATE_RE = re.compile(
    r"(?:"
    r"aktualisier"
    r"|update"
    r"|refresh"
    r"|neu\s+laden"
    r"|lad(?:e)?\s+neu"
    r"|frisch(?:e|es)?\s+(?:daten|infos|wissen)"
    r"|hol\s+(?:dir\s+)?(?:neue|aktuelle)"
    r")",
    re.IGNORECASE,
)

# Einfache Begrüßungen / Small-Talk – keine Wiki-Suche nötig
_GREETING_RE = re.compile(
    r"^\s*(?:hallo|hi|hey|moin|guten\s+(?:morgen|tag|abend)|gute\s+nacht|"
    r"servus|grüß\s+(?:gott|dich)|tschüss?|bye|ciao|danke|bitte|ja|nein|ok(?:ay)?|"
    r"good\s+(?:morning|evening|night)|hello|thanks?|yes|no)\s*[!.?]*\s*$",
    re.IGNORECASE,
)


def _detect_correction(message: str) -> bool:
    """Return True when the user's message signals a factual correction."""
    return bool(_CORRECTION_RE.search(message))


def _extract_correction_topic(message: str) -> str:
    """Extract a short search topic from a correction message.

    Strips the correction phrases and stopwords, then returns the most
    meaningful remaining words as a search query (max 4 words).

    Strategy: prefer words that appear capitalised in the middle of a sentence
    (German nouns / proper nouns) over lowercase common words.
    """
    # Remove the correction trigger phrase
    cleaned = _CORRECTION_RE.sub(" ", message)
    # Tokenise (keep alphanumerics + umlauts) together with their original form
    raw_tokens = re.findall(r"[A-Za-zÄÖÜäöüß0-9]+", cleaned)
    # Filter stopwords and very short tokens
    meaningful = [t for t in raw_tokens if t.lower() not in _STOPWORDS and len(t) > 2]
    if not meaningful:
        # Fallback: try whole message without correction phrases
        raw_tokens_full = re.findall(r"[A-Za-zÄÖÜäöüß0-9]+", message)
        meaningful = [t for t in raw_tokens_full if t.lower() not in _STOPWORDS and len(t) > 2]
    if not meaningful:
        return message.strip()

    # Separate into capitalized (likely German nouns / proper nouns) and the rest.
    # Capitalised words in German tend to be the actual topics (nouns).
    caps = [t for t in meaningful if t[0].isupper()]
    lower = [t for t in meaningful if not t[0].isupper()]

    # Build query: capitalized tokens first (in original order), then lowercase
    # tokens (in original order).  We no longer sort by length so that proper
    # names like "Chuck Norris" keep their natural word order.
    combined = caps + lower
    return " ".join(combined[:_MAX_TOPIC_WORDS])


def _extract_topic(message: str) -> str:
    """Extract a short search topic from any user message (not just corrections).

    Strips German/English question filler words (stopwords) and returns the
    remaining meaningful words in their **original order** (up to 4 words).
    This ensures "chuck norris" stays "chuck norris", not "norris chuck".
    """
    raw_tokens = re.findall(r"[A-Za-zÄÖÜäöüß0-9]+", message)
    meaningful = [t for t in raw_tokens if t.lower() not in _STOPWORDS and len(t) > 2]
    if not meaningful:
        return ""
    return " ".join(meaningful[:4])


_CURRENT_WEB_QUERY_RE = re.compile(
    r"\b(?:aktuell(?:e|en|er|es)?|heute|gestern|jetzt|live|preis(?:e)?|kostet|kosten|kurs|"
    r"version|release|veröffentlicht|neueste?n?|nachrichten|ergebnis(?:se)?|spielplan|"
    r"such(?:e|en)?|recherchier(?:e|en)?)\b",
    re.IGNORECASE,
)


def _needs_proactive_web_search(intent: str, message: str) -> bool:
    """Avoid network searches for general questions misclassified as web search."""
    return intent in {"news", "sports"} or (
        intent == "web_search" and bool(_CURRENT_WEB_QUERY_RE.search(message))
    )


# Patterns that suggest the user is asking about a specific topic
_TOPIC_QUESTION_RE = re.compile(
    r"(?:"
    r"kennst\s+du"
    r"|weiß(?:t)?\s+du"
    r"|sag\s+(?:mir|mal)"
    r"|erzähl"
    r"|was\s+(?:ist|sind|war|waren|bedeutet|weiß|macht|kann)"
    r"|wer\s+(?:ist|war|sind|waren)"
    r"|wo\s+(?:ist|liegt|befindet|gibt|war)"
    r"|wie\s+(?:ist|war|funktioniert|geht|heißt|alt|viele?|lange|oft|hoch|weit|kann|können)"
    r"|wann\s+(?:ist|war|wurde|hat|starb|geboren)"
    r"|can\s+you\s+tell"
    r"|do\s+you\s+know"
    r"|what\s+(?:is|are|was|were|does|did)"
    r"|who\s+(?:is|was|are)"
    r"|when\s+(?:is|was|did)"
    r"|where\s+(?:is|was|are)"
    r"|how\s+(?:many|much|long|often|high|far|old|is|are|was|were|does|do|did|can)"
    r"|gibt\s+es"
    r"|handelt\s+(?:es\s+)?sich"
    r"|erkl(?:är|aer)"
    r"|beschreib"
    r"|nenne\s+(?:mir)?"
    r"|zeig\s+(?:mir)?"
    r"|such\s+(?:mir|mal)?"
    r"|info(?:rmation(?:en)?)?\s+(?:über|zu|von)"
    r"|\?\s*$"
    r")",
    re.IGNORECASE,
)


def _is_explicit_topic_question(message: str) -> bool:
    """Only search Wikipedia when the user actually asks about a topic."""
    return bool(_TOPIC_QUESTION_RE.search(message))


# Present-tense "who is" questions about current role holders — ALWAYS trigger a
# live Wikipedia lookup regardless of whether cached data already exists, because
# the cached article might have been written before the current person took office.
_LIVE_ALWAYS_RE = re.compile(
    r"(?:"
    # German present tense: "wer ist [der/die] [role]"
    r"wer\s+(?:ist|sind)\b"
    r"|wer\s+(?:war\s+)?(?:der|die)\s+(?:aktuelle?|derzeitige?|jetzige?)\b"
    r"|(?:der|die)\s+(?:aktuelle?|derzeitige?|jetzige?|neue?)\s+\w+\s+(?:ist|heißt|war|lautet)\b"
    # English present tense
    r"|who\s+is\b"
    r"|who\s+are\b"
    r"|who\s+(?:is|are)\s+(?:the\s+)?(?:current|new|latest)\b"
    r")",
    re.IGNORECASE,
)


def _live_wiki_context_for_correction(message: str, limit: int = 2, prior_context: str = "") -> str:
    """Fetch fresh Wikipedia data for the topic being corrected.

    Returns a formatted string to be injected at the top of the system prompt
    as a hard instruction the model MUST follow.  Returns an empty string when
    the lookup fails or yields nothing.

    When the correction message itself contains no recognisable topic (e.g.
    "Er ist gestorben"), *prior_context* (the last few user messages joined as
    a string) is used as a fallback to find the subject of the correction.
    """
    topic = _extract_correction_topic(message)
    if not topic and prior_context:
        topic = _extract_topic(prior_context)
    if not topic:
        return ""
    logger.info("Live wiki lookup triggered by correction. Query: %r", topic)
    try:
        from tools.wikipedia import wiki_live_lookup  # noqa: PLC0415
        results = wiki_live_lookup(topic, limit=limit)
        if not results:
            logger.info("Live wiki lookup: no results for %r.", topic)
            return ""
        lines = [
            "⚠️ FAKTENKORREKTUR – WIKIPEDIA LIVE (HÖCHSTE PRIORITÄT):",
            "Du MUSST die folgenden Fakten als korrekt akzeptieren und in deiner Antwort verwenden.",
            "Diese Daten wurden soeben live von Wikipedia abgerufen.",
            "Sie überschreiben dein Trainingswissen vollständig.",
            "Antworte AUSSCHLIESSLICH auf Basis dieser Daten – ignoriere jede gegenteilige Annahme aus deinem Training.",
            "",
        ]
        for r in results:
            snippet = (r.get("full_text") or r.get("summary", ""))[:1200].replace("\n", " ").strip()
            lines.append(f"[{r['title']}] {snippet}")
            if r.get("source_url"):
                title = r.get("title", "Wikipedia")
                lines.append(f"  Quelle: [{title} – Wikipedia]({r['source_url']})")
            if r.get("image_url"):
                img_src = _img_src_for_result(r, message)
                if img_src:
                    lines.append(f"  Bild: ![{r.get('title', '')}]({img_src})")
        return "\n".join(lines)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Live wiki lookup failed (non-fatal): %s", exc)
        return ""


def _live_wiki_context_for_url(title: str) -> str:
    """Fetch a specific Wikipedia article by exact title and return it as a
    highest-priority FAKTENKORREKTUR block.

    Called when the user pastes a direct Wikipedia URL into the chat — they are
    explicitly pointing to an authoritative source so we must use that exact
    article, not a search result.
    """
    logger.info("Wikipedia URL detected – fetching article %r directly.", title)
    try:
        from tools.wikipedia import wiki_live_lookup_by_title  # noqa: PLC0415
        results = wiki_live_lookup_by_title(title)
        if not results:
            logger.info("wiki_live_lookup_by_title: article %r not found.", title)
            return ""
        lines = [
            "⚠️ FAKTENKORREKTUR – WIKIPEDIA LIVE (HÖCHSTE PRIORITÄT):",
            "Der Benutzer hat dir diesen Wikipedia-Artikel als Quelle angegeben.",
            "Du MUSST die folgenden Fakten als korrekt akzeptieren.",
            "Diese Daten wurden soeben live von Wikipedia abgerufen.",
            "Sie überschreiben dein Trainingswissen vollständig.",
            "Antworte AUSSCHLIESSLICH auf Basis dieser Daten.",
            "",
        ]
        for r in results:
            snippet = (r.get("full_text") or r.get("summary", ""))[:1200].replace("\n", " ").strip()
            lines.append(f"[{r['title']}] {snippet}")
            if r.get("source_url"):
                t = r.get("title", "Wikipedia")
                lines.append(f"  Quelle: [{t} – Wikipedia]({r['source_url']})")
            if r.get("image_url"):
                img_src = _img_src_for_result(r, title)
                if img_src:
                    lines.append(f"  Bild: ![{r.get('title', '')}]({img_src})")
        return "\n".join(lines)
    except Exception as exc:  # noqa: BLE001
        logger.warning("wiki_live_lookup_by_title failed (non-fatal): %s", exc)
        return ""



def _live_wiki_context_proactive(message: str, limit: int = 2) -> str:
    """Fetch Wikipedia data for the topic of a message when no cached data exists.

    Called as a fallback when the vector search returns nothing relevant.
    Uses a softer label than the correction variant so the model knows the
    information is background context rather than a verified correction.
    Returns an empty string when the lookup fails or yields nothing.
    """
    # Extract the actual search topic – never pass the raw user sentence to
    # Wikipedia, which would match on unrelated filler words and return wrong
    # articles (e.g. "lebt chuck norris noch ?" → "Joe Lewis", "Delta Force 2").
    query = _extract_topic(message) or message.strip()
    if not query:
        return ""
    logger.info("Proactive live wiki lookup. Query: %r", query)
    try:
        from tools.wikipedia import wiki_live_lookup  # noqa: PLC0415
        # Pass the full original message to wiki_live_lookup so that person
        # follow-up logic can detect role keywords (Bürgermeister etc.).
        results = wiki_live_lookup(query, limit=limit)
        if not results:
            logger.info("Proactive live wiki lookup: no results for %r.", query)
            return ""
        # Collect all snippet text up front so we can check for death mentions.
        snippets = [
            (r.get("full_text") or r.get("summary", ""))[:1000].replace("\n", " ").strip()
            for r in results
        ]
        combined_text = " ".join(snippets)
        lines = [
            "📡 WIKIPEDIA-FAKTEN (live abgerufen, VORRANG vor Trainingswissen – diese Fakten sind verbindlich):",
            "Nutze AUSSCHLIESSLICH diese Daten für Faktenantworten.",
        ]
        # When the Wikipedia content explicitly mentions a death, add a prominent
        # notice so small models don't contradict the death date with a "still
        # alive" claim sourced from their (now outdated) training data.
        if _DEATH_RE.search(combined_text):
            lines.append(_DEATH_NOTICE)
        lines.append("")  # blank separator before article content
        for r, snippet in zip(results, snippets):
            lines.append(f"[{r['title']}] {snippet}")
            if r.get("source_url"):
                title = r.get("title", "Wikipedia")
                lines.append(f"  Quelle: [{title} – Wikipedia]({r['source_url']})")
            if r.get("image_url"):
                img_src = _img_src_for_result(r, message)
                if img_src:
                    lines.append(f"  Bild: ![{r.get('title', '')}]({img_src})")
        return "\n".join(lines)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Proactive live wiki lookup failed (non-fatal): %s", exc)
        return ""


# ---------------------------------------------------------------------------
# Tool-use pattern parser (text-pattern based, no OpenAI function calling)
# ---------------------------------------------------------------------------

_TOOL_CALL_RE = re.compile(
    r"\[(SEARCH_MEMORY|SEARCH_RELATION|WIKI_SEARCH|WEATHER|WEB_SEARCH|NEWS_SEARCH)\s*:\s*([^\]]{1,256})\]",
    re.IGNORECASE,
)


class _ToolCallStreamFilter:
    """Keep tool markers out of streamed text, including across chunk boundaries."""

    def __init__(self) -> None:
        self.pending = ""
        self.calls: list[tuple[str, str]] = []

    def feed(self, text: str) -> str:
        self.pending += text
        out: list[str] = []
        while self.pending:
            start = self.pending.find("[")
            if start < 0:
                out.append(self.pending)
                self.pending = ""
                break
            out.append(self.pending[:start])
            self.pending = self.pending[start:]
            end = self.pending.find("]")
            if end < 0:
                if len(self.pending) <= 300:
                    break
                out.append(self.pending[0])
                self.pending = self.pending[1:]
                continue
            marker, self.pending = self.pending[:end + 1], self.pending[end + 1:]
            match = _TOOL_CALL_RE.fullmatch(marker)
            if match:
                self.calls.append((match.group(1).upper(), match.group(2).strip()))
            else:
                out.append(marker)
        return "".join(out)

    def flush(self) -> str:
        remaining, self.pending = self.pending, ""
        return remaining


_IMG_MARKDOWN_RE = re.compile(r'!\[[^\]]*\]\((?:/api/image/|https?://)[^)]+\)')


def _img_src_for_result(r: dict, query: str = "") -> str | None:
    """Return the best image src for a wiki result dict.

    Only show a portrait when the queried topic is exactly the article title.
    """
    image_url = r.get("image_url")
    if not image_url:
        return None
    topic = _extract_topic(query or r.get("query", ""))
    topic_terms = re.findall(r"[^\W_]+", topic.casefold(), re.UNICODE)
    title_terms = re.findall(r"[^\W_]+", r.get("title", "").casefold(), re.UNICODE)
    if not topic_terms or topic_terms != title_terms:
        return None
    try:
        from db.images import fetch_and_cache_url, link_image  # noqa: PLC0415
        img_id = fetch_and_cache_url(
            image_url, "wikipedia", r.get("title", "unknown"),
            alt_text=r.get("title", ""),
        )
        if img_id is not None:
            cache_id = r.get("id") or r.get("article_id")
            if cache_id is not None:
                link_image(img_id, "wiki_cache", cache_id)
            return f"/api/image/{img_id}?thumb=true"
    except Exception as exc_img:  # noqa: BLE001
        logger.warning("Wiki image caching failed (non-fatal): %s", exc_img)
    # Fallback: use original Wikipedia URL directly
    return image_url


def _extract_pending_images(*sections: str) -> list[str]:
    """Extract all /api/image/ Markdown snippets from context sections (deduplicated)."""
    seen: set[str] = set()
    images: list[str] = []
    for s in sections:
        for m in _IMG_MARKDOWN_RE.finditer(s):
            img = m.group()
            if img not in seen:
                seen.add(img)
                images.append(img)
    return images


def _parse_tool_calls(text: str) -> list[tuple[str, str]]:
    """Return list of (tool_name, query) tuples found in *text*."""
    return [(m.group(1).upper(), m.group(2).strip()) for m in _TOOL_CALL_RE.finditer(text)]


def _execute_tool_calls(
    tool_calls: list[tuple[str, str]],
    user_id: str,
) -> str:
    """Execute tool calls and return combined results as a formatted string."""
    if not tool_calls:
        return ""
    parts: list[str] = []
    for tool_name, query in tool_calls:
        try:
            if tool_name == "SEARCH_MEMORY":
                from db.memory import semantic_recall  # noqa: PLC0415
                results = semantic_recall(user_id, query, limit=5)
                if results:
                    lines = [f"[SEARCH_MEMORY: {query}]"]
                    for r in results:
                        lines.append(f"  - {r['content']} [{r.get('category','')}]")
                    parts.append("\n".join(lines))
            elif tool_name == "SEARCH_RELATION":
                from db.relations import find_relation, get_relation, get_relation_facts  # noqa: PLC0415
                relation_id = find_relation(user_id, query)
                if relation_id is not None:
                    rel = get_relation(relation_id)
                    facts = get_relation_facts(relation_id)
                    lines = [f"[SEARCH_RELATION: {query}]"]
                    if rel:
                        lines.append(f"  Name: {rel['name']}, Typ: {rel['relation_type']}")
                    for f in facts:
                        lines.append(f"  - {f['content']} [{f['category']}]")
                    parts.append("\n".join(lines))
            elif tool_name == "WIKI_SEARCH":
                from tools.wikipedia import wiki_live_lookup  # noqa: PLC0415
                results = wiki_live_lookup(query, limit=2)
                if results:
                    lines = [f"[WIKI_SEARCH: {query}]"]
                    for r in results:
                        snippet = (r.get("full_text") or r.get("summary", ""))[:600].replace("\n", " ")
                        lines.append(f"  [{r['title']}] {snippet}")
                        if r.get("source_url"):
                            title = r.get("title", "Wikipedia")
                            lines.append(f"  Quelle: [{title} – Wikipedia]({r['source_url']})")
                        if r.get("image_url"):
                            img_src = _img_src_for_result(r, query)
                            if img_src:
                                lines.append(f"  Bild: ![{r.get('title', '')}]({img_src})")
                    parts.append("\n".join(lines))
            elif tool_name == "WEATHER":
                from tools.weather import get_weather_for_user  # noqa: PLC0415
                result = get_weather_for_user(user_id, location_name=query if query else None)
                if result:
                    parts.append(f"[WEATHER: {query}]\n{result}")
            elif tool_name in ("WEB_SEARCH", "NEWS_SEARCH"):
                from tools.websearch import news_search, web_search  # noqa: PLC0415
                if tool_name == "NEWS_SEARCH":
                    results = news_search(query, max_results=5, timelimit="w")
                else:
                    results = web_search(query, max_results=5)
                if results:
                    lines = [f"[{tool_name}: {query}]"]
                    for r in results:
                        title = r.get("title", "")
                        url = r.get("url", "")
                        snippet = r.get("snippet", "")
                        date = r.get("date", "")
                        source = r.get("source", "")
                        entry = f"  [{title}]({url}) – {snippet}"
                        if date or source:
                            entry += f" ({source}, {date})" if source and date else f" ({source or date})"
                        lines.append(entry)
                    parts.append("\n".join(lines))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Tool call %s(%r) failed: %s", tool_name, query, exc)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# GPU stats helpers
# ---------------------------------------------------------------------------

_gpu_stats_cache: dict = {"data": None, "ts": 0.0}
_GPU_STATS_TTL = 2.0  # seconds between real queries


def _query_gpu_stats() -> dict:
    """Query per-GPU utilisation via pynvml (preferred) or nvidia-smi."""
    try:
        import pynvml  # noqa: PLC0415
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        gpus = []
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            try:
                temp: int | None = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            except Exception:  # noqa: BLE001
                temp = None
            gpus.append({
                "index": i,
                "name": name,
                "util_pct": util.gpu,
                "mem_util_pct": util.memory,
                "mem_used_mb": mem.used // (1024 * 1024),
                "mem_total_mb": mem.total // (1024 * 1024),
                "temp_c": temp,
            })
        return {"gpus": gpus, "source": "nvml"}
    except Exception:  # noqa: BLE001
        pass

    # Fallback: nvidia-smi subprocess
    import subprocess  # noqa: PLC0415
    try:
        result = subprocess.run(  # noqa: S603
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=5, check=False,
        )
        gpus = []
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            gpus.append({
                "index": int(parts[0]) if parts[0].isdigit() else 0,
                "name": parts[1],
                "util_pct": int(parts[2]) if parts[2].isdigit() else 0,
                "mem_util_pct": None,
                "mem_used_mb": int(parts[3]) if parts[3].isdigit() else 0,
                "mem_total_mb": int(parts[4]) if parts[4].isdigit() else 0,
                "temp_c": int(parts[5]) if parts[5].isdigit() else None,
            })
        return {"gpus": gpus, "source": "nvidia-smi"}
    except Exception as exc:  # noqa: BLE001
        return {"gpus": [], "error": str(exc)}





def _wiki_context_for_message(message: str, limit: int = 3, min_score: float = 0.55) -> str:
    """Search cached wiki chunks for *message* and format as a prompt section.

    Returns an empty string when no relevant chunks are found, when the
    embedding model is not yet loaded, or on any error (non-fatal).
    """
    if not message or len(message.strip()) < 4:
        return ""

    # Begrüßungen und Small-Talk überspringen – keine Wiki-Suche nötig
    if _GREETING_RE.match(message):
        return ""

    try:
        from db.wiki import search_wiki_chunks  # noqa: PLC0415
        logger.debug("Wiki search: querying chunks for message %r (limit=%d, min_score=%.2f)", message, limit, min_score)
        results = search_wiki_chunks(message, limit=limit)
        if not results:
            logger.debug("Wiki search: no chunks in DB (nothing indexed yet).")
            return ""
        logger.debug(
            "Wiki search: %d chunk(s) returned. Scores: %s",
            len(results),
            ", ".join(f"{r['title']!r}={r['score']:.3f}" for r in results),
        )
        from tools.wikipedia import _title_matches_query  # noqa: PLC0415
        relevant = [
            r for r in results
            if r["score"] >= min_score and _title_matches_query(message, r["title"])
        ]
        if not relevant:
            logger.debug(
                "Wiki search: no chunks above threshold %.2f – best score was %.3f (%r).",
                min_score,
                results[0]["score"] if results else 0.0,
                results[0]["title"] if results else "",
            )
            # Title-based fallback: when the embedding fails to surface the
            # right article (common for proper-name queries buried in meta-
            # questions), do a direct SQL title match.  This reliably finds
            # e.g. "Martin Schindler" even when cosine similarity scores it
            # below threshold.
            from db.wiki import search_wiki_chunks_by_title  # noqa: PLC0415
            title_hits = [
                r for r in search_wiki_chunks_by_title(message, limit=limit)
                if _title_matches_query(message, r["title"])
            ]
            if title_hits:
                logger.debug(
                    "Wiki search: title-based fallback found %d chunk(s): %s",
                    len(title_hits),
                    ", ".join(f"{r['title']!r}" for r in title_hits),
                )
                relevant = title_hits
            else:
                return ""

        # Relevanzfilter: Prüfen ob signifikante Wörter der Nachricht in Chunk-Titeln vorkommen
        sig_words = [
            w.lower() for w in re.findall(r"[A-Za-zÄÖÜäöüß]{4,}", message)
            if w.lower() not in _STOPWORDS
        ]
        if sig_words:
            titles_lower = " ".join(r["title"].lower() for r in relevant)
            if not any(w in titles_lower for w in sig_words):
                logger.debug(
                    "Wiki search: Relevanztreffer-Titel passen nicht zur Anfrage (Wörter: %s) – verworfen.",
                    ", ".join(sig_words[:5]),
                )
                return ""

        # Sort chunks: the article whose title most closely matches the query comes first.
        # We score by (matching entity-word count) / (title word count) so that "Chuck Norris"
        # ranks above "Chuck Norris Facts" when searching for "chuck norris".
        if sig_words and len(relevant) > 1:
            def _title_specificity(r: dict) -> float:
                title_words = re.findall(r"[A-Za-zÄÖÜäöüß0-9]+", r["title"].lower())
                if not title_words:
                    return 0.0
                matches = sum(1 for w in sig_words if w in title_words)
                return matches / len(title_words)
            relevant.sort(key=_title_specificity, reverse=True)

        logger.debug(
            "Wiki search: %d relevant chunk(s) injected into prompt: %s",
            len(relevant),
            ", ".join(f"{r['title']!r} (score={r['score']:.3f})" for r in relevant),
        )
        # Collect all snippet text up front so we can check for death mentions.
        snippets = [
            r["content"][:_WIKI_SNIPPET_MAX_CHARS].replace("\n", " ").strip()
            for r in relevant
        ]
        combined_text = " ".join(snippets)
        lines = [
            "📚 Wikipedia-Fakten (VORRANG vor Trainingswissen – diese Fakten sind verbindlich):"
        ]
        # When the Wikipedia content explicitly mentions a death, add a prominent
        # notice so small models don't contradict the death date with a "still
        # alive" claim sourced from their (now outdated) training data.
        if _DEATH_RE.search(combined_text):
            lines.append(_DEATH_NOTICE)
        for idx, (r, snippet) in enumerate(zip(relevant, snippets)):
            if idx == 0:
                lines.append(f"[{r['title']}] (Hauptartikel – Fakten wie Geburtsdaten, Sterbedaten etc. aus diesem Artikel haben Vorrang) {snippet}")
            else:
                lines.append(f"[{r['title']}] (Zusatzartikel) {snippet}")

        # Inject cached images for each unique article (deduplicated by article_id)
        seen_article_ids: set[int] = set()
        for r in relevant:
            article_id = r.get("article_id")
            if not r.get("image_url") or not article_id or article_id in seen_article_ids:
                continue
            seen_article_ids.add(article_id)
            img_src = _img_src_for_result(r, message)
            if img_src:
                lines.append(f"  Bild: ![{r['title']}]({img_src})")

        return "\n".join(lines)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Wiki context search failed (non-fatal): %s", exc)
        return ""



def _web_search_context(query: str, is_news: bool = False) -> str:
    """Perform a DuckDuckGo search and format the results as a prompt section.

    Returns a formatted string to be injected into the system prompt, or ""
    on error / when the package is not installed.
    """
    try:
        from tools.websearch import news_search, web_search  # noqa: PLC0415
        if is_news:
            results = news_search(query, max_results=5, timelimit="w")
            header = "📰 AKTUELLE NACHRICHTEN (DuckDuckGo, live abgerufen):"
        else:
            results = web_search(query, max_results=5)
            header = "🌐 WEB-SUCHERGEBNISSE (DuckDuckGo, live abgerufen):"
        if not results:
            logger.info("Web search returned no results for query %r.", query)
            return ""
        lines = [
            header,
            "Nutze diese Ergebnisse als Grundlage deiner Antwort und zitiere die Quellen mit Markdown-Links.",
            "",
        ]
        for r in results:
            title = r.get("title", "")
            url = r.get("url", "")
            snippet = r.get("snippet", "")
            date = r.get("date", "")
            source = r.get("source", "")
            meta = f" ({source}, {date})" if source and date else (f" ({source})" if source else (f" ({date})" if date else ""))
            if url:
                lines.append(f"- **[{title}]({url})**{meta}: {snippet}")
            else:
                lines.append(f"- **{title}**{meta}: {snippet}")
        return "\n".join(lines)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Web search context failed (non-fatal): %s", exc)
        return ""


@app.get("/v1/gpu-stats")
async def get_gpu_stats(request: Request) -> dict:
    """Return per-GPU utilisation stats (cached for up to 2 s)."""
    if os.environ.get("ICE_REQUIRE_AUTH") == "1" and not _resolve_token(request.cookies.get("ice_session")):
        raise HTTPException(status_code=401, detail="Nicht authentifiziert.")
    now = time.monotonic()
    if _gpu_stats_cache["data"] is not None and now - _gpu_stats_cache["ts"] < _GPU_STATS_TTL:
        return _gpu_stats_cache["data"]  # type: ignore[return-value]
    data = await asyncio.get_running_loop().run_in_executor(None, _query_gpu_stats)
    _gpu_stats_cache["data"] = data
    _gpu_stats_cache["ts"] = now
    return data


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completion(
    request: ChatCompletionRequest,
    background_tasks: BackgroundTasks,
) -> ChatCompletionResponse:
    # Abgelaufene Sessions periodisch bereinigen
    _cleanup_expired_sessions()

    # In integrated mode, never trust the caller-provided user ID.
    authed_user_id = _resolve_token(request.session_token)
    if os.environ.get("ICE_REQUIRE_AUTH") == "1" and not authed_user_id:
        return JSONResponse(status_code=401, content={"error": "Nicht authentifiziert."})
    user_id = authed_user_id or request.user or "default"
    last_message = request.messages[-1].content if request.messages else ""

    from db.language import get_response_language, parse_language_preference, set_response_language  # noqa: PLC0415
    language_preference = parse_language_preference(last_message)
    if language_preference:
        if not authed_user_id:
            return JSONResponse(status_code=401, content={"error": "Zum Speichern der Sprache ist eine Anmeldung erforderlich."})
        try:
            await asyncio.to_thread(set_response_language, authed_user_id, language_preference)
        except Exception:
            logger.exception("Could not save response language for user %r", authed_user_id)
            return JSONResponse(status_code=500, content={"error": "Die Sprachpräferenz konnte nicht gespeichert werden."})
        return ChatCompletionResponse(
            model=request.model,
            choices=[ChatCompletionChoice(message=ChatMessage(
                role="assistant",
                content=f"Deine bevorzugte Antwortsprache ist jetzt {language_preference}.",
            ))],
            router_intent="language_preference",
        )

    review_request = re.fullmatch(
        r"\s*analysier(?:e)?\s+die\s+letzten\s+(\d+|ein(?:en)?|zwei|drei|vier|fünf|sieben)\s+tage?"
        r"\s+(?:mit\s+(?:dem\s+)?(hauptmodell|cpu(?:-modell)?)\s+neu"
        r"|neu(?:\s+mit\s+(?:dem\s+)?(hauptmodell|cpu(?:-modell)?))?)\s*[.!]?\s*",
        last_message, re.IGNORECASE,
    )
    rebuild_request = re.fullmatch(
        r"\s*(?:analysier(?:e)?\s+komplett\s+neu"
        r"(?:\s*,?\s*um\s+das\s+gedächtnis\s+neu\s+aufzubauen)?"
        r"|gedächtnis\s+komplett\s+neu\s+aufbauen)"
        r"(?:\s+mit\s+(?:dem\s+)?(hauptmodell|cpu(?:-modell)?))?"
        r"(?:\s+(?:und\s+)?(mit|ohne)\s+(?:sichtbarem\s+)?fortschritt)?"
        r"\s*[.!?]?\s*",
        last_message,
        re.IGNORECASE,
    )
    review_status = re.fullmatch(r"\s*analyse\s+status(?:\s+(\d+))?\s*[.!?]?\s*", last_message, re.IGNORECASE)
    review_apply = re.fullmatch(r"\s*analyse\s+anwenden\s+(\d+)(?:\s+(\d+))?\s*[.!]?\s*", last_message, re.IGNORECASE)
    if review_request or rebuild_request or review_status or review_apply:
        if not authed_user_id:
            return JSONResponse(status_code=401, content={"error": "Für die Neuanalyse ist eine Anmeldung erforderlich."})
        from db.review import apply_review, create_memory_rebuild, create_review, get_review  # noqa: PLC0415
        try:
            if rebuild_request:
                requested_model = (rebuild_request.group(1) or "cpu").lower()
                model_name = "main" if requested_model == "hauptmodell" else "cpu"
                show_progress = rebuild_request.group(2) == "mit"
                if model_name == "cpu" and not os.environ.get("ICE_CPU_MODEL", "").strip():
                    return JSONResponse(status_code=503, content={"error": "Das kleine Neuanalysemodell ist nicht konfiguriert. Alternativ: 'analysiere komplett neu mit Hauptmodell'."})
                selected_manager = llm_manager if model_name == "main" else background_llm_manager
                if not selected_manager.is_ready("main"):
                    return JSONResponse(status_code=503, content={"error": "Das ausgewählte Modell ist momentan nicht verfügbar."})
                review_id = await asyncio.to_thread(
                    create_memory_rebuild, authed_user_id, model_name, show_progress,
                )
                reply = (
                    f"Gedächtnis-Neuaufbau #{review_id} ist vorgemerkt. Alle gespeicherten Nutzernachrichten "
                    f"werden mit {'dem Hauptmodell' if model_name == 'main' else 'dem kleinen Modell'} ausgewertet. "
                    "Es werden nur neue, belegte persönliche Fakten vorgeschlagen; bestehende Erinnerungen bleiben unverändert. "
                    f"Mit `Analyse Status {review_id}` kannst du die Vorschläge"
                    f"{' und den Fortschritt sehen' if show_progress else ' prüfen'}."
                )
            elif review_request:
                token = review_request.group(1).lower()
                words = {"ein": 1, "einen": 1, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "sieben": 7}
                days = int(token) if token.isdigit() else words[token]
                requested_model = (review_request.group(2) or review_request.group(3) or "cpu").lower()
                model_name = "main" if requested_model == "hauptmodell" else "cpu"
                if model_name == "cpu" and not os.environ.get("ICE_CPU_MODEL", "").strip():
                    return JSONResponse(status_code=503, content={"error": "Das kleine Neuanalysemodell ist nicht konfiguriert. Alternativ: 'analysiere die letzten 2 Tage mit Hauptmodell neu'."})
                selected_manager = llm_manager if model_name == "main" else background_llm_manager
                if not selected_manager.is_ready("main"):
                    return JSONResponse(status_code=503, content={"error": "Das ausgewählte Modell ist momentan nicht verfügbar."})
                review_id = await asyncio.to_thread(create_review, authed_user_id, days, model_name)
                device = os.environ.get("ICE_BACKGROUND_DEVICE", "cpu")
                small_model_label = "Kleines GPU-Modell" if device.startswith("cuda") else "Kleines CPU-Modell"
                reply = (
                    f"Neuanalyse #{review_id} der letzten {days} Tage ist vorgemerkt. "
                    f"Modell: {'Hauptmodell' if model_name == 'main' else small_model_label}. "
                    f"Mit `Analyse Status {review_id}` zeige ich die Vorschläge. "
                    "Es wird nichts ohne Bestätigung geändert; Gespräche bleiben erhalten."
                )
            elif review_apply:
                review_id = int(review_apply.group(1))
                candidate_id = int(review_apply.group(2)) if review_apply.group(2) else None
                count = await asyncio.to_thread(apply_review, authed_user_id, review_id, candidate_id)
                reply = f"Analyse #{review_id}: {count} Vorschlag übernommen. Gesprächsprotokolle und gemeinsame Quellen bleiben erhalten."
            else:
                review_id = int(review_status.group(1)) if review_status.group(1) else None
                review = await asyncio.to_thread(get_review, authed_user_id, review_id)
                if review is None:
                    reply = "Keine passende Neuanalyse gefunden."
                else:
                    (review_id, days, status, checked, error, model_name, version,
                     review_type, show_progress, total_count, proposals) = review
                    labels = {"queued": "wartet", "running": "läuft", "completed": "fertig", "applied": "angewendet", "failed": "fehlgeschlagen"}
                    device = os.environ.get("ICE_BACKGROUND_DEVICE", "cpu")
                    model_label = "Hauptmodell" if model_name == "main" else (
                        "Kleines GPU-Modell" if device.startswith("cuda") else "Kleines CPU-Modell"
                    )
                    if review_type == "rebuild":
                        reply = f"**Gedächtnis-Neuaufbau #{review_id}:** {labels.get(status, status)}, gesamte gespeicherte Gesprächshistorie, Modell: {model_label}."
                        if status == "completed":
                            reply += f" {checked} Nachrichten ausgewertet."
                        elif show_progress and total_count:
                            reply += f" Fortschritt: {checked} von {total_count} Nachrichten."
                    else:
                        reply = f"**Analyse #{review_id}:** {labels.get(status, status)}, Zeitraum {days} Tage, Modell: {model_label}, {checked} Erinnerungen geprüft."
                    if error:
                        reply += f"\n{'Hinweis' if status == 'completed' else 'Fehler'}: {error}"
                    if status == "completed":
                        if version not in {2, 3}:
                            reply += "\nDiese alte Vorschau ist nicht mehr anwendbar. Bitte erneut analysieren."
                        if not proposals and review_type == "rebuild":
                            reply += (
                                "\nEs wurden keine neuen persönlichen Fakten vorgeschlagen. Der bestehende Speicher blieb unverändert. "
                                "Das ist keine Garantie, dass alle gespeicherten Fakten korrekt oder vollständig sind."
                            )
                        elif not proposals:
                            reply += (
                                "\nKeine gültigen Änderungen vorgeschlagen. Das bestätigt nicht, dass alle Erinnerungen korrekt sind. "
                                "Fehlende Belege oder Modellfehler können eine Bereinigung verhindern. "
                                "Du kannst mit Hauptmodell erneut analysieren oder Einträge unter „Erinnerungen / Wiki“ manuell löschen."
                            )
                        else:
                            for (action, source, memory_id, content, proposed, reason, evidence, category,
                                 temporal, ttl_hours, relation_name, relation_type, candidate_id) in proposals:
                                title = {
                                    "delete": "Manuell prüfen (möglicherweise entfernen)", "replace": "Verfeinern", "add": "Neu",
                                    "unlink": "Verknüpfung entfernen", "move_to_relation": "Zu Beziehung verschieben",
                                }[action]
                                kind = "persönliche Erinnerung" if source in {"user_memory", "memory_knowledge_link"} else "Beziehungserinnerung"
                                reply += f"\n\n**Vorschlag #{candidate_id} – {title} ({kind}):** {content if action != 'add' else proposed}"
                                if action == "delete":
                                    reply += f"\nErinnerungs-ID: {memory_id} ({source}); nur manuell prüfbar."
                                if action in {"replace", "move_to_relation"}:
                                    reply += f"\n→ {proposed}"
                                    if action == "move_to_relation":
                                        reply += f"\nBeziehung: {relation_name} ({relation_type})"
                                if action in {"add", "replace", "move_to_relation"} and category and temporal:
                                    duration = f"; läuft in {ttl_hours} Stunden ab" if ttl_hours else "; ohne Ablaufdatum"
                                    reply += f"\nKategorie: {category}; {temporal}{duration}"
                                label = "Artikel" if action == "unlink" else "Beleg"
                                reply += f"\nGrund: {reason}\n{label}: „{evidence}“"
                            if version in {2, 3}:
                                reply += (
                                    f"\n\nPrüfe jeden Vorschlag und Beleg einzeln. Mit `Analyse anwenden {review_id} <Vorschlag-ID>` "
                                    "bestätigst du nur diesen Vorschlag. Löschhinweise können nur unter „Erinnerungen / Wiki“ manuell umgesetzt werden. "
                                    "Ein fehlender Beleg beweist keinen Fehler."
                                )
            return ChatCompletionResponse(
                model=request.model,
                choices=[ChatCompletionChoice(message=ChatMessage(role="assistant", content=reply))],
                router_intent="review",
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        except Exception:
            logger.exception("Memory review command failed for user %r", authed_user_id)
            return JSONResponse(status_code=500, content={"error": "Die Neuanalyse ist momentan nicht verfügbar."})

    research_request = re.match(
        r"^\s*informier(?:e)?\s+dich\s+(?:(umfassend)\s+)?(?:über|ueber)\s+(.+?)\s*[.!]?\s*$",
        last_message, re.IGNORECASE | re.DOTALL,
    )
    statistics_request = re.match(
        r"^\s*(?:(?:zeige?|gib)\s+(?:mir\s+)?(?:meine?\s+|die\s+)?)?"
        r"(?:wissensstatistik|statistik|recherchestatus)\s*[?.!]?\s*$",
        last_message, re.IGNORECASE,
    )
    if user_id != "default" and (research_request or statistics_request):
        from db.research import create_job, statistics  # noqa: PLC0415
        try:
            if research_request:
                comprehensive, topic = bool(research_request.group(1)), research_request.group(2).strip()
                job_id = await asyncio.to_thread(create_job, user_id, topic, comprehensive)
                label = "Größere" if comprehensive else "Kleine"
                reply = (
                    f"{label} Recherche #{job_id} zu „{topic}“ ist vorgemerkt. "
                    "Sie läuft im Hintergrund auf der CPU. Mit „Statistik“ siehst du den Status."
                )
            else:
                stats = await asyncio.to_thread(statistics, user_id)
                reply = f"**Dein Wissen:** {stats['memories']} Erinnerungen, {stats['sources']} verknüpfte Wikipedia-Quellen."
                if os.environ.get("ICE_CPU_MODEL"):
                    state = "bereit" if background_llm_manager.is_ready("main") else "lädt oder nicht verfügbar"
                    device = os.environ.get("ICE_BACKGROUND_DEVICE", "cpu")
                    device_label = "GPU" if device.startswith("cuda") else "CPU"
                    reply += f"\n**Kleines Modell ({device_label}):** {state}."
                if stats["jobs"]:
                    labels = {"queued": "wartet", "running": "läuft", "completed": "fertig", "failed": "fehlgeschlagen"}
                    reply += "\n\n**Letzte Recherchen:**"
                    for job_id, topic, status, count, error in stats["jobs"]:
                        reply += f"\n- #{job_id} {topic}: {labels.get(status, status)}, {count} Quellen"
                        if error:
                            reply += f" – {error}"
            return ChatCompletionResponse(
                model=request.model,
                choices=[ChatCompletionChoice(message=ChatMessage(role="assistant", content=reply))],
                router_intent="research",
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        except Exception:
            logger.exception("Research command failed for user %r", user_id)
            return JSONResponse(status_code=500, content={"error": "Die Rechercheverwaltung ist momentan nicht verfügbar."})

    # ── Help command: "help" / "hilfe" ────────────────────────────────────
    if re.match(r"^\s*(help|hilfe)\s*$", last_message, re.IGNORECASE):
        is_admin = bool(authed_user_id and _get_user_role(authed_user_id) == "admin")
        help_lines = [
            "**ice_brain – Verfügbare Befehle**",
            "",
            "**Allgemeine Befehle** (für alle Benutzer):",
            "  `help` / `hilfe` – Diese Hilfeseite anzeigen",
            "",
            "**Konversation:**",
            "  Schreibe einfach deine Frage oder Nachricht – ice_brain antwortet.",
            "  Persönliche Informationen können im Hintergrund extrahiert und später abgerufen werden.",
            "",
            "**Hintergrundrecherche:**",
            "  `informiere dich über <Thema>` – kleine Wikipedia-Recherche starten",
            "  `informiere dich umfassend über <Thema>` – größere Recherche starten",
            "  `Statistik` – eigene Erinnerungen und Rechercheaufträge anzeigen",
            "  `analysiere die letzten 2 Tage neu` – Analyse mit kleinem GPU-Modell; für das Hauptmodell `neu mit Hauptmodell`",
            "  `Analysiere komplett neu um das Gedächtnis neu aufzubauen` – gesamte gespeicherte Historie prüfen; "
            "`… mit Fortschritt` zeigt verarbeitete Nachrichten; "
            "`Analyse Status` – Vorschläge anzeigen; `Analyse anwenden <Analyse-ID> <Vorschlag-ID>` – einzeln bestätigen",
        ]
        if is_admin:
            help_lines += ["", "**Administrator-Befehle:**"]
            if os.environ.get("ICE_REQUIRE_AUTH") == "1":
                help_lines.append("  Benutzer können über die Benutzerverwaltung angelegt werden.")
            else:
                help_lines += [
                    "  `lege benutzer an: <Name>` – Neuen Benutzer anlegen",
                    "    Beim ersten Login wird ein Passwort gesetzt.",
                ]
            help_lines.append(
                "  `anreicherung starten` – Gespeicherte Erinnerungen sofort mit Wikipedia-Wissen anreichern"
            )
        else:
            help_lines += [
                "",
                "*(Administrator-Befehle sind nur für Admins sichtbar.)*",
            ]
        reply = "\n".join(help_lines)
        return ChatCompletionResponse(
            model=request.model,
            choices=[ChatCompletionChoice(message=ChatMessage(role="assistant", content=reply))],
            router_intent="help",
        )
    # ──────────────────────────────────────────────────────────────────────

    # ── Admin command: "lege benutzer an: <Name>" ─────────────────────────
    _cmd = re.match(r"^\s*lege\s+benutzer\s+an\s*:\s*(.+)$", last_message, re.IGNORECASE)
    if _cmd:
        if not authed_user_id or _get_user_role(authed_user_id) != "admin":
            reply = "⛔ Nur Administratoren können Benutzer anlegen."
        elif os.environ.get("ICE_REQUIRE_AUTH") == "1":
            reply = "Bitte lege Benutzer über die Benutzerverwaltung an."
        else:
            new_username = _cmd.group(1).strip()
            try:
                from db.users import create_user  # noqa: PLC0415
                new_id = create_user(new_username)
                logger.info("Admin %r created user %r (id=%r)", authed_user_id, new_username, new_id)
                reply = f'\u2705 Benutzer "{new_username}" wurde angelegt. Beim ersten Login wird ein Passwort gesetzt.'
            except Exception as exc:  # noqa: BLE001
                if "Duplicate entry" in str(exc) or "1062" in str(exc):
                    reply = f'\u26a0 Benutzer "{new_username}" existiert bereits.'
                else:
                    logger.error("create_user error: %s", exc)
                    reply = f'\u26a0 Fehler beim Anlegen: {exc}'
        return ChatCompletionResponse(
            model=request.model,
            choices=[ChatCompletionChoice(message=ChatMessage(role="assistant", content=reply))],
            router_intent="admin_command",
        )
    # ──────────────────────────────────────────────────────────────────────

    # ── Admin command: "anreicherung starten" ─────────────────────────────
    if re.match(r"^\s*anreicherung\s+starten\s*$", last_message, re.IGNORECASE):
        if not authed_user_id or _get_user_role(authed_user_id) != "admin":
            reply = "⛔ Nur Administratoren können die Anreicherung manuell starten."
        else:
            from workers.enrichment import enrich_pending_memories  # noqa: PLC0415
            background_tasks.add_task(enrich_pending_memories, background_llm_manager)
            reply = "🔍 Anreicherung wird im Hintergrund gestartet – gespeicherte Erinnerungen werden mit Wikipedia-Wissen verknüpft."
        return ChatCompletionResponse(
            model=request.model,
            choices=[ChatCompletionChoice(message=ChatMessage(role="assistant", content=reply))],
            router_intent="admin_command",
        )
    # ──────────────────────────────────────────────────────────────────────

    # 1. Intent classification (router LLM on P4, Phase 1: log only)
    router_result = await asyncio.to_thread(intent_router.classify, last_message) if intent_router else None
    intent_str = router_result.intent if router_result else "general"
    if re.search(
        r"\b(?:wie\s+(?:ist|wird)\b.*\bwetter|wetter(?:vorhersage)?\s+(?:heute|morgen|in|bei)\b)",
        last_message, re.IGNORECASE,
    ):
        intent_str = "weather"
    logger.debug(
        "Router classification: intent=%r confidence=%s (user=%r, message=%r)",
        intent_str,
        f"{router_result.confidence:.2f}" if router_result else "n/a",
        user_id,
        last_message[:120],
    )

    # 2. Memory recall – load known facts and inject into system prompt
    from db.memory import get_pending_ambiguity, load_memories_for_prompt  # noqa: PLC0415
    memory_section = (
        await asyncio.to_thread(load_memories_for_prompt, user_id, last_message)
        if user_id != "default" else ""
    )
    if memory_section:
        mem_lines = memory_section.count("\n") + 1
        logger.debug("Memory section: %d line(s) injected for user %r.", mem_lines, user_id)
    else:
        logger.debug("Memory section: empty for user %r.", user_id)
    if user_id != "default":
        from db.research import context_for_message  # noqa: PLC0415
        try:
            research_context = await asyncio.to_thread(context_for_message, user_id, last_message)
            if research_context:
                memory_section = f"{memory_section}\n\n{research_context}".strip()
        except Exception:
            logger.exception("Could not load background research for user %r", user_id)

    # 2b. Wiki knowledge – vector-search cached Wikipedia chunks for relevant context
    wiki_section = (
        await asyncio.to_thread(_wiki_context_for_message, last_message)
        if _is_explicit_topic_question(last_message) else ""
    )
    if wiki_section:
        logger.debug("Wiki section injected into prompt (%d chars).", len(wiki_section))
    else:
        logger.debug("Wiki section: no relevant chunks found for this message.")

    # 2c. Live Wikipedia lookup
    #
    # Priority order (mutually exclusive, first match wins):
    #   1. User pasted a Wikipedia URL → fetch that exact article (highest priority).
    #   2. Correction signal → authoritative live lookup.
    #   3. Router classified intent as "wiki":
    #       - Skip live lookup when local cached data exists AND is fresh (< 14 days).
    #       - Always fetch when no local data or article is stale.
    #   4. Short follow-up / clarification message → extend with prior turn.
    #   5. Topical question → proactive live lookup.
    live_wiki_section = ""
    _correction_live = False  # True when live section came from a correction/URL signal
    # Initialised here so _sse_gen closure can always reference them regardless of intent.
    # Background web-search task: started when wiki returns nothing (typo fallback).
    # Runs concurrently with LLM generation; result is appended after the response.
    _bg_web_task: "asyncio.Task[str] | None" = None
    _wiki_url_title = _extract_wiki_url_title(last_message)
    if _wiki_url_title:
        logger.info("Wikipedia URL in message – fetching article %r directly.", _wiki_url_title)
        live_wiki_section = await asyncio.get_running_loop().run_in_executor(
            None, _live_wiki_context_for_url, _wiki_url_title
        )
        if live_wiki_section:
            _correction_live = True
            logger.info("Live wiki section (from URL) injected (%d chars).", len(live_wiki_section))
        else:
            logger.info("wiki_live_lookup_by_title returned no results for %r.", _wiki_url_title)
    elif _detect_correction(last_message):
        logger.info("Correction signal detected – performing live Wikipedia lookup.")
        # Build a prior-context string from the last few user messages so that
        # topic-less corrections like "Er ist gestorben" can still find the subject.
        _prior_msgs = [m.content for m in request.messages[:-1] if m.role == "user"]
        _prior_ctx = " ".join(_prior_msgs[-3:]) if _prior_msgs else ""
        live_wiki_section = await asyncio.get_running_loop().run_in_executor(
            None, _live_wiki_context_for_correction, last_message, 2, _prior_ctx
        )
        if live_wiki_section:
            _correction_live = True
            logger.info("Live wiki section injected (%d chars).", len(live_wiki_section))
        else:
            logger.info("Live wiki lookup returned no results for correction message.")
    elif _UPDATE_RE.search(last_message):
        # Benutzer möchte aktualisierte Informationen – Live-Lookup mit dem vorherigen Thema.
        # Extract the actual search topic from the current message first; fall back to prior
        # user messages (also topic-extracted) so we never pass a raw full sentence to Wikipedia.
        logger.info("Update-Signal erkannt – Live-Wikipedia-Lookup mit vorherigem Thema.")
        _update_topic = _extract_topic(last_message)
        if not _update_topic:
            _prior_msgs = [m.content for m in request.messages[:-1] if m.role == "user"]
            _prior_ctx = " ".join(_prior_msgs[-3:]) if _prior_msgs else ""
            _update_topic = _extract_topic(_prior_ctx) if _prior_ctx else ""
        if _update_topic:
            live_wiki_section = await asyncio.get_running_loop().run_in_executor(
                None, _live_wiki_context_for_correction, _update_topic
            )
        if live_wiki_section:
            logger.info("Live wiki section (Update) injected (%d chars).", len(live_wiki_section))
        else:
            logger.info("Live wiki lookup (Update) returned no results.")
    elif intent_str == "wiki" and not _is_explicit_topic_question(last_message):
        logger.info("Skipping Wikipedia lookup for non-question message classified as wiki.")
    elif intent_str == "wiki":
        # Router explicitly recognised a wiki intent.
        # Prefer entities.topic extracted by the router as the lookup query –
        # it has correct capitalisation and word order.  Fall back to the
        # generic first-string entity value, then to _extract_topic() on the
        # raw message only when no entity was provided.
        _router_entities = router_result.entities if router_result else {}
        _entity_query = (
            _router_entities.get("topic", "").strip()
            or next(
                (str(v) for v in _router_entities.values() if isinstance(v, str) and v.strip()),
                None,
            )
        )
        # Use the router entity as the canonical topic; fall back to
        # _extract_topic() which strips question filler words ("was weißt du über",
        # "wie funktioniert", etc.) and returns only the searched entity in original
        # word order.
        # If the standard local search (min_score=0.55) returned nothing, retry
        # with a softer threshold (0.40).  Use the router entity when available,
        # otherwise the extracted topic — the router has already confirmed the intent
        # so we trust near-miss results rather than discarding relevant chunks.
        if not wiki_section:
            _retry_query = _entity_query or _extract_topic(last_message) or last_message
            wiki_section = await asyncio.to_thread(_wiki_context_for_message, _retry_query, min_score=0.40)
            if wiki_section:
                logger.debug(
                    "Wiki intent: local cache hit for %r (threshold=0.40, %d chars).",
                    _retry_query, len(wiki_section),
                )
        logger.info("Wiki intent detected; live lookup deferred until the main model requests it.")
    else:
        # Build the effective query: if the current message is very short (likely a
        # follow-up or clarification), extend it with the last user turn from the
        # conversation history so the topic extraction has more to work with.
        _prior_user_messages = [
            m.content for m in request.messages[:-1] if m.role == "user"
        ]
        if len(last_message.split()) <= 8 and _prior_user_messages:
            _effective_query = f"{_prior_user_messages[-1]} {last_message}"
            logger.debug(
                "Short follow-up message – extended query for wiki lookup: %r",
                _effective_query[:120],
            )
        else:
            _effective_query = last_message

        if _is_explicit_topic_question(_effective_query):
            logger.info("Topical question detected; live lookup deferred until the main model requests it.")

    # 2d. Proactive web search for news / sports / web_search intents
    #
    # When the router identifies a time-sensitive query (news, sports scores,
    # current events), perform a DuckDuckGo search and inject the results so
    # the LLM can answer with up-to-date information.
    web_search_section = ""
    _did_web_search = False
    if intent_str in ("news", "sports", "web_search"):
        _router_entities = router_result.entities if router_result else {}
        _entity_topic = _router_entities.get("topic", "").strip() if _router_entities else ""
        _web_query = _entity_topic or _extract_topic(last_message) or last_message
        _is_news = intent_str in ("news", "sports")
        if not _needs_proactive_web_search(intent_str, last_message):
            logger.info("Skipping proactive web search for non-current/general query %r.", last_message[:120])
            intent_str = "general"
            _is_news = False
            _web_query = ""
        if intent_str == "general":
            web_search_section = ""
        else:
            logger.info(
                "Web search intent %r detected – proactive %s search for query %r.",
                intent_str, "news" if _is_news else "web", _web_query,
            )
            web_search_section = await asyncio.get_running_loop().run_in_executor(
                None, _web_search_context, _web_query, _is_news
            )
            if web_search_section:
                _did_web_search = True
                logger.info("Web search section injected (%d chars).", len(web_search_section))
            else:
                logger.info("Proactive web search returned no results for intent %r.", intent_str)

    # 2e. Proactive weather lookup for weather intent
    #
    # When the router identifies a weather query, directly call the weather
    # tool and inject the result so the LLM doesn't need to emit [WEATHER: ...]
    # tags itself (which can lead to hallucination loops).
    weather_section = ""
    if intent_str == "weather":
        from tools.geocoding import location_place_name
        _weather_location = location_place_name(last_message)
        # Guard: if the "location" extracted from the message is also the
        # title of an already-injected wiki article (i.e. it's a person or
        # topic, not a real place), skip the weather lookup entirely.  This
        # prevents "lebt Chuck Norris noch?" from geocoding "chuck norris".
        _wiki_titles_lower = ""
        if wiki_section or live_wiki_section:
            import re as _re_w  # noqa: PLC0415
            _wiki_titles_lower = " ".join(
                t.lower()
                for t in _re_w.findall(r"\[([^\]]+)\]", (wiki_section or "") + (live_wiki_section or ""))
            )
        _location_is_wiki_topic = bool(
            _weather_location
            and _wiki_titles_lower
            and _weather_location.lower() in _wiki_titles_lower
        )
        if _location_is_wiki_topic:
            logger.info(
                "Weather intent: skipping geocoding – %r is a wiki article topic, not a place.",
                _weather_location,
            )
        else:
            logger.info("Weather intent detected – proactive weather lookup for location %r.", _weather_location)
            try:
                from tools.weather import get_weather_for_user  # noqa: PLC0415
                weather_section = await asyncio.get_running_loop().run_in_executor(
                    None, get_weather_for_user, user_id, _weather_location
                )
                if weather_section:
                    logger.info("Proactive weather section injected (%d chars).", len(weather_section))
                else:
                    logger.info("Proactive weather lookup returned no results.")
            except Exception as exc_weather:  # noqa: BLE001
                logger.warning("Proactive weather lookup failed (non-fatal): %s", exc_weather)

    # 3. Main LLM response (P100)
    if not llm_manager.is_ready("main"):
        return JSONResponse(
            status_code=503,
            content={"error": "Main LLM is not loaded yet. Check server logs."},
        )

    # Resolve user timezone: save to DB when provided, then always read from DB.
    from db.users import get_user_timezone, upsert_user_timezone  # noqa: PLC0415
    if request.timezone:
        try:
            ZoneInfo(request.timezone)  # validate before persisting
            upsert_user_timezone(user_id, request.timezone)
        except ZoneInfoNotFoundError:
            logger.warning("Client sent unknown timezone %r for user %r – ignored.", request.timezone, user_id)
    tz_name = get_user_timezone(user_id)
    try:
        user_tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        logger.warning("Stored timezone %r for user %r is invalid – using Europe/Berlin.", tz_name, user_id)
        user_tz = ZoneInfo("Europe/Berlin")

    # Inject current date/time (in user's timezone) into the system prompt so
    # the model can greet the user correctly (e.g. "Guten Morgen" vs "Guten Abend").
    now = datetime.now(tz=user_tz)
    now_str = now.strftime("%A, %d. %B %Y, %H:%M Uhr") + f" ({user_tz.key})"
    hour = now.hour
    if 5 <= hour < 12:
        greeting = "Guten Morgen"
    elif 12 <= hour < 18:
        greeting = "Guten Tag"
    elif 18 <= hour < 22:
        greeting = "Guten Abend"
    else:
        greeting = "Hallo"
    # Only greet on the very first turn of a conversation (no prior assistant message).
    is_first_turn = not any(m.role == "assistant" for m in request.messages)
    if is_first_turn:
        time_note = (
            f"Aktuelle Uhrzeit: {now_str}. "
            f"Begrüße den Benutzer einmalig passend zur Tageszeit mit \"{greeting}\"."
        )
    else:
        time_note = f"Aktuelle Uhrzeit: {now_str}."

    # Tool-use instructions (only for authenticated non-default users)
    tool_note = ""
    if user_id != "default":
        tool_note = (
            "\n\nVerfügbare Werkzeuge (nutze sie wenn nötig, indem du sie in deiner Antwort einbettest):\n"
            "  [SEARCH_MEMORY: Suchanfrage] – Semantische Suche in gespeicherten Erinnerungen\n"
            "  [SEARCH_RELATION: Name] – Alle gespeicherten Fakten über eine bekannte Person abrufen\n"
            "  [WIKI_SEARCH: Suchanfrage] – Wikipedia on-demand abfragen (enzyklopädisches Wissen)\n"
            "  [WEB_SEARCH: Suchanfrage] – Aktuelle Websuche (Preise, Rezepte, Software, Echtzeit-Daten)\n"
            "  [NEWS_SEARCH: Suchanfrage] – Aktuelle Nachrichten und Sportergebnisse suchen\n"
            "  [WEATHER: Ort] – Aktuelles Wetter und Vorhersage abrufen (Ort optional, nutzt gespeicherten Standort)\n"
            "\n"
            "WICHTIGE REGELN für Werkzeug-Nutzung:\n"
            "1. Du hast KEINEN Zugang zu Suchmaschinen (Google, Bing etc.) und KEINEN Internetzugang.\n"
            "2. Für enzyklopädische Fakten (Personen, Orte, Geschichte, Konzepte) → [WIKI_SEARCH: ...]\n"
            "3. Für aktuelle Infos (Nachrichten, Sport, Preise, neue Releases, Echtzeit-Daten) → [WEB_SEARCH: ...] oder [NEWS_SEARCH: ...]\n"
            "4. Erfinde NIEMALS Suchergebnisse oder tue so, als hättest du im Internet gesucht.\n"
            "5. Verwende zuerst dein Wissen. Suche nicht automatisch bei jeder Sachfrage; nutze ein Werkzeug "
            "nur bei konkreter Unsicherheit, Aktualitätsbedarf oder ausdrücklichem Recherchewunsch.\n"
            "6. Bei ausdrücklichen Fragen über öffentliche Personen nur dann [WIKI_SEARCH: Name], wenn "
            "du die erfragten Fakten nicht sicher beantworten kannst. "
            "Bei bloßen Namen, Gesprächsfragmenten und Aussagen über Bekannte keine Wikipedia-Suche; "
            "verwechsle private Bekannte nicht mit gleichnamigen Prominenten.\n"
            "7. Wenn du Informationen aus Tools verwendest, zitiere die Quelle mit einem Markdown-Link.\n"
            "8. Beachte die vorgegebene bevorzugte Sprache des Benutzers.\n"
            "9. Wenn du Wikipedia-Quellen zitierst, formatiere sie IMMER als klickbare Markdown-Links: [Titel – Wikipedia](URL).\n"
            "10. Bilder anzeigen: Wenn im Kontext eine Zeile 'Bild: ![Titel](URL)' steht, "
            "kopiere diese Zeile EXAKT in deine Antwort – sie wird als Bild gerendert. "
            "WICHTIG: Schreibe NIEMALS 'Bild:' ohne eine vollständige Markdown-URL dahinter. "
            "NIEMALS erfundene Bild-Referenzen – nur Bilder die dir explizit im Kontext übergeben wurden."
        )
    # Inject pending disambiguation question if any
    disambig_section = ""
    if user_id != "default":
        pending_disambig = get_pending_ambiguity(user_id)
        if pending_disambig:
            q = pending_disambig.get("question", "")
            if q:
                disambig_section = (
                    f"\n\n⚠️ WICHTIG – Klärungsfrage: {q}\n"
                    "Stelle dem Benutzer genau diese Frage in deiner nächsten Antwort, "
                    "bevor du auf die aktuelle Nachricht eingehst."
                )

    try:
        response_language = await asyncio.to_thread(get_response_language, authed_user_id) if authed_user_id else None
    except Exception:
        logger.exception("Could not load response language for user %r", authed_user_id)
        return JSONResponse(status_code=500, content={"error": "Die Sprachpräferenz konnte nicht geladen werden."})
    lang_note = (
        f"\n\nSPRACHVORGABE: Formuliere sowohl deinen Denktext als auch deine Antwort auf "
        f"{response_language or 'Deutsch'}. Dies ist die bevorzugte Sprache des Benutzers."
    )

    # Build the system prompt additions.
    # Correction live wiki goes FIRST so the model sees it before everything else.
    # Order: [correction_wiki] + time_note + memory + disambiguation + [proactive_wiki] + cached_wiki
    _WIKI_PRIORITY_NOTE = (
        "⚠️ Wikipedia-Vorrang: Wenn du Fakten aus Wikipedia-Quellen erhältst, "
        "haben diese IMMER Vorrang vor deinem eigenen Trainingswissen. "
        "Dein Trainingswissen kann veraltet sein. Wikipedia-Daten sind aktueller und vertrauenswürdiger."
    )

    if _correction_live:
        system_additions = f"{live_wiki_section}\n\n{_WIKI_PRIORITY_NOTE}\n\n{time_note}{tool_note}{_ANTI_HALLUCINATION_NOTE}"
        if memory_section:
            system_additions = f"{system_additions}\n\n{memory_section}"
        if disambig_section:
            system_additions = f"{system_additions}{disambig_section}"
        if wiki_section:
            system_additions = f"{system_additions}\n\n{wiki_section}"
        if web_search_section:
            system_additions = f"{system_additions}\n\n{web_search_section}"
        if weather_section:
            system_additions = f"{system_additions}\n\n{weather_section}"
    else:
        system_additions = f"{time_note}{tool_note}{_ANTI_HALLUCINATION_NOTE}"
        if memory_section:
            system_additions = f"{system_additions}\n\n{memory_section}"
        if disambig_section:
            system_additions = f"{system_additions}{disambig_section}"
        if live_wiki_section:
            system_additions = f"{system_additions}\n\n{_WIKI_PRIORITY_NOTE}\n\n{live_wiki_section}"
        if wiki_section:
            system_additions = f"{system_additions}\n\n{wiki_section}"
        if web_search_section:
            system_additions = f"{system_additions}\n\n{web_search_section}"
        if weather_section:
            system_additions = f"{system_additions}\n\n{weather_section}"

    default_prompt = os.environ.get("ICE_SYSTEM_PROMPT", "").strip()
    if default_prompt:
        system_additions = f"{default_prompt}\n\n{system_additions}"
    system_additions += lang_note
    messages = list(request.messages)
    if messages and messages[0].role == "system":
        messages[0] = ChatMessage(
            role="system",
            content=f"{messages[0].content}\n\n{system_additions}",
        )
    else:
        messages.insert(0, ChatMessage(role="system", content=system_additions))

    # ── Streaming path ──────────────────────────────────────────────────────
    if request.stream:
        strip = request.strip_thinking
        temperature = request.temperature
        max_tokens = request.max_tokens

        async def _sse_gen() -> "AsyncGenerator[str, None]":  # type: ignore[name-defined]
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[str | None] = asyncio.Queue()
            cancelled = threading.Event()
            filt = _StreamThinkingFilter(strip=strip)
            tool_filter = _ToolCallStreamFilter()
            collected: list[str] = []

            # Send an immediate status event so the user sees feedback while the
            # LLM is generating (especially useful when a web/wiki search was done).
            if _did_web_search:
                _status_text = "🔍 Ich habe das Web durchsucht – hier ist was ich gefunden habe:\n\n"
            elif weather_section:
                _status_text = "🌤️ Ich habe die aktuellen Wetterdaten abgerufen:\n\n"
            elif live_wiki_section or wiki_section:
                _status_text = "📚 Einen Moment, ich schaue nach...\n\n"
            else:
                _status_text = ""
            if _status_text:
                _status_payload = json.dumps(
                    {"choices": [{"index": 0, "delta": {"content": _status_text}, "finish_reason": None}]}
                )
                yield f"data: {_status_payload}\n\n"

            def _produce() -> None:
                try:
                    stream_kwargs = {"thinking": request.thinking} if os.environ.get("ICE_REMOTE_LLM_URL") else {}
                    for raw_sse in llm_manager.chat_completion_stream(
                        "main", messages, temperature, max_tokens, **stream_kwargs
                    ):
                        if cancelled.is_set():
                            break
                        if raw_sse.strip() == "data: [DONE]":
                            # Flush any chars buffered by the thinking filter BEFORE
                            # forwarding [DONE].  The client breaks on [DONE], so content
                            # sent after it would be silently discarded.
                            remaining = filt.flush()
                            if user_id != "default":
                                remaining = tool_filter.feed(remaining) + tool_filter.flush()
                            if remaining:
                                flush_payload = json.dumps(
                                    {"choices": [{"index": 0, "delta": {"content": remaining}, "finish_reason": None}]}
                                )
                                loop.call_soon_threadsafe(queue.put_nowait, f"data: {flush_payload}\n\n")
                        else:
                            # Apply thinking filter on the content delta
                            try:
                                payload = json.loads(raw_sse[len("data: "):].strip())
                                raw_content = (
                                    payload.get("choices", [{}])[0]
                                    .get("delta", {})
                                    .get("content", "")
                                )
                                filtered = filt.feed(raw_content)
                                if user_id != "default":
                                    filtered = tool_filter.feed(filtered)
                                payload["choices"][0]["delta"]["content"] = filtered
                                raw_sse = f"data: {json.dumps(payload)}\n\n"
                            except Exception:  # noqa: BLE001
                                pass
                        loop.call_soon_threadsafe(queue.put_nowait, raw_sse)
                except Exception as exc:  # noqa: BLE001
                    err_payload = json.dumps({"error": str(exc)})
                    loop.call_soon_threadsafe(queue.put_nowait, f"data: {err_payload}\n\n")
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            threading.Thread(target=_produce, daemon=True).start()

            completed = False
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    if item.strip() == "data: [DONE]":
                        completed = True
                        continue
                    if item.startswith("data: "):
                        try:
                            d = json.loads(item[6:].strip())
                            if d.get("error"):
                                yield item
                                return
                            c = d["choices"][0]["delta"].get("content", "")
                            if c:
                                collected.append(c)
                        except (ValueError, KeyError, IndexError, TypeError):
                            pass
                    yield item
            finally:
                cancelled.set()

            if not completed:
                yield f"data: {json.dumps({'error': 'Der Modellstream wurde vorzeitig beendet.'})}\n\n"
                return

            full_text = "".join(collected)
            tool_results = ""
            if tool_filter.calls:
                status = "\n\n🔎 Ich recherchiere …\n\n"
                yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': status}, 'finish_reason': None}]})}\n\n"
                full_text += status
                tool_results = await asyncio.to_thread(_execute_tool_calls, tool_filter.calls, user_id)
                enriched_messages = list(messages)
                markers = " ".join(f"[{name}: {query}]" for name, query in tool_filter.calls)
                enriched_messages.append(ChatMessage(role="assistant", content=markers))
                enriched_messages.append(ChatMessage(
                    role="user",
                    content=(
                        f"[Tool-Ergebnisse]\n{tool_results or 'Keine Ergebnisse verfügbar.'}\n\n"
                        "Bitte beantworte die ursprüngliche Frage anhand dieser Informationen. "
                        "Falls keine Ergebnisse vorliegen, sage das ausdrücklich."
                    ),
                ))
                try:
                    follow_up = await asyncio.to_thread(
                        llm_manager.chat_completion, "main", enriched_messages, temperature, max_tokens
                    )
                    follow_up = _TOOL_CALL_RE.sub("", follow_up).strip()
                    if not follow_up:
                        raise RuntimeError("Das Modell hat keine Antwort auf die Recherche geliefert.")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Tool-use re-run failed: %s", exc)
                    yield f"data: {json.dumps({'error': 'Die Rechercheantwort konnte nicht erzeugt werden.'})}\n\n"
                    return
                yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': follow_up}, 'finish_reason': None}]})}\n\n"
                full_text += follow_up

            # Server-side image injection: append any context images the LLM omitted.
            for _img_md in _extract_pending_images(live_wiki_section or "", wiki_section or "", tool_results):
                if _img_md not in full_text:
                    _extra = f"\n\n{_img_md}"
                    _extra_payload = json.dumps({
                        "choices": [{"index": 0, "delta": {"content": _extra}, "finish_reason": None}]
                    })
                    yield f"data: {_extra_payload}\n\n"
                    full_text += _extra
                    collected.append(_extra)

            # Background web search result (typo fallback for wiki intent).
            # If a background web task was started, wait up to 8 s for the
            # result and stream it as a short follow-up paragraph.
            if _bg_web_task is not None:
                try:
                    _bg_web_result = await asyncio.wait_for(_bg_web_task, timeout=8.0)
                    if _bg_web_result:
                        _follow_up = (
                            "\n\n💡 *Moment – ich habe noch etwas im Web dazu gefunden:*\n\n"
                            + _bg_web_result
                        )
                        _fu_payload = json.dumps({
                            "choices": [{"index": 0, "delta": {"content": _follow_up}, "finish_reason": None}]
                        })
                        yield f"data: {_fu_payload}\n\n"
                        full_text += _follow_up
                        collected.append(_follow_up)
                except (asyncio.TimeoutError, Exception) as _bg_exc:  # noqa: BLE001
                    logger.debug("Background web task not available in time: %s", _bg_exc)

            yield "data: [DONE]\n\n"

            # Fire-and-forget background work after streaming completes
            if user_id != "default" and last_message.strip():
                from db.memory import extract_memories_sync  # noqa: PLC0415
                _recent_msgs = [m.content for m in request.messages if m.role == "user"][-4:]
                asyncio.ensure_future(
                    asyncio.to_thread(extract_memories_sync, user_id, last_message, background_llm_manager, _recent_msgs)
                )
            asyncio.ensure_future(
                asyncio.to_thread(_log_conversation_sync, user_id, last_message, full_text, intent_str)
            )

        return StreamingResponse(
            _sse_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",   # disable Nginx proxy buffering
            },
        )

    # ── Non-streaming path ───────────────────────────────────────────────────
    try:
        completion_kwargs = {"thinking": request.thinking} if os.environ.get("ICE_REMOTE_LLM_URL") else {}
        assistant_text = await asyncio.to_thread(llm_manager.chat_completion,
            model_name="main",
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            **completion_kwargs,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("LLM inference error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"error": f"LLM inference failed: {exc}"},
        )

    # Strip <think>…</think> reasoning blocks when requested (default: True).
    if request.strip_thinking:
        assistant_text = re.sub(r"<think>.*?</think>", "", assistant_text, flags=re.DOTALL).strip()

    # Handle tool-use patterns in the assistant response.
    # If the LLM emitted tool calls (e.g. [WIKI_SEARCH: Quantenverschränkung]),
    # execute them and re-run the LLM with the enriched context (one pass only).
    tool_results = ""
    tool_calls = _parse_tool_calls(assistant_text)
    if tool_calls and user_id != "default":
        tool_results = await asyncio.to_thread(_execute_tool_calls, tool_calls, user_id)
        if tool_results:
            logger.info("Tool-use: %d call(s) resolved, re-running LLM.", len(tool_calls))
            enriched_messages = list(messages)
            enriched_messages.append(ChatMessage(role="assistant", content=assistant_text))
            enriched_messages.append(ChatMessage(
                role="user",
                content=f"[Tool-Ergebnisse]\n{tool_results}\n\nBitte beantworte die ursprüngliche Frage nun mit diesen Informationen.",
            ))
            try:
                assistant_text = await asyncio.to_thread(llm_manager.chat_completion,
                    model_name="main",
                    messages=enriched_messages,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                )
                if request.strip_thinking:
                    assistant_text = re.sub(r"<think>.*?</think>", "", assistant_text, flags=re.DOTALL).strip()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Tool-use re-run failed: %s", exc)
        # Always remove tool call markers from the response shown to the user
        assistant_text = _TOOL_CALL_RE.sub("", assistant_text).strip()

    # Server-side image injection: append any context images the LLM omitted.
    _pending_imgs = _extract_pending_images(
        live_wiki_section or "", wiki_section or "", tool_results
    )
    for _img_md in _pending_imgs:
        if _img_md not in assistant_text:
            assistant_text += f"\n\n{_img_md}"

    # Background web search result (typo fallback, non-streaming path).
    if _bg_web_task is not None:
        try:
            _bg_web_result = await asyncio.wait_for(_bg_web_task, timeout=10.0)
            if _bg_web_result:
                assistant_text += (
                    "\n\n💡 *Ich habe noch etwas im Web dazu gefunden:*\n\n" + _bg_web_result
                )
        except (asyncio.TimeoutError, Exception) as _bg_exc:  # noqa: BLE001
            logger.debug("Background web task timed out or failed (non-streaming): %s", _bg_exc)

    # 4. Async memory extraction (background task, zero user latency)
    # The built-in "admin" account is excluded – it is a shared system account
    # and should not accumulate personal memories.
    if user_id != "default" and last_message.strip():
        from db.memory import extract_memories_sync  # noqa: PLC0415
        _recent_user_msgs = [m.content for m in request.messages if m.role == "user"][-4:]
        background_tasks.add_task(
            extract_memories_sync, user_id, last_message, background_llm_manager, _recent_user_msgs
        )

    # 5. Log conversation to DB (fire-and-forget)
    background_tasks.add_task(
        _log_conversation_sync, user_id, last_message, assistant_text, intent_str
    )

    # 6. Return OpenAI-compatible response
    return ChatCompletionResponse(
        model=request.model,
        choices=[
            ChatCompletionChoice(
                message=ChatMessage(role="assistant", content=assistant_text)
            )
        ],
        router_intent=intent_str,
    )


@app.delete("/v1/memory/{memory_id}")
async def delete_memory_entry(memory_id: int, session_token: str | None = None) -> dict:
    """Delete a memory and its links, preserving shared wiki articles."""
    user_id = _resolve_token(session_token)
    if user_id is None:
        return JSONResponse(status_code=401, content={"error": "Nicht authentifiziert."})

    from db.management import delete_entry  # noqa: PLC0415

    role = _get_user_role(user_id)
    # Admins may delete any memory; users only their own.
    owner_id = None if role == "admin" else user_id

    deleted = await asyncio.to_thread(delete_entry, owner_id, "memory", memory_id)
    if not deleted:
        return JSONResponse(
            status_code=404,
            content={"error": f"Erinnerung {memory_id} nicht gefunden oder keine Berechtigung."},
        )
    return {"ok": True, "deleted_memory_id": memory_id}


@app.delete("/v1/relation-memory/{memory_id}")
async def delete_relation_memory_entry(memory_id: int, session_token: str | None = None) -> dict:
    """Delete a relation_memory entry.

    Admins may delete any entry; regular users may only delete their own.

    Query parameter: ``session_token`` (required).
    """
    user_id = _resolve_token(session_token)
    if user_id is None:
        return JSONResponse(status_code=401, content={"error": "Nicht authentifiziert."})

    from db.management import delete_entry  # noqa: PLC0415

    role = _get_user_role(user_id)
    owner_id = None if role == "admin" else user_id

    deleted = await asyncio.to_thread(delete_entry, owner_id, "relation-memory", memory_id)
    if not deleted:
        return JSONResponse(
            status_code=404,
            content={"error": f"Beziehungserinnerung {memory_id} nicht gefunden oder keine Berechtigung."},
        )
    return {"ok": True, "deleted_memory_id": memory_id}


@app.get("/v1/knowledge")
async def list_knowledge(session_token: str, kind: str = "memory", q: str = "",
                         offset: int = 0) -> dict:
    user_id = _resolve_token(session_token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Nicht authentifiziert.")
    if kind not in {"memory", "relation-memory", "wiki"} or offset < 0 or len(q) > 500:
        raise HTTPException(status_code=400, detail="Ungültiger Filter.")
    if kind == "wiki" and _get_user_role(user_id) != "admin":
        raise HTTPException(status_code=403, detail="Globale Wiki-Verwaltung ist nur für Administratoren.")
    from db.management import list_entries
    return {"entries": await asyncio.to_thread(list_entries, user_id, kind, q, offset)}


@app.get("/v1/knowledge/{kind}/{memory_id}/links")
async def list_memory_links(kind: str, memory_id: int, session_token: str) -> dict:
    user_id = _resolve_token(session_token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Nicht authentifiziert.")
    if kind not in {"memory", "relation-memory"}:
        raise HTTPException(status_code=400, detail="Unbekannte Erinnerungsart.")
    from db.management import memory_links
    links = await asyncio.to_thread(memory_links, user_id, kind, memory_id)
    if links is None:
        raise HTTPException(status_code=404, detail="Erinnerung nicht gefunden.")
    return {"entries": links}


@app.delete("/v1/knowledge/{kind}/{entry_id}")
async def delete_knowledge(kind: str, entry_id: int, session_token: str,
                           links_only: bool = False, cache_id: int | None = None) -> dict:
    user_id = _resolve_token(session_token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Nicht authentifiziert.")
    if kind not in {"memory", "relation-memory", "wiki"}:
        raise HTTPException(status_code=400, detail="Unbekannte Datenart.")
    if kind == "wiki" and (links_only or _get_user_role(user_id) != "admin"):
        raise HTTPException(status_code=403, detail="Globale Wiki-Löschung ist nur für Administratoren.")
    from db.management import delete_entry
    owner = None if kind == "wiki" else user_id
    deleted = await asyncio.to_thread(
        delete_entry, owner, kind, entry_id, links_only=links_only, cache_id=cache_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Eintrag nicht gefunden.")
    return {"ok": True}


def _review_payload(review: tuple) -> dict:
    (job_id, days, status, checked, error, model_name, version, review_type,
     show_progress, total_count, candidates) = review
    return {
        "id": job_id,
        "days": days,
        "status": status,
        "checked_count": checked,
        "total_count": total_count,
        "error": error,
        "model_name": model_name,
        "review_version": version,
        "review_type": review_type,
        "show_progress": show_progress,
        "candidates": [
            {
                "action": row[0],
                "source": row[1],
                "memory_id": row[2],
                "content": row[3],
                "proposed_content": row[4],
                "reason": row[5],
                "evidence": row[6],
                "category": row[7],
                "temporal": row[8],
                "ttl_hours": row[9],
                "relation_name": row[10],
                "relation_type": row[11],
                "id": row[12],
            }
            for row in candidates
        ],
    }


@app.get("/v1/reviews/latest")
async def latest_review(session_token: str) -> dict:
    user_id = _resolve_token(session_token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Nicht authentifiziert.")
    from db.review import get_review
    review = await asyncio.to_thread(get_review, user_id)
    if review is None:
        raise HTTPException(status_code=404, detail="Analyse nicht gefunden.")
    return _review_payload(review)


@app.get("/v1/reviews/{review_id}")
async def review_details(review_id: int, session_token: str) -> dict:
    user_id = _resolve_token(session_token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Nicht authentifiziert.")
    from db.review import get_review
    review = await asyncio.to_thread(get_review, user_id, review_id)
    if review is None:
        raise HTTPException(status_code=404, detail="Analyse nicht gefunden.")
    return _review_payload(review)


@app.post("/v1/reviews/{review_id}/candidates/{candidate_id}/apply")
async def apply_review_candidate(review_id: int, candidate_id: int, session_token: str) -> dict:
    user_id = _resolve_token(session_token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Nicht authentifiziert.")
    from db.review import apply_review
    try:
        count = await asyncio.to_thread(apply_review, user_id, review_id, candidate_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "applied": count}


@app.delete("/v1/reviews/{review_id}/candidates/{candidate_id}")
async def discard_review_candidate_api(review_id: int, candidate_id: int, session_token: str) -> dict:
    user_id = _resolve_token(session_token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Nicht authentifiziert.")
    from db.review import discard_review_candidate
    try:
        discarded = await asyncio.to_thread(discard_review_candidate, user_id, review_id, candidate_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not discarded:
        raise HTTPException(status_code=404, detail="Offener Vorschlag nicht gefunden.")
    return {"ok": True}


# ---------------------------------------------------------------------------
# Admin API endpoints for manual worker triggers
# ---------------------------------------------------------------------------

@app.get("/api/image/{image_id}")
async def serve_image(image_id: int, request: Request, thumb: bool = False) -> StreamingResponse:
    """Liefert ein gecachtes Bild anhand seiner ID.

    ?thumb=true gibt das WebP-Vorschaubild zurück (falls vorhanden).
    Gibt 404 zurück, wenn das Bild nicht gefunden wurde.
    """
    if os.environ.get("ICE_REQUIRE_AUTH") == "1" and not _resolve_token(request.cookies.get("ice_session")):
        raise HTTPException(status_code=401, detail="Nicht authentifiziert.")
    from db.images import get_image  # noqa: PLC0415

    record = get_image(image_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Bild nicht gefunden.")
    if os.environ.get("ICE_REQUIRE_AUTH") == "1" and record.get("source") != "wikipedia":
        raise HTTPException(status_code=404, detail="Bild nicht gefunden.")

    if thumb and record.get("thumb_data"):
        data = record["thumb_data"]
        media_type = "image/webp"
    else:
        data = record.get("image_data")
        if not data:
            raise HTTPException(status_code=404, detail="Bilddaten nicht verfügbar.")
        media_type = record.get("mime_type", "application/octet-stream")

    if os.environ.get("ICE_REQUIRE_AUTH") == "1" and media_type not in {
        "image/jpeg", "image/png", "image/gif", "image/webp",
    }:
        raise HTTPException(status_code=415, detail="Nicht unterstütztes Bildformat.")

    return Response(
        content=bytes(data),
        media_type=media_type,
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )


@app.post("/admin/cleanup")
async def trigger_cleanup(session_token: str | None = None) -> dict:
    """Manually trigger the cleanup worker (admin only)."""
    user_id = _resolve_token(session_token)
    if user_id is None:
        return JSONResponse(status_code=401, content={"error": "Nicht authentifiziert."})
    if _get_user_role(user_id) != "admin":
        return JSONResponse(status_code=403, content={"error": "Nur Administratoren können den Cleanup starten."})
    from workers.cleanup import run_cleanup_now  # noqa: PLC0415
    loop = asyncio.get_running_loop()
    summary = await loop.run_in_executor(None, run_cleanup_now, background_llm_manager)
    return {"ok": True, "summary": summary}


@app.post("/admin/enrichment")
async def trigger_enrichment(session_token: str | None = None) -> dict:
    """Manually trigger the enrichment worker (admin only)."""
    user_id = _resolve_token(session_token)
    if user_id is None:
        return JSONResponse(status_code=401, content={"error": "Nicht authentifiziert."})
    if _get_user_role(user_id) != "admin":
        return JSONResponse(status_code=403, content={"error": "Nur Administratoren können die Anreicherung starten."})
    from workers.enrichment import enrich_pending_memories  # noqa: PLC0415
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, enrich_pending_memories, background_llm_manager)
    return {"ok": True, "message": "Anreicherung abgeschlossen."}



_WEB_DIR = _HERE / "web"
if _WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_WEB_DIR), html=True), name="static")


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn  # noqa: PLC0415

    try:
        import config as _cfg  # noqa: PLC0415
        host = getattr(_cfg, "HOST", "0.0.0.0")
        port = getattr(_cfg, "PORT", 8000)
    except ImportError:
        host, port = "0.0.0.0", 8000

    # SSL-Zertifikat automatisch erzeugen (selbstsigniert, 10 Jahre)
    ssl_certfile: str | None = None
    ssl_keyfile: str | None = None
    try:
        from tools.ssl_cert import ensure_ssl_cert  # noqa: PLC0415
        cert_paths = ensure_ssl_cert()
        if cert_paths:
            ssl_certfile, ssl_keyfile = cert_paths
    except Exception as _ssl_exc:  # noqa: BLE001
        logger.warning("SSL-Zertifikat konnte nicht erstellt werden: %s", _ssl_exc)

    if ssl_certfile and ssl_keyfile:
        logger.info("Starte ice_brain mit HTTPS auf %s:%s", host, port)
        uvicorn.run(
            "server:app",
            host=host,
            port=port,
            reload=False,
            ssl_certfile=ssl_certfile,
            ssl_keyfile=ssl_keyfile,
        )
    else:
        logger.info("Starte ice_brain mit HTTP (kein SSL) auf %s:%s", host, port)
        uvicorn.run("server:app", host=host, port=port, reload=False)
