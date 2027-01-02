"""CPU-only entry point. Module access stays closed until adapters are ready."""

import hashlib
import hmac
import logging
import os
import secrets
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import mysql.connector
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .settings import Settings
from .preloader import Preloader

log = logging.getLogger(__name__)
MODULES = {
    "chat": "Chat", "images": "Bilder", "stories": "Geschichten",
    "translation": "Uebersetzung", "3d": "3D", "music": "Musik",
}
CAPABILITIES = {"use", "advanced", "manage"}
COOKIE = "ice_menu_session"
STATIC = Path(__file__).parent / "static"
settings_store = None
preloader = None


@contextmanager
def connection():
    db = mysql.connector.connect(
        host=os.environ["ICE_MENU_DB_HOST"],
        user=os.environ["ICE_MENU_DB_USER"],
        password=os.environ["ICE_MENU_DB_PASSWORD"],
        database=os.environ["ICE_MENU_DB_NAME"],
        connection_timeout=10,
    )
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def hash_password(password):
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000)
    return f"{salt}:{digest.hex()}"


def verify_password(password, stored):
    salt, expected = stored.split(":")
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000)
    return hmac.compare_digest(digest.hex(), expected)


def bootstrap():
    with connection() as db:
        cursor = db.cursor()
        for statement in (
            """CREATE TABLE IF NOT EXISTS menu_users (
                id BIGINT PRIMARY KEY AUTO_INCREMENT, username VARCHAR(64) UNIQUE NOT NULL,
                password_hash VARCHAR(160) NOT NULL, is_admin BOOLEAN NOT NULL DEFAULT FALSE,
                disabled BOOLEAN NOT NULL DEFAULT FALSE)""",
            """CREATE TABLE IF NOT EXISTS menu_sessions (
                token_hash CHAR(64) PRIMARY KEY, user_id BIGINT NOT NULL,
                expires_at DATETIME NOT NULL,
                FOREIGN KEY (user_id) REFERENCES menu_users(id) ON DELETE CASCADE)""",
            """CREATE TABLE IF NOT EXISTS menu_permissions (
                user_id BIGINT NOT NULL, module VARCHAR(32) NOT NULL,
                capability VARCHAR(32) NOT NULL,
                PRIMARY KEY (user_id, module, capability),
                FOREIGN KEY (user_id) REFERENCES menu_users(id) ON DELETE CASCADE)""",
            """CREATE TABLE IF NOT EXISTS menu_secrets (
                service VARCHAR(32) PRIMARY KEY, ciphertext TEXT NOT NULL)""",
        ):
            cursor.execute(statement)
        cursor.execute("SELECT COUNT(*) FROM menu_users")
        if cursor.fetchone()[0] == 0:
            password = os.environ["ICE_MENU_ADMIN_PASSWORD"]
            if len(password) < 12:
                raise ValueError("Bootstrap password must have at least 12 characters")
            cursor.execute(
                "INSERT INTO menu_users (username,password_hash,is_admin) VALUES (%s,%s,TRUE)",
                ("admin", hash_password(password)),
            )


@asynccontextmanager
async def lifespan(_):
    global settings_store, preloader
    bootstrap()
    settings_store = Settings(connection)
    for item in settings_store.list():
        if item["configured"]:
            settings_store.get_internal(item["service"])
    preloader = Preloader(
        os.environ["ICE_MENU_DATA_ROOT"],
        Path(__file__).parent / "catalogs",
        settings_store,
    )
    try:
        yield
    finally:
        preloader.close()


app = FastAPI(title="Ice Brain Menu", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(mysql.connector.Error)
async def database_error(request, exc):
    from fastapi.responses import JSONResponse
    log.exception("Menu database operation failed", exc_info=exc)
    return JSONResponse(status_code=503, content={"detail": "Datenbank nicht erreichbar."})


def current_user(request: Request):
    token = request.cookies.get(COOKIE)
    if not token:
        raise HTTPException(401, "Bitte anmelden.")
    with connection() as db:
        cursor = db.cursor(dictionary=True)
        cursor.execute(
            """SELECT u.id,u.username,u.is_admin FROM menu_sessions s
               JOIN menu_users u ON u.id=s.user_id
               WHERE s.token_hash=%s AND s.expires_at>UTC_TIMESTAMP() AND NOT u.disabled""",
            (hashlib.sha256(token.encode()).hexdigest(),),
        )
        user = cursor.fetchone()
    if not user:
        raise HTTPException(401, "Sitzung abgelaufen.")
    return user


def administrator(user=Depends(current_user)):
    if not user["is_admin"]:
        raise HTTPException(403, "Administratorrecht erforderlich.")
    return user


class Login(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class NewUser(Login):
    password: str = Field(min_length=12, max_length=256)


class Permission(BaseModel):
    module: str
    capability: str
    enabled: bool


def same_origin(request: Request):
    origin = request.headers.get("origin")
    expected = str(request.base_url).rstrip("/")
    if origin and origin != expected:
        raise HTTPException(403, "Fremde Herkunft nicht erlaubt.")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    with connection() as db:
        cursor = db.cursor()
        cursor.execute("SELECT 1")
        cursor.fetchone()
    return {"status": "ready"}


@app.post("/api/login", dependencies=[Depends(same_origin)])
def login(payload: Login, request: Request, response: Response):
    with connection() as db:
        cursor = db.cursor(dictionary=True)
        cursor.execute("SELECT * FROM menu_users WHERE username=%s AND NOT disabled",
                       (payload.username,))
        user = cursor.fetchone()
        # Always derive a hash, including for unknown users.
        stored = user["password_hash"] if user else "00" * 16 + ":" + "00" * 32
        if not verify_password(payload.password, stored) or not user:
            raise HTTPException(401, "Benutzername oder Passwort falsch.")
        token = secrets.token_urlsafe(32)
        cursor.execute("DELETE FROM menu_sessions WHERE expires_at<=UTC_TIMESTAMP()")
        cursor.execute(
            """INSERT INTO menu_sessions (token_hash,user_id,expires_at)
               VALUES (%s,%s,DATE_ADD(UTC_TIMESTAMP(),INTERVAL 12 HOUR))""",
            (hashlib.sha256(token.encode()).hexdigest(), user["id"]),
        )
    response.set_cookie(COOKIE, token, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https", max_age=43200)
    return {"username": user["username"], "is_admin": bool(user["is_admin"])}


@app.post("/api/logout", dependencies=[Depends(same_origin)])
def logout(request: Request, response: Response, user=Depends(current_user)):
    token = request.cookies[COOKIE]
    with connection() as db:
        db.cursor().execute("DELETE FROM menu_sessions WHERE token_hash=%s",
                            (hashlib.sha256(token.encode()).hexdigest(),))
    response.delete_cookie(COOKIE)
    return {"status": "logged_out"}


@app.get("/api/me")
def me(user=Depends(current_user)):
    return {"username": user["username"], "is_admin": bool(user["is_admin"])}


@app.get("/api/modules")
def modules(user=Depends(current_user)):
    with connection() as db:
        cursor = db.cursor()
        cursor.execute("SELECT module,capability FROM menu_permissions WHERE user_id=%s",
                       (user["id"],))
        grants = set(cursor.fetchall())
    downloads = preloader.list() if preloader is not None else []
    return [
        {"id": module, "name": name, "allowed": bool(user["is_admin"]) or (module, "use") in grants,
         "available": False, "state": "not_integrated",
         "models_ready": bool([d for d in downloads if d["module"] == module]) and all(
             d["state"] == "ready" for d in downloads if d["module"] == module),
         "reason": "Sichere Modulanbindung und GPU-Koordination noch nicht integriert."}
        for module, name in MODULES.items()
    ]


@app.get("/api/admin/users")
def users(user=Depends(administrator)):
    with connection() as db:
        cursor = db.cursor(dictionary=True)
        cursor.execute("SELECT id,username,is_admin,disabled FROM menu_users ORDER BY username")
        return cursor.fetchall()


@app.post("/api/admin/users", status_code=201, dependencies=[Depends(same_origin)])
def create_user(payload: NewUser, user=Depends(administrator)):
    with connection() as db:
        cursor = db.cursor()
        try:
            cursor.execute("INSERT INTO menu_users (username,password_hash) VALUES (%s,%s)",
                           (payload.username, hash_password(payload.password)))
        except mysql.connector.IntegrityError as exc:
            raise HTTPException(409, "Benutzername bereits vergeben.") from exc
        return {"id": cursor.lastrowid, "username": payload.username}


@app.get("/api/admin/users/{user_id}/permissions")
def permissions(user_id: int, user=Depends(administrator)):
    with connection() as db:
        cursor = db.cursor(dictionary=True)
        cursor.execute("SELECT module,capability FROM menu_permissions WHERE user_id=%s", (user_id,))
        return cursor.fetchall()


@app.put("/api/admin/users/{user_id}/permissions", dependencies=[Depends(same_origin)])
def set_permission(user_id: int, payload: Permission, user=Depends(administrator)):
    if payload.module not in MODULES or payload.capability not in CAPABILITIES:
        raise HTTPException(422, "Unbekanntes Modul oder Recht.")
    with connection() as db:
        cursor = db.cursor()
        cursor.execute("SELECT id FROM menu_users WHERE id=%s", (user_id,))
        if not cursor.fetchone():
            raise HTTPException(404, "Benutzer nicht gefunden.")
        if payload.enabled:
            cursor.execute(
                "INSERT IGNORE INTO menu_permissions (user_id,module,capability) VALUES (%s,%s,%s)",
                (user_id, payload.module, payload.capability),
            )
        else:
            cursor.execute("DELETE FROM menu_permissions WHERE user_id=%s AND module=%s AND capability=%s",
                           (user_id, payload.module, payload.capability))
    return {"status": "saved"}


class ServiceKey(BaseModel):
    value: str | None = Field(default=None, max_length=8192)


def configuration():
    if settings_store is None:
        raise HTTPException(503, "Zentrale Konfiguration ist nicht bereit.")
    return settings_store


def downloads():
    if preloader is None:
        raise HTTPException(503, "Modell-Preloader ist nicht bereit.")
    return preloader


@app.get("/api/admin/config")
def config_list(user=Depends(administrator), store=Depends(configuration)):
    return store.list()


@app.put("/api/admin/config/{service}", dependencies=[Depends(same_origin)])
def config_save(service: str, payload: ServiceKey,
                user=Depends(administrator), store=Depends(configuration)):
    try:
        store.save(service, payload.value)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"status": "saved"}


@app.get("/api/admin/downloads")
def model_downloads(user=Depends(administrator), manager=Depends(downloads)):
    return manager.list()


@app.post("/api/admin/downloads/{model_id}", status_code=202, dependencies=[Depends(same_origin)])
def start_download(model_id: str, user=Depends(administrator), manager=Depends(downloads)):
    try:
        manager.start(model_id)
    except ValueError as exc:
        raise HTTPException(409 if "bereits" in str(exc) else 422, str(exc)) from exc
    return {"status": "queued"}


@app.post("/api/admin/downloads/{model_id}/cancel", dependencies=[Depends(same_origin)])
def cancel_download(model_id: str, user=Depends(administrator), manager=Depends(downloads)):
    try:
        manager.cancel(model_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"status": "cancelling"}
