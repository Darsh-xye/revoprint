"""RevoPrint as an HTTP service.

    uvicorn api.main:app --port 8000
    web page:  http://localhost:8000/        API docs:  http://localhost:8000/docs

Flow:
  POST /v1/users/{id}/enroll   image + consent       -> key_token (shown once, never stored)
  POST /v1/users/{id}/verify   image + key_token     -> match / score
  POST /v1/users/{id}/revoke   image + key_token     -> template deleted; enroll again for a new key
  POST /v1/users/{id}/delete   image + key_token     -> everything about the user erased

The server keeps only the protected template. The key stays with the user (the web
page keeps it in the browser; a real app would use the phone's keystore or a card).
A stolen database is templates without keys, and a revoke makes old copies useless.

Settings are environment variables; see api/config.py and DEPLOY.md.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Form, HTTPException, Path as PathParam, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.demo_core import load_models, new_key_seed
from api import quality
from api.config import Settings
from api.metrics import Metrics
from api.security import RateLimiter, rate_limit, require_admin, require_client
from api.store import Store

VERSION = "1.1"
STATIC = Path(__file__).parent / "static"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
LOCKOUT_FAILURES = 5          # failed checks in a row ...
LOCKOUT_WINDOW_S = 15 * 60    # ... within 15 minutes lock the account
USER_ID = PathParam(pattern=r"^[A-Za-z0-9_.-]{1,64}$",
                    description="Letters, digits, '.', '_' or '-' (max 64)")
TOKEN_RE = re.compile(r"^[0-9a-f]{16}$")

log = logging.getLogger("revoprint")


def _setup_logging():
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False


def _event(**fields):
    log.info(json.dumps({"ts": round(time.time(), 3), **fields}))


@asynccontextmanager
async def lifespan(app: FastAPI):
    _setup_logging()
    s = Settings()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    app.state.settings = s
    app.state.models = load_models(Path(s.ckpt_dir))
    app.state.store = Store(s.db)
    app.state.limiter = RateLimiter(s.rate_limit_per_min)
    app.state.metrics = Metrics()
    purged = app.state.store.purge_attempts(s.log_retention_days) if s.log_retention_days > 0 else 0
    if not s.api_keys:
        _event(level="warning", msg="REVOPRINT_API_KEYS is not set: the API is open to anyone "
                                    "who can reach it. Fine on localhost, not online.")
    if s.demo:
        _event(level="warning", msg="REVOPRINT_DEMO=1: breach-simulation routes are on.")
    _event(level="info", msg="started", version=VERSION, auth=s.auth_required,
           admin=bool(s.admin_key), purged_old_attempts=purged)
    yield


app = FastAPI(
    title="RevoPrint API",
    version=VERSION,
    description="Revocable fingerprint templates. The server stores protected templates "
                "only; keys stay with the user. Send `X-API-Key` when the server has keys set.",
    lifespan=lifespan,
)

_cors = [o.strip() for o in os.environ.get("REVOPRINT_CORS_ORIGINS", "").split(",") if o.strip()]
if _cors:
    app.add_middleware(CORSMiddleware, allow_origins=_cors, allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["X-API-Key", "Content-Type"])


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = request.headers.get("x-request-id", "")[:64] or uuid.uuid4().hex[:16]
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        elapsed = time.perf_counter() - start
        route = getattr(request.scope.get("route"), "path", "unmatched")
        metrics = getattr(request.app.state, "metrics", None)
        if metrics:
            metrics.observe(request.method, route, status, elapsed)
        # path params (the user id) are fine to log; keys, images and scores never are
        _event(level="info", rid=rid, method=request.method, route=route,
               path=request.url.path, status=status, ms=round(elapsed * 1000, 1))
    response.headers["X-Request-ID"] = rid
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    return response


# ---------------- helpers ----------------
def get_store(request: Request) -> Store:
    return request.app.state.store


def get_models(request: Request):
    return request.app.state.models


async def read_image(image: UploadFile) -> np.ndarray:
    data = await image.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image larger than 5 MB")
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    if gray is None:
        raise HTTPException(400, "could not read the file as an image (use PNG, JPEG or BMP)")
    ok, reason, info = quality.assess(gray)
    if not ok:
        raise HTTPException(422, {"error": reason, "quality": info})
    return gray


def parse_token(key_token: str) -> int:
    key_token = key_token.strip().lower()
    if not TOKEN_RE.match(key_token):
        raise HTTPException(400, "key_token must be the 16 hex characters returned by enroll")
    return int(key_token, 16)


def to_token(seed: int) -> str:
    return f"{seed:016x}"


def template_for(models, gray: np.ndarray, seed: int) -> np.ndarray:
    return models.protect(models.embed(gray), seed).numpy().astype(np.float32)


async def check_identity(request: Request, user_id: str, image: UploadFile, key_token: str,
                         kind: str) -> tuple[float, bool]:
    """Finger + key against the stored template, with lockout. Logged as `kind`."""
    store, models = get_store(request), get_models(request)
    seed = parse_token(key_token)
    stored = store.get_template(user_id)
    if stored is None:
        raise HTTPException(404, "user not enrolled (or revoked)")
    if store.recent_failures(user_id, LOCKOUT_WINDOW_S) >= LOCKOUT_FAILURES:
        raise HTTPException(429, "too many failed attempts; try again in 15 minutes")
    gray = await read_image(image)
    score = float(np.dot(template_for(models, gray, seed), stored))
    ok = score >= models.threshold
    store.log(user_id, kind, score, ok)
    request.app.state.metrics.decision(kind, ok)
    return score, ok


# ---------------- schemas ----------------
class EnrollOut(BaseModel):
    user_id: str
    key_version: int
    key_token: str = Field(description="Give this to the user. The server does not keep it; "
                                       "lose it and an admin has to revoke so the user can re-enroll.")


class VerifyOut(BaseModel):
    user_id: str
    match: bool
    score: float
    threshold: float


class UserOut(BaseModel):
    user_id: str
    status: str
    key_version: int
    created_at: float
    updated_at: float
    consent_at: float | None = None
    recent_attempts: list[dict] = []


class ReplayIn(BaseModel):
    template: list[float]


client = [Depends(require_client)]
limited = [Depends(require_client), Depends(rate_limit)]


# ---------------- public ----------------
@app.get("/", include_in_schema=False)
def index():
    resp = FileResponse(STATIC / "index.html")
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; "
        "connect-src 'self'; frame-ancestors 'none'")
    return resp


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/health", tags=["service"])
def health(request: Request):
    s, m = request.app.state.settings, get_models(request)
    return {"status": "ok", "version": VERSION, "threshold": round(m.threshold, 4),
            "template_dim": m.protector.template_dim, "auth_required": s.auth_required,
            "demo_routes": s.demo}


# ---------------- users ----------------
@app.post("/v1/users/{user_id}/enroll", response_model=EnrollOut, status_code=201,
          dependencies=limited, tags=["users"])
async def enroll(user_id: str = USER_ID, image: UploadFile = File(...),
                 consent: bool = Form(..., description="The person agreed to have their "
                                                        "fingerprint processed. Must be true."),
                 store: Store = Depends(get_store), models=Depends(get_models)):
    if not consent:
        raise HTTPException(400, "consent is required to enroll a fingerprint")
    user = store.get_user(user_id)
    if user and user["status"] == "active":
        raise HTTPException(409, "already enrolled; revoke first to re-enroll with a new key")
    gray = await read_image(image)
    seed = new_key_seed()
    user = store.save_template(user_id, template_for(models, gray, seed))
    store.log(user_id, "enroll")
    return EnrollOut(user_id=user_id, key_version=user["key_version"], key_token=to_token(seed))


@app.post("/v1/users/{user_id}/verify", response_model=VerifyOut, dependencies=limited,
          tags=["users"])
async def verify(request: Request, user_id: str = USER_ID, image: UploadFile = File(...),
                 key_token: str = Form(...)):
    score, ok = await check_identity(request, user_id, image, key_token, "verify")
    return VerifyOut(user_id=user_id, match=ok, score=round(score, 4),
                     threshold=round(get_models(request).threshold, 4))


@app.post("/v1/users/{user_id}/revoke", dependencies=limited, tags=["users"])
async def revoke_self(request: Request, user_id: str = USER_ID, image: UploadFile = File(...),
                      key_token: str = Form(...)):
    """The user revokes their own key. Needs their finger and current key, so nobody
    else can lock them out. Lost the key? An admin can revoke instead."""
    score, ok = await check_identity(request, user_id, image, key_token, "revoke")
    if not ok:
        raise HTTPException(403, "fingerprint and key don't match; nothing was revoked")
    get_store(request).revoke(user_id)
    return {"user_id": user_id, "status": "revoked",
            "next": "enroll again to get a new key; the old template is gone"}


@app.post("/v1/users/{user_id}/delete", dependencies=limited, tags=["users"])
async def delete_self(request: Request, user_id: str = USER_ID, image: UploadFile = File(...),
                      key_token: str = Form(...)):
    """Erase the account: template, account row and attempt history."""
    score, ok = await check_identity(request, user_id, image, key_token, "delete")
    if not ok:
        raise HTTPException(403, "fingerprint and key don't match; nothing was deleted")
    get_store(request).delete_user(user_id)
    return {"user_id": user_id, "status": "deleted"}


@app.get("/v1/users/{user_id}", response_model=UserOut, dependencies=client, tags=["users"])
def get_user(user_id: str = USER_ID, store: Store = Depends(get_store)):
    user = store.get_user(user_id)
    if user is None:
        raise HTTPException(404, "unknown user")
    return UserOut(**{k: user[k] for k in UserOut.model_fields if k in user},
                   recent_attempts=store.history(user_id))


# ---------------- admin (REVOPRINT_ADMIN_KEY) ----------------
admin = [Depends(require_admin)]


@app.get("/v1/admin/users", response_model=list[UserOut], dependencies=admin, tags=["admin"])
def list_users(limit: int = 100, offset: int = 0, store: Store = Depends(get_store)):
    return [UserOut(**u) for u in store.list_users(min(max(limit, 1), 1000), max(offset, 0))]


@app.post("/v1/admin/users/{user_id}/revoke", dependencies=admin, tags=["admin"])
def admin_revoke(user_id: str = USER_ID, store: Store = Depends(get_store)):
    """For a user who lost their key: revoke so they can enroll again."""
    if store.get_user(user_id) is None:
        raise HTTPException(404, "unknown user")
    store.revoke(user_id)
    store.log(user_id, "admin_revoke")
    return {"user_id": user_id, "status": "revoked"}


@app.delete("/v1/admin/users/{user_id}", dependencies=admin, tags=["admin"])
def admin_delete(user_id: str = USER_ID, store: Store = Depends(get_store)):
    if not store.delete_user(user_id):
        raise HTTPException(404, "unknown user")
    return {"user_id": user_id, "status": "deleted"}


@app.get("/v1/admin/stats", dependencies=admin, tags=["admin"])
def stats(store: Store = Depends(get_store)):
    return store.stats()


@app.get("/metrics", dependencies=admin, response_class=PlainTextResponse, tags=["admin"])
def metrics(request: Request):
    return request.app.state.metrics.render()


# ---------------- breach simulation (REVOPRINT_DEMO=1 only) ----------------
def require_demo(request: Request):
    if not request.app.state.settings.demo:
        raise HTTPException(404, "Not Found")


demo = [Depends(require_demo), Depends(require_client)]


@app.get("/v1/demo/templates", dependencies=demo, tags=["demo"])
def dump_templates(store: Store = Depends(get_store)):
    """What an attacker gets from a stolen database: templates, no keys."""
    return store.all_templates()


@app.post("/v1/demo/replay/{user_id}", dependencies=demo, tags=["demo"])
def replay(body: ReplayIn, user_id: str = USER_ID,
           store: Store = Depends(get_store), models=Depends(get_models)):
    """Compare a leaked template with what is stored now. Before a revoke this matches;
    after revoke + re-enroll it should not."""
    stored = store.get_template(user_id)
    if stored is None:
        raise HTTPException(404, "user not enrolled (or revoked)")
    leaked = np.asarray(body.template, dtype=np.float32)
    if leaked.shape != stored.shape:
        raise HTTPException(400, f"template must have {stored.size} values")
    score = float(np.dot(leaked, stored))
    ok = score >= models.threshold
    store.log(user_id, "replay", score, ok)
    return {"user_id": user_id, "match": ok, "score": round(score, 4)}
