"""RevoPrint as a small HTTP service.

    uvicorn api.main:app --port 8000        (then open http://localhost:8000/docs)

Flow:
  POST /users/{id}/enroll   fingerprint image      -> key_token (shown once, never stored)
  POST /users/{id}/verify   image + key_token      -> match / score
  POST /users/{id}/revoke                          -> template deleted, re-enroll for a new key

The server keeps only the protected template. The key lives with the user (in a real
system: a phone keystore or a smart card). Steal the database and you get templates
that are useless without the keys, and that stop matching anything after a revoke.

Settings (environment variables):
  REVOPRINT_DB         SQLite file            (default: data/api/revoprint.db)
  REVOPRINT_CKPT_DIR   model checkpoints      (default: checkpoints/demo)
  REVOPRINT_DEMO       "1" turns on /demo/* routes that simulate a database breach.
                       Leave off for anything real.
"""
from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Form, HTTPException, Path as PathParam, Request, UploadFile
from pydantic import BaseModel, Field

from app.demo_core import DEFAULT_CKPT_DIR, ROOT, load_models, new_key_seed
from api.store import Store

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MIN_SIDE = 32
LOCKOUT_FAILURES = 5          # failed verifies in a row ...
LOCKOUT_WINDOW_S = 15 * 60    # ... within 15 minutes locks the account
USER_ID = PathParam(pattern=r"^[A-Za-z0-9_.-]{1,64}$",
                    description="Letters, digits, '.', '_' or '-' (max 64)")
TOKEN_RE = re.compile(r"^[0-9a-f]{16}$")


def _settings():
    return {
        "db": os.environ.get("REVOPRINT_DB", str(ROOT / "data" / "api" / "revoprint.db")),
        "ckpt": os.environ.get("REVOPRINT_CKPT_DIR", str(DEFAULT_CKPT_DIR)),
        "demo": os.environ.get("REVOPRINT_DEMO", "0") == "1",
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = _settings()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    app.state.models = load_models(Path(s["ckpt"]))
    app.state.store = Store(s["db"])
    app.state.demo = s["demo"]
    yield


app = FastAPI(
    title="RevoPrint API",
    version="1.0",
    description="Revocable fingerprint templates: enroll, verify, revoke. "
                "The server stores protected templates only; keys stay with the user.",
    lifespan=lifespan,
)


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
    if min(gray.shape) < MIN_SIDE:
        raise HTTPException(400, f"image too small (need at least {MIN_SIDE}x{MIN_SIDE})")
    return gray


def parse_token(key_token: str) -> int:
    if not TOKEN_RE.match(key_token):
        raise HTTPException(400, "key_token must be the 16 hex characters returned by enroll")
    return int(key_token, 16)


def to_token(seed: int) -> str:
    return f"{seed:016x}"


def template_for(models, gray: np.ndarray, seed: int) -> np.ndarray:
    return models.protect(models.embed(gray), seed).numpy().astype(np.float32)


# ---------------- schemas ----------------
class EnrollOut(BaseModel):
    user_id: str
    key_version: int
    key_token: str = Field(description="Give this to the user. The server does not keep it; "
                                       "lose it and the user has to revoke and re-enroll.")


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
    recent_attempts: list[dict]


class ReplayIn(BaseModel):
    template: list[float]


# ---------------- routes ----------------
@app.get("/health")
def health(request: Request):
    m = get_models(request)
    return {"status": "ok", "threshold": round(m.threshold, 4),
            "template_dim": m.protector.template_dim, "demo_routes": request.app.state.demo}


@app.post("/users/{user_id}/enroll", response_model=EnrollOut, status_code=201)
async def enroll(user_id: str = USER_ID, image: UploadFile = File(...),
                 store: Store = Depends(get_store), models=Depends(get_models)):
    user = store.get_user(user_id)
    if user and user["status"] == "active":
        raise HTTPException(409, "already enrolled; revoke first to re-enroll with a new key")
    gray = await read_image(image)
    seed = new_key_seed()
    user = store.save_template(user_id, template_for(models, gray, seed))
    store.log(user_id, "enroll")
    return EnrollOut(user_id=user_id, key_version=user["key_version"], key_token=to_token(seed))


@app.post("/users/{user_id}/verify", response_model=VerifyOut)
async def verify(user_id: str = USER_ID, image: UploadFile = File(...),
                 key_token: str = Form(...),
                 store: Store = Depends(get_store), models=Depends(get_models)):
    seed = parse_token(key_token)
    stored = store.get_template(user_id)
    if stored is None:
        raise HTTPException(404, "user not enrolled (or revoked)")
    if store.recent_failures(user_id, LOCKOUT_WINDOW_S) >= LOCKOUT_FAILURES:
        raise HTTPException(429, "too many failed attempts; try again later")
    gray = await read_image(image)
    score = float(np.dot(template_for(models, gray, seed), stored))
    ok = score >= models.threshold
    store.log(user_id, "verify", score, ok)
    return VerifyOut(user_id=user_id, match=ok, score=round(score, 4),
                     threshold=round(models.threshold, 4))


@app.post("/users/{user_id}/revoke")
def revoke(user_id: str = USER_ID, store: Store = Depends(get_store)):
    user = store.get_user(user_id)
    if user is None:
        raise HTTPException(404, "unknown user")
    store.revoke(user_id)
    store.log(user_id, "revoke")
    return {"user_id": user_id, "status": "revoked",
            "next": "enroll again to get a new key; the old template is gone"}


@app.get("/users/{user_id}", response_model=UserOut)
def get_user(user_id: str = USER_ID, store: Store = Depends(get_store)):
    user = store.get_user(user_id)
    if user is None:
        raise HTTPException(404, "unknown user")
    return UserOut(user_id=user_id, status=user["status"], key_version=user["key_version"],
                   created_at=user["created_at"], updated_at=user["updated_at"],
                   recent_attempts=store.history(user_id))


@app.get("/stats")
def stats(store: Store = Depends(get_store)):
    return store.stats()


# ---------------- breach simulation (REVOPRINT_DEMO=1 only) ----------------
def require_demo(request: Request):
    if not request.app.state.demo:
        raise HTTPException(404, "Not Found")


@app.get("/demo/templates", dependencies=[Depends(require_demo)])
def dump_templates(store: Store = Depends(get_store)):
    """What an attacker gets from a stolen database: templates, no keys."""
    return store.all_templates()


@app.post("/demo/replay/{user_id}", dependencies=[Depends(require_demo)])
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
