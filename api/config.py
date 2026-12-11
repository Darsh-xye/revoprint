"""Every setting comes from an environment variable, read once at startup."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from app.demo_core import DEFAULT_CKPT_DIR, ROOT


def _list(name: str) -> list[str]:
    return [v.strip() for v in os.environ.get(name, "").split(",") if v.strip()]


@dataclass
class Settings:
    db: str = field(default_factory=lambda: os.environ.get(
        "REVOPRINT_DB", str(ROOT / "data" / "api" / "revoprint.db")))
    ckpt_dir: str = field(default_factory=lambda: os.environ.get(
        "REVOPRINT_CKPT_DIR", str(DEFAULT_CKPT_DIR)))
    # Keys client apps send in X-API-Key. Empty = open (fine on localhost, not online).
    api_keys: list[str] = field(default_factory=lambda: _list("REVOPRINT_API_KEYS"))
    # Key for /v1/admin/* and /metrics. Empty = admin routes switched off.
    admin_key: str = field(default_factory=lambda: os.environ.get("REVOPRINT_ADMIN_KEY", ""))
    demo: bool = field(default_factory=lambda: os.environ.get("REVOPRINT_DEMO", "0") == "1")
    rate_limit_per_min: int = field(default_factory=lambda: int(
        os.environ.get("REVOPRINT_RATE_LIMIT", "60")))
    cors_origins: list[str] = field(default_factory=lambda: _list("REVOPRINT_CORS_ORIGINS"))
    log_retention_days: float = field(default_factory=lambda: float(
        os.environ.get("REVOPRINT_LOG_RETENTION_DAYS", "90")))

    @property
    def auth_required(self) -> bool:
        return bool(self.api_keys)
