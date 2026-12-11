"""API keys and a per-IP rate limit."""
from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request


def _matches(given: str | None, keys: list[str]) -> bool:
    if not given:
        return False
    # compare against every key so timing doesn't reveal which one was close
    return any([hmac.compare_digest(given.encode(), k.encode()) for k in keys])


def require_client(request: Request, x_api_key: str | None = Header(None)):
    s = request.app.state.settings
    if not s.api_keys:
        return
    if not _matches(x_api_key, s.api_keys + ([s.admin_key] if s.admin_key else [])):
        raise HTTPException(401, "missing or wrong X-API-Key")


def require_admin(request: Request, x_api_key: str | None = Header(None)):
    s = request.app.state.settings
    if not s.admin_key:
        raise HTTPException(404, "Not Found")
    if not _matches(x_api_key, [s.admin_key]):
        raise HTTPException(401, "admin key required")


class RateLimiter:
    """Sliding one-minute window per client IP, in memory.

    One process only: with several workers each keeps its own count. Behind a proxy
    every request comes from the proxy's IP, so put the limit on the proxy instead
    (or set REVOPRINT_RATE_LIMIT=0 here)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def __call__(self, request: Request):
        if self.per_minute <= 0:
            return
        ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with self.lock:
            q = self.hits[ip]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                raise HTTPException(429, "too many requests from this address; slow down",
                                    headers={"Retry-After": str(int(60 - (now - q[0])) + 1)})
            q.append(now)
            if len(self.hits) > 10_000:        # don't grow forever
                for k in [k for k, v in self.hits.items() if not v or now - v[-1] > 60]:
                    del self.hits[k]


def rate_limit(request: Request):
    request.app.state.limiter(request)
