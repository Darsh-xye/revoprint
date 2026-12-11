"""SQLite storage for the API.

Two tables:
* users    - one row per person: the protected template (never the raw embedding,
             never the key), the key version and whether the account is revoked.
* attempts - every enroll / verify / revoke, with the score and the decision.

One connection per call. SQLite in WAL mode handles a single API process with a few
worker threads without trouble; for more than that you'd move to Postgres.
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id      TEXT PRIMARY KEY,
    template     BLOB,                 -- float32 protected template, NULL after revoke
    dim          INTEGER,
    key_version  INTEGER NOT NULL DEFAULT 1,
    status       TEXT NOT NULL DEFAULT 'active',   -- active | revoked
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      TEXT NOT NULL,
    ts           REAL NOT NULL,
    kind         TEXT NOT NULL,        -- enroll | verify | revoke | replay
    score        REAL,
    accepted     INTEGER
);
CREATE INDEX IF NOT EXISTS attempts_user_ts ON attempts(user_id, ts);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    # ---- users ----
    def get_user(self, user_id: str) -> Optional[dict]:
        with self.connect() as con:
            row = con.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return dict(row) if row else None

    def get_template(self, user_id: str) -> Optional[np.ndarray]:
        user = self.get_user(user_id)
        if not user or user["template"] is None:
            return None
        return np.frombuffer(user["template"], dtype=np.float32).copy()

    def save_template(self, user_id: str, template: np.ndarray) -> dict:
        """Insert a new user, or re-enroll a revoked one under the next key version."""
        blob = np.asarray(template, dtype=np.float32).tobytes()
        now = time.time()
        with self.connect() as con:
            row = con.execute("SELECT key_version, status FROM users WHERE user_id = ?",
                              (user_id,)).fetchone()
            if row is None:
                con.execute("INSERT INTO users (user_id, template, dim, key_version, status, "
                            "created_at, updated_at) VALUES (?, ?, ?, 1, 'active', ?, ?)",
                            (user_id, blob, len(template), now, now))
            else:
                con.execute("UPDATE users SET template = ?, dim = ?, key_version = key_version + 1, "
                            "status = 'active', updated_at = ? WHERE user_id = ?",
                            (blob, len(template), now, user_id))
        return self.get_user(user_id)

    def revoke(self, user_id: str) -> None:
        with self.connect() as con:
            con.execute("UPDATE users SET template = NULL, status = 'revoked', updated_at = ? "
                        "WHERE user_id = ?", (time.time(), user_id))

    def all_templates(self) -> dict[str, list[float]]:
        with self.connect() as con:
            rows = con.execute("SELECT user_id, template FROM users "
                               "WHERE template IS NOT NULL").fetchall()
        return {r["user_id"]: np.frombuffer(r["template"], dtype=np.float32).tolist() for r in rows}

    # ---- attempts ----
    def log(self, user_id: str, kind: str, score: float | None = None,
            accepted: bool | None = None) -> None:
        with self.connect() as con:
            con.execute("INSERT INTO attempts (user_id, ts, kind, score, accepted) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (user_id, time.time(), kind, score,
                         None if accepted is None else int(accepted)))

    def recent_failures(self, user_id: str, window_s: float) -> int:
        """Failed verifies since the last success, within the window."""
        since = time.time() - window_s
        with self.connect() as con:
            last_ok = con.execute("SELECT MAX(ts) FROM attempts WHERE user_id = ? AND kind = 'verify' "
                                  "AND accepted = 1", (user_id,)).fetchone()[0] or 0
            return con.execute("SELECT COUNT(*) FROM attempts WHERE user_id = ? AND kind = 'verify' "
                               "AND accepted = 0 AND ts > ?",
                               (user_id, max(since, last_ok))).fetchone()[0]

    def history(self, user_id: str, limit: int = 20) -> list[dict]:
        with self.connect() as con:
            rows = con.execute("SELECT ts, kind, score, accepted FROM attempts WHERE user_id = ? "
                               "ORDER BY id DESC LIMIT ?", (user_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        with self.connect() as con:
            users = con.execute("SELECT status, COUNT(*) n FROM users GROUP BY status").fetchall()
            verify = con.execute(
                "SELECT COUNT(*) n, SUM(accepted) ok, AVG(score) mean_score "
                "FROM attempts WHERE kind = 'verify'").fetchone()
            by_kind = con.execute("SELECT kind, COUNT(*) n FROM attempts GROUP BY kind").fetchall()
        n = verify["n"] or 0
        return {
            "users": {r["status"]: r["n"] for r in users},
            "attempts": {r["kind"]: r["n"] for r in by_kind},
            "verify_accept_rate": (verify["ok"] or 0) / n if n else None,
            "verify_mean_score": verify["mean_score"],
        }
