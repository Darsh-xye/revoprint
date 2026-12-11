"""SQLite storage for the API.

Tables:
* users    - one row per person: the protected template (never the raw embedding,
             never the key), key version, status and when they gave consent.
* attempts - every enroll / verify / revoke, with the score and the decision.

The schema version lives in PRAGMA user_version and MIGRATIONS upgrades older files in
place, so a database in an existing Docker volume keeps working after an upgrade.

One connection per call, WAL mode. That's plenty for one API process; past that, Postgres.
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np

MIGRATIONS = [
    # v1: first release
    """
    CREATE TABLE IF NOT EXISTS users (
        user_id      TEXT PRIMARY KEY,
        template     BLOB,
        dim          INTEGER,
        key_version  INTEGER NOT NULL DEFAULT 1,
        status       TEXT NOT NULL DEFAULT 'active',
        created_at   REAL NOT NULL,
        updated_at   REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS attempts (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id      TEXT NOT NULL,
        ts           REAL NOT NULL,
        kind         TEXT NOT NULL,
        score        REAL,
        accepted     INTEGER
    );
    CREATE INDEX IF NOT EXISTS attempts_user_ts ON attempts(user_id, ts);
    """,
    # v2: record consent for biometric processing
    "ALTER TABLE users ADD COLUMN consent_at REAL;",
]
SCHEMA_VERSION = len(MIGRATIONS)


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.execute("PRAGMA journal_mode=WAL")
            version = con.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and con.execute(
                    "SELECT 1 FROM sqlite_master WHERE name = 'users'").fetchone():
                version = 1          # created by the first release, before versioning
            for i in range(version, SCHEMA_VERSION):
                con.executescript(MIGRATIONS[i])
            con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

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
            row = con.execute("SELECT 1 FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if row is None:
                con.execute("INSERT INTO users (user_id, template, dim, key_version, status, "
                            "created_at, updated_at, consent_at) "
                            "VALUES (?, ?, ?, 1, 'active', ?, ?, ?)",
                            (user_id, blob, len(template), now, now, now))
            else:
                con.execute("UPDATE users SET template = ?, dim = ?, key_version = key_version + 1, "
                            "status = 'active', updated_at = ?, consent_at = ? WHERE user_id = ?",
                            (blob, len(template), now, now, user_id))
        return self.get_user(user_id)

    def revoke(self, user_id: str) -> None:
        with self.connect() as con:
            con.execute("UPDATE users SET template = NULL, status = 'revoked', updated_at = ? "
                        "WHERE user_id = ?", (time.time(), user_id))

    def delete_user(self, user_id: str) -> bool:
        """Erase the person completely: template, account row and their attempt log."""
        with self.connect() as con:
            n = con.execute("DELETE FROM users WHERE user_id = ?", (user_id,)).rowcount
            con.execute("DELETE FROM attempts WHERE user_id = ?", (user_id,))
        return n > 0

    def list_users(self, limit: int = 100, offset: int = 0) -> list[dict]:
        with self.connect() as con:
            rows = con.execute("SELECT user_id, status, key_version, created_at, updated_at, "
                               "consent_at FROM users ORDER BY created_at LIMIT ? OFFSET ?",
                               (limit, offset)).fetchall()
        return [dict(r) for r in rows]

    def users_with_prefix(self, prefix: str) -> list[dict]:
        """Rows (template included) whose id starts with `prefix`. Used by the breach lab."""
        like = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        with self.connect() as con:
            rows = con.execute("SELECT * FROM users WHERE user_id LIKE ? ESCAPE '\\' "
                               "ORDER BY user_id", (like,)).fetchall()
        return [dict(r) for r in rows]

    def purge_prefix(self, prefix: str, older_than_s: float) -> int:
        """Delete sandbox users (and their attempts) created more than `older_than_s` ago."""
        cutoff = time.time() - older_than_s
        old = [u["user_id"] for u in self.users_with_prefix(prefix) if u["created_at"] < cutoff]
        for uid in old:
            self.delete_user(uid)
        return len(old)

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
            last_ok = con.execute("SELECT MAX(ts) FROM attempts WHERE user_id = ? "
                                  "AND kind IN ('verify', 'revoke', 'delete') AND accepted = 1",
                                  (user_id,)).fetchone()[0] or 0
            return con.execute("SELECT COUNT(*) FROM attempts WHERE user_id = ? "
                               "AND kind IN ('verify', 'revoke', 'delete') AND accepted = 0 "
                               "AND ts > ?", (user_id, max(since, last_ok))).fetchone()[0]

    def history(self, user_id: str, limit: int = 20) -> list[dict]:
        with self.connect() as con:
            rows = con.execute("SELECT ts, kind, score, accepted FROM attempts WHERE user_id = ? "
                               "ORDER BY id DESC LIMIT ?", (user_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def recent_attempts(self, limit: int = 25) -> list[dict]:
        with self.connect() as con:
            rows = con.execute("SELECT user_id, ts, kind, score, accepted FROM attempts "
                               "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def purge_attempts(self, older_than_days: float) -> int:
        cutoff = time.time() - older_than_days * 86400
        with self.connect() as con:
            return con.execute("DELETE FROM attempts WHERE ts < ?", (cutoff,)).rowcount

    def backup(self, dest: str | Path) -> Path:
        """Consistent copy of the live database (safe while the API is running)."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = sqlite3.connect(self.path)
        out = sqlite3.connect(str(dest))
        try:
            src.backup(out)
        finally:
            out.close()
            src.close()
        return dest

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
