"""Simulated production login traffic, stored in SQLite.

Real login logs aren't available, so this builds a realistic stand-in from the
*real* test scores:

* every simulated user is one of the test fingers, and their login scores are
  drawn from that finger's own genuine comparisons, so some users are harder
  to match than others, just like in production
* a share of users have a worn sensor; their scores come from the
  half-missing-print test (or, if those score files aren't present, from a
  clearly labelled synthetic degradation)
* a small share of sessions are impostors attacking a random user's account,
  with scores drawn from that user's real impostor comparisons
* a rejected user retries, up to ``max_attempts`` per session; a session that
  fails every attempt is a lockout (the user falls back to a password)

Halfway through, an A/B test starts: users are randomly split, the control
group keeps the current strict threshold and the treatment group gets the
cost-optimal one.

Tables:
    users(user_id, identity_id, device, variant)
    attempts(attempt_id, session_id, user_id, day, ts, attempt_no, is_genuine,
             score, threshold, accepted)
    experiment(key, value)
    VIEW sessions  (one row per session, built from attempts)

``is_genuine`` is known here because it's a simulation. In production it would
come later, from fraud reports and chargebacks.

Usage:
    python -m src.login_sim --results-dir results     # -> results/ab_test/logins.db
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .analyze import load_meta, load_scores, robust_files
from .cost import Scenario, operating_points
from .utils import base_arg_parser, config_from_args

DEFAULTS = {"users": 10000, "days": 28, "sessions_per_day": 1.5, "impostor_share": 0.002,
            "worn_sensor_share": 0.2, "max_attempts": 3, "experiment_start_day": 15,
            "control": "FAR <= 0.0001", "treatment": "minimum cost", "seed": 7}

SCHEMA = """
CREATE TABLE users (
    user_id     INTEGER PRIMARY KEY,
    identity_id INTEGER NOT NULL,      -- which test finger this user is
    device      TEXT    NOT NULL,      -- 'good' or 'worn'
    variant     TEXT    NOT NULL       -- A/B arm from the experiment start: 'control' / 'treatment'
);
CREATE TABLE attempts (
    attempt_id  INTEGER PRIMARY KEY,
    session_id  INTEGER NOT NULL,
    user_id     INTEGER NOT NULL REFERENCES users(user_id),   -- the account being logged into
    day         INTEGER NOT NULL,
    ts          TEXT    NOT NULL,
    attempt_no  INTEGER NOT NULL,      -- 1, 2, 3 within the session
    is_genuine  INTEGER NOT NULL,      -- 1 = the real user, 0 = impostor
    score       REAL    NOT NULL,
    threshold   REAL    NOT NULL,
    accepted    INTEGER NOT NULL
);
CREATE TABLE experiment (key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX idx_attempts_session ON attempts(session_id);
CREATE INDEX idx_attempts_user_day ON attempts(user_id, day);
CREATE VIEW sessions AS
SELECT  a.session_id,
        a.user_id,
        a.day,
        a.is_genuine,
        MAX(a.threshold)                                   AS threshold,
        COUNT(*)                                           AS attempts,
        MAX(a.accepted)                                    AS success,
        MIN(CASE WHEN a.accepted = 1 THEN a.attempt_no END) AS accepted_on_attempt
FROM attempts a
GROUP BY a.session_id;
"""


class Sampler:
    """Draw scores for a given identity from its own comparisons."""

    def __init__(self, scores: np.ndarray, identity: np.ndarray, n_ids: int):
        order = np.argsort(identity, kind="stable")
        self.s = scores[order]
        self.count = np.bincount(identity, minlength=n_ids)
        self.start = np.r_[0, np.cumsum(self.count)[:-1]]

    def draw(self, ids: np.ndarray, rng, k: int = 1) -> np.ndarray:
        c = self.count[ids]
        if (c == 0).any():
            raise ValueError("an identity has no comparisons to sample from")
        u = rng.random((len(ids), k))
        return self.s[self.start[ids][:, None] + np.floor(u * c[:, None]).astype(int)]


def thresholds(g: np.ndarray, i: np.ndarray, sc: Scenario, control: str, treatment: str) -> Tuple[float, float]:
    ops = {r["operating_point"]: r["threshold"] for r in operating_points(g, i, sc)}
    for name in (control, treatment):
        if name not in ops:        # e.g. too few impostor comparisons for a FAR target
            print(f"[login_sim] operating point '{name}' not reachable on this data; using EER")
    return ops.get(control, ops["EER"]), ops.get(treatment, ops["EER"])


def simulate(scores: Dict, pairs: Dict, worn: Optional[Tuple[np.ndarray, np.ndarray]],
             thr: Tuple[float, float], p: Dict) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(p["seed"])
    gm = pairs["genuine"].astype(bool)
    n_ids = int(max(pairs["probe_identity"].max(), pairs["enroll_identity"].max())) + 1
    g, i = scores
    gen = Sampler(g, pairs["probe_identity"][gm], n_ids)
    imp = Sampler(i, pairs["enroll_identity"][~gm], n_ids)
    worn_gen = Sampler(worn[0], pairs["probe_identity"][gm], n_ids) if worn is not None else None

    U, D, A = p["users"], p["days"], p["max_attempts"]
    have = np.nonzero(gen.count > 0)[0]
    identity = rng.choice(have, U)
    device = np.where(rng.random(U) < p["worn_sensor_share"], "worn", "good")
    variant = np.where(rng.random(U) < 0.5, "control", "treatment")

    # genuine sessions: Poisson per user and day
    n_sess = rng.poisson(p["sessions_per_day"], (U, D))
    uu, dd = np.nonzero(n_sess)
    reps = n_sess[uu, dd]
    s_user, s_day = np.repeat(uu, reps), np.repeat(dd, reps) + 1
    s_gen = np.ones(len(s_user), bool)
    # impostor sessions against random accounts
    n_imp = rng.binomial(len(s_user), p["impostor_share"])
    s_user = np.r_[s_user, rng.integers(0, U, n_imp)]
    s_day = np.r_[s_day, rng.integers(1, D + 1, n_imp)]
    s_gen = np.r_[s_gen, np.zeros(n_imp, bool)]

    order = np.lexsort((rng.random(len(s_day)), s_day))      # chronological
    s_user, s_day, s_gen = s_user[order], s_day[order], s_gen[order]
    n = len(s_user)
    ids = identity[s_user]

    sc = np.empty((n, A))
    gi = np.nonzero(s_gen)[0]
    is_worn = device[s_user] == "worn"
    good = gi[~is_worn[gi]]
    bad = gi[is_worn[gi]]
    sc[good] = gen.draw(ids[good], rng, A)
    if worn_gen is not None:
        sc[bad] = worn_gen.draw(ids[bad], rng, A)
    else:   # synthetic fallback: a worn sensor loses part of the print
        sc[bad] = gen.draw(ids[bad], rng, A) - rng.gamma(2.0, 0.08, (len(bad), A))
    ii = np.nonzero(~s_gen)[0]
    sc[ii] = imp.draw(ids[ii], rng, A)

    in_exp = s_day >= p["experiment_start_day"]
    t = np.where(in_exp & (variant[s_user] == "treatment"), thr[1], thr[0])
    acc = sc >= t[:, None]
    first = np.where(acc.any(1), acc.argmax(1), A - 1)        # index of the last attempt made
    n_att = first + 1

    rows = np.repeat(np.arange(n), n_att)
    att_no = np.arange(len(rows)) - np.repeat(np.cumsum(n_att) - n_att, n_att) + 1
    secs = rng.integers(6 * 3600, 23 * 3600, n)               # daytime logins
    ts_s = np.repeat(secs, n_att) + (att_no - 1) * rng.integers(5, 40, len(rows))
    return {"users": {"identity": identity, "device": device, "variant": variant},
            "attempts": {"session_id": rows, "user_id": s_user[rows], "day": s_day[rows],
                         "ts_seconds": ts_s, "attempt_no": att_no, "is_genuine": s_gen[rows].astype(int),
                         "score": sc[rows, att_no - 1], "threshold": t[rows],
                         "accepted": acc[rows, att_no - 1].astype(int)}}


def write_db(sim: Dict, meta: Dict[str, str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    u = sim["users"]
    con.executemany("INSERT INTO users VALUES (?,?,?,?)",
                    zip(range(len(u["identity"])), u["identity"].tolist(), u["device"].tolist(),
                        u["variant"].tolist()))
    a = sim["attempts"]
    base = np.datetime64("2026-01-01T00:00:00")
    ts = (base + (a["day"] - 1).astype("timedelta64[D]") + a["ts_seconds"].astype("timedelta64[s]"))
    con.executemany("INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?,?,?)",
                    zip(range(len(a["day"])), a["session_id"].tolist(), a["user_id"].tolist(),
                        a["day"].tolist(), np.datetime_as_string(ts).tolist(), a["attempt_no"].tolist(),
                        a["is_genuine"].tolist(), np.round(a["score"], 5).tolist(),
                        np.round(a["threshold"], 5).tolist(), a["accepted"].tolist()))
    con.executemany("INSERT INTO experiment VALUES (?,?)", meta.items())
    con.commit()
    con.close()
    return path


def build(cfg: dict, db_path: Optional[Path] = None) -> Tuple[Path, Dict]:
    res = Path(cfg["paths"]["results_dir"])
    p = {**DEFAULTS, **cfg.get("simulation", {})}
    scores = load_scores(res, "neural_stolen")
    if scores is None:
        raise SystemExit("missing results/scores/neural_stolen.npz")
    meta = load_meta(res, len(scores[0]), len(scores[1]))
    if meta is None:
        raise SystemExit("needs scores/pairs.npz (saved by src.evaluate)")
    partial = robust_files(res).get(("partial", 0.5))
    worn = partial["neural"] if partial else None
    sc = Scenario(**cfg.get("analysis", {}).get("cost", {}))
    thr = thresholds(*scores, sc, p["control"], p["treatment"])
    sim = simulate(scores, meta["pairs"], worn, thr, p)
    info = {"experiment_start_day": str(p["experiment_start_day"]), "days": str(p["days"]),
            "control_threshold": f"{thr[0]:.5f}", "treatment_threshold": f"{thr[1]:.5f}",
            "control_rule": p["control"], "treatment_rule": p["treatment"],
            "worn_sensor_scores": "half-missing-print test" if worn is not None else "synthetic degradation",
            "max_attempts": str(p["max_attempts"])}
    path = db_path or res / "ab_test" / "logins.db"
    write_db(sim, info, path)
    n = len(sim["attempts"]["day"])
    print(f"[login_sim] {len(sim['users']['identity']):,} users, {n:,} attempts -> {path}")
    return path, info


def main() -> None:
    build(config_from_args(base_arg_parser(__doc__).parse_args()))


if __name__ == "__main__":
    main()
