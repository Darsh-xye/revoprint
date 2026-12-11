"""Login analytics dashboard: simulated production traffic in SQLite, A/B test result,
and a read-only SQL box to explore the data yourself."""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SQL_DIR = ROOT / "sql"
RESULTS = ROOT / "results"
MAX_ROWS = 2000

st.set_page_config(page_title="RevoPrint - login analytics", page_icon="📊", layout="wide")
st.title("📊 Login analytics")
st.caption("28 days of simulated fingerprint logins for 10,000 users. Every score is drawn from the "
           "real test results; halfway through, an A/B test loosens the decision threshold for half "
           "the users. The data lives in SQLite. The queries below are the ones in `sql/`.")


@st.cache_resource(show_spinner="Simulating 28 days of logins (about 10 s)...")
def database() -> str:
    from src.login_sim import build
    from src.utils import load_config
    cfg = load_config(ROOT / "config.yaml", overrides={"paths": {"results_dir": str(RESULTS)}})
    path = Path(tempfile.gettempdir()) / "revoprint_logins.db"
    build(cfg, path)
    return str(path)


def read_only():
    con = sqlite3.connect(f"file:{database()}?mode=ro", uri=True, check_same_thread=False)
    steps = {"n": 0}

    def guard():                       # stop runaway queries
        steps["n"] += 1
        return 1 if steps["n"] > 20000 else 0
    con.set_progress_handler(guard, 10000)
    return con


try:
    con = read_only()
except Exception as e:                 # missing score files etc.
    st.error(f"Could not build the login database: {e}")
    st.stop()

# ------------------------------------------------------------------ KPIs
daily = pd.read_sql((SQL_DIR / "01_daily_kpis.sql").read_text(), con)
info = dict(con.execute("SELECT key, value FROM experiment").fetchall())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Genuine logins", f"{daily.genuine_sessions.sum():,}")
c2.metric("First-try success", f"{(daily.first_try_success * daily.genuine_sessions).sum() / daily.genuine_sessions.sum():.2%}")
c3.metric("Lockouts", f"{daily.lockouts.sum():,}")
c4.metric("Impostors let in", f"{daily.impostor_successes.sum()} of {daily.impostor_sessions.sum():,}")

st.subheader("Daily first-try success")
st.line_chart(daily.set_index("day")[["first_try_success"]], height=220)

# ------------------------------------------------------------------ A/B result
st.subheader("A/B test: loosening the threshold")
st.write(f"From day {info['experiment_start_day']}: control keeps **{info['control_rule']}** "
         f"({float(info['control_threshold']):.3f}); treatment gets **{info['treatment_rule']}** "
         f"({float(info['treatment_threshold']):.3f}).")
arm = pd.read_sql("""SELECT s.day, u.variant, AVG(COALESCE(s.accepted_on_attempt, 99) > 1) AS first_try_failure
                     FROM sessions s JOIN users u USING (user_id) WHERE s.is_genuine = 1
                     GROUP BY s.day, u.variant""", con)
st.line_chart(arm.pivot(index="day", columns="variant", values="first_try_failure"), height=220)
ab_json = RESULTS / "ab_test" / "ab_test.json"
if ab_json.exists():
    ab = json.loads(ab_json.read_text())
    cu, dec = ab["primary_cuped"], ab["decision"]
    a1, a2, a3 = st.columns(3)
    a1.metric("Effect on first-try failure (CUPED)", f"{100 * cu['diff']:+.2f} pp",
              help=f"95% CI {100 * cu['low']:+.2f} to {100 * cu['high']:+.2f} pp, p = {cu['p_value']:.2g}")
    a2.metric("Variance removed by CUPED", f"{ab['cuped_variance_reduction']:.0%}")
    a3.metric("Net value per day (1M logins)", f"{dec['net_per_day']:+,.0f}")
    st.caption("Full analysis, including the power analysis, A/A checks and the impostor guardrail: "
               "`results/AB_TEST.md`.")

# ------------------------------------------------------------------ SQL explorer
st.subheader("Run your own SQL")
with st.expander("Tables"):
    st.code("""users(user_id, identity_id, device, variant)
attempts(attempt_id, session_id, user_id, day, ts, attempt_no, is_genuine, score, threshold, accepted)
sessions  -- view: one row per session (attempts, success, accepted_on_attempt, ...)
experiment(key, value)""", language="sql")
files = sorted(p.name for p in SQL_DIR.glob("*.sql"))
pick = st.selectbox("Start from a saved query", files)
sql = st.text_area("SQL (read-only)", (SQL_DIR / pick).read_text(), height=240, key=f"sql_{pick}")
if st.button("Run"):
    try:
        df = pd.read_sql(sql, con)
        st.caption(f"{len(df):,} rows" + (f", showing the first {MAX_ROWS:,}" if len(df) > MAX_ROWS else ""))
        st.dataframe(df.head(MAX_ROWS), width="stretch")
    except Exception as e:
        st.error(f"{type(e).__name__}: {e}")
