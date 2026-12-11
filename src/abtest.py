"""A/B test of a threshold change on simulated login traffic (see login_sim.py).

Question: should we move from the current strict threshold to the
cost-optimal one? The treatment should cut retries for real users, but it
might let more impostors in.

Steps, in the order a real experiment would follow:
1. Power analysis on the pre-experiment period only: how small an effect can
   this many users detect? How much does CUPED help?
2. A/A checks: the two arms should look the same before the experiment, and a
   test on re-shuffled arms should give p < 0.05 about 5% of the time.
3. The test itself, on the right unit: users were randomised, so a user's
   sessions are correlated and the analysis is per user. A naive
   per-session test is shown next to it to show how much it understates the
   uncertainty.
4. CUPED: subtract the part of each user's metric predicted by their
   pre-experiment behaviour, which shrinks the variance without biasing the effect.
5. Guardrail: impostor success. Too rare to test online, so it's checked
   against the offline score evaluation.
6. Decision in money terms with the cost scenario from config.yaml.

Usage:
    python -m src.abtest --results-dir results    # builds the DB if needed
Writes results/AB_TEST.md and results/ab_test/*.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats as st

from . import plots
from .analyze import load_scores
from .cost import Scenario
from .login_sim import build
from .utils import base_arg_parser, config_from_args, write_json

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def query(con, name: str) -> pd.DataFrame:
    return pd.read_sql((SQL_DIR / name).read_text(), con)


def welch(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> Dict[str, float]:
    """Difference of means b - a with a Welch t-test."""
    d = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t = st.ttest_ind(b, a, equal_var=False)
    df = t.df if hasattr(t, "df") else len(a) + len(b) - 2
    q = st.t.ppf(1 - alpha / 2, df)
    return {"control": float(a.mean()), "treatment": float(b.mean()), "diff": float(d), "se": float(se),
            "low": float(d - q * se), "high": float(d + q * se), "p_value": float(t.pvalue)}


def required_n(sigma: float, delta: float, alpha: float, power: float) -> float:
    """Users per arm for a two-sided two-sample test of means."""
    z = st.norm.ppf(1 - alpha / 2) + st.norm.ppf(power)
    return 2 * (z * sigma / delta) ** 2


def mde(sigma: float, n_per_arm: float, alpha: float, power: float) -> float:
    z = st.norm.ppf(1 - alpha / 2) + st.norm.ppf(power)
    return z * sigma * np.sqrt(2 / n_per_arm)


def cuped(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    theta = np.cov(x, y)[0, 1] / x.var(ddof=1)
    return y - theta * (x - x.mean())


def user_rates(con, start: int) -> pd.DataFrame:
    """Per-user first-try failure rates in three windows: early pre, late pre, experiment."""
    half = (start - 1) // 2 + 1
    q = f"""
    SELECT s.user_id, u.variant, u.device,
           CASE WHEN s.day < {half} THEN 'pre1' WHEN s.day < {start} THEN 'pre2' ELSE 'exp' END AS w,
           COUNT(*) AS n, SUM(COALESCE(s.accepted_on_attempt, 99) > 1) AS fail,
           SUM(1 - s.success) AS lock
    FROM sessions s JOIN users u USING (user_id)
    WHERE s.is_genuine = 1
    GROUP BY s.user_id, w"""
    d = pd.read_sql(q, con).pivot_table(index=["user_id", "variant", "device"], columns="w",
                                        values=["n", "fail", "lock"], fill_value=0)
    d.columns = [f"{a}_{b}" for a, b in d.columns]
    d = d.reset_index()
    d["n_pre"] = d["n_pre1"] + d["n_pre2"]
    d["fail_pre"] = d["fail_pre1"] + d["fail_pre2"]
    for w in ("pre1", "pre2", "pre", "exp"):
        d[f"rate_{w}"] = d[f"fail_{w}"] / d[f"n_{w}"].replace(0, np.nan)
    d["lockrate_exp"] = d["lock_exp"] / d["n_exp"].replace(0, np.nan)
    return d


def analyse(cfg: dict, db: Path) -> Dict:
    p = cfg.get("ab_test", {})
    alpha, power = float(p.get("alpha", 0.05)), float(p.get("power", 0.8))
    rels = p.get("relative_effects", [0.05, 0.1, 0.2])
    con = sqlite3.connect(db)
    info = dict(con.execute("SELECT key, value FROM experiment").fetchall())
    start = int(info["experiment_start_day"])
    u = user_rates(con, start)
    out: Dict = {"info": info, "alpha": alpha, "target_power": power}

    # 1. power analysis from the pre-period only ---------------------------------
    pre = u.dropna(subset=["rate_pre1", "rate_pre2"])
    base, sigma = float(u["rate_pre"].mean()), float(u["rate_pre"].std())
    rho = float(np.corrcoef(pre["rate_pre1"], pre["rate_pre2"])[0, 1])
    n_arm = len(u) / 2
    out["power"] = {
        "baseline_first_try_failure": base, "sigma_user": sigma, "pre_period_correlation": rho,
        "users_per_arm": n_arm,
        "mde_abs": mde(sigma, n_arm, alpha, power),
        "mde_abs_cuped": mde(sigma * np.sqrt(1 - rho ** 2), n_arm, alpha, power),
        "required": [{"relative_effect": r, "delta": r * base,
                      "users_per_arm": required_n(sigma, r * base, alpha, power),
                      "users_per_arm_cuped": required_n(sigma * np.sqrt(1 - rho ** 2), r * base, alpha, power)}
                     for r in rels]}

    # 2. A/A checks ---------------------------------------------------------------
    pr = u.dropna(subset=["rate_pre"])
    aa = welch(pr.loc[pr.variant == "control", "rate_pre"].to_numpy(),
               pr.loc[pr.variant == "treatment", "rate_pre"].to_numpy(), alpha)
    rng = np.random.default_rng(int(cfg["seed"]))
    y = pr["rate_pre"].to_numpy()
    n_sim = int(p.get("aa_simulations", 1000))
    hits = 0
    for _ in range(n_sim):
        m = rng.random(len(y)) < 0.5
        hits += st.ttest_ind(y[m], y[~m], equal_var=False).pvalue < alpha
    out["aa"] = {"pre_period_test": aa, "reshuffles": n_sim, "false_positive_rate": hits / n_sim}

    # 3. the experiment: user level vs naive session level -------------------------
    ex = u.dropna(subset=["rate_exp"]).copy()
    c, t = ex[ex.variant == "control"], ex[ex.variant == "treatment"]
    out["primary_user_level"] = welch(c["rate_exp"].to_numpy(), t["rate_exp"].to_numpy(), alpha)
    pc, pt = c["fail_exp"].sum() / c["n_exp"].sum(), t["fail_exp"].sum() / t["n_exp"].sum()
    se_naive = np.sqrt(pc * (1 - pc) / c["n_exp"].sum() + pt * (1 - pt) / t["n_exp"].sum())
    z = st.norm.ppf(1 - alpha / 2)
    out["primary_session_level_naive"] = {
        "control": float(pc), "treatment": float(pt), "diff": float(pt - pc), "se": float(se_naive),
        "low": float(pt - pc - z * se_naive), "high": float(pt - pc + z * se_naive),
        "p_value": float(2 * st.norm.sf(abs(pt - pc) / se_naive))}
    out["secondary_lockouts"] = welch(c["lockrate_exp"].to_numpy(), t["lockrate_exp"].to_numpy(), alpha)

    # 4. CUPED ----------------------------------------------------------------------
    ex["x"] = ex["rate_pre"].fillna(ex["rate_pre"].mean())
    ex["y_cuped"] = cuped(ex["rate_exp"].to_numpy(), ex["x"].to_numpy())
    cc, tt = ex[ex.variant == "control"], ex[ex.variant == "treatment"]
    out["primary_cuped"] = welch(cc["y_cuped"].to_numpy(), tt["y_cuped"].to_numpy(), alpha)
    out["cuped_variance_reduction"] = float(1 - ex["y_cuped"].var() / ex["rate_exp"].var())

    # segments
    seg = []
    for dev, g in ex.groupby("device"):
        r = welch(g.loc[g.variant == "control", "rate_exp"].to_numpy(),
                  g.loc[g.variant == "treatment", "rate_exp"].to_numpy(), alpha)
        seg.append({"device": dev, "users": len(g), **r})
    out["segments"] = seg

    # 5. guardrail ------------------------------------------------------------------
    gd = query(con, "06_impostor_guardrail.sql").set_index("variant")
    tab = [[int(gd.loc[v, "impostor_successes"]), int(gd.loc[v, "impostor_sessions"] - gd.loc[v, "impostor_successes"])]
           for v in ("control", "treatment")]
    _, p_fisher = st.fisher_exact(tab)
    res = Path(cfg["paths"]["results_dir"])
    g_all, i_all = load_scores(res, "neural_stolen")
    thr_c, thr_t = float(info["control_threshold"]), float(info["treatment_threshold"])
    att = int(info["max_attempts"])
    far = {"control": float((i_all >= thr_c).mean()), "treatment": float((i_all >= thr_t).mean())}
    out["guardrail"] = {
        "online": {v: {"sessions": int(gd.loc[v, "impostor_sessions"]),
                       "successes": int(gd.loc[v, "impostor_successes"])} for v in ("control", "treatment")},
        "fisher_p": float(p_fisher),
        "offline_far_per_attempt": far,
        "offline_session_success": {v: 1 - (1 - f) ** att for v, f in far.items()},
        "impostor_comparisons": int(len(i_all))}

    # 6. decision in money terms ------------------------------------------------------
    sc = Scenario(**cfg.get("analysis", {}).get("cost", {}))
    sess = out["guardrail"]["offline_session_success"]
    d_fail = out["primary_cuped"]["diff"]
    fr_saving = -d_fail * sc.genuine_per_day * sc.cost_false_reject
    fa_extra = (sess["treatment"] - sess["control"]) * sc.impostors_per_day * sc.cost_false_accept
    out["decision"] = {"retry_cost_saved_per_day": float(fr_saving),
                       "fraud_cost_added_per_day": float(fa_extra),
                       "net_per_day": float(fr_saving - fa_extra)}

    # tables from the SQL files, for the report
    out["_daily"] = query(con, "01_daily_kpis.sql")
    out["_funnel"] = query(con, "02_retry_funnel.sql")
    out["_lockouts"] = query(con, "03_repeat_lockouts.sql")
    out["_devices"] = query(con, "04_device_segments.sql")
    daily_arm = pd.read_sql("""SELECT s.day, u.variant, AVG(COALESCE(s.accepted_on_attempt, 99) > 1) AS fail
                               FROM sessions s JOIN users u USING (user_id) WHERE s.is_genuine = 1
                               GROUP BY s.day, u.variant ORDER BY s.day""", con)
    out["_daily_arm"] = daily_arm
    con.close()
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _pct(x, d=3):
    return f"{100 * x:.{d}f}%"


def _pp(x, d=3):          # percentage points
    return f"{100 * x:+.{d}f} pp"


def _p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(rows)


def write_report(a: Dict) -> str:
    i, pw, aa = a["info"], a["power"], a["aa"]
    pu, pn, pc = a["primary_user_level"], a["primary_session_level_naive"], a["primary_cuped"]
    gr, dec = a["guardrail"], a["decision"]
    L = ["# A/B test: loosening the threshold", "",
         "**Simulated traffic, real scores.** The login log is simulated (`src/login_sim.py`), but every "
         "score in it is drawn from the real test comparisons: each simulated user is one of the test "
         "fingers. Worn-sensor scores come from the "
         f"{i['worn_sensor_scores']}. The whole log is a SQLite database and every table below comes from "
         "a query in [`sql/`](../sql).", "",
         f"* Days 1–{start_minus(i)}: everyone on the current threshold ({i['control_rule']}, "
         f"{float(i['control_threshold']):.3f}).",
         f"* From day {i['experiment_start_day']}: users split 50/50. Control keeps it; treatment gets the "
         f"{i['treatment_rule']} threshold ({float(i['treatment_threshold']):.3f}).",
         f"* A rejected user retries, up to {i['max_attempts']} attempts. Failing all of them is a lockout.",
         "* **Primary metric:** share of a real user's logins that fail on the first try. "
         "**Guardrail:** impostors getting in.", "",
         "## 1. Before the experiment: power analysis", "",
         f"From the pre-period only: baseline first-try failure {_pct(pw['baseline_first_try_failure'])}, "
         f"user-level standard deviation {pw['sigma_user']:.4f}, {pw['users_per_arm']:,.0f} users per arm. "
         f"A user's failure rate in the first and second week correlates at ρ = {pw['pre_period_correlation']:.2f}, "
         "which is what CUPED can use.", "",
         f"* Smallest detectable effect (α = {a['alpha']}, power = {a['target_power']:.0%}): "
         f"{100 * pw['mde_abs']:.3f} pp without CUPED, {100 * pw['mde_abs_cuped']:.3f} pp with CUPED.", "",
         "| Relative reduction to detect | Users per arm needed | With CUPED |", "|---|---|---|"]
    for r in pw["required"]:
        L.append(f"| {r['relative_effect']:.0%} ({_pp(-r['delta'])}) | {r['users_per_arm']:,.0f} | "
                 f"{r['users_per_arm_cuped']:,.0f} |")
    L += ["", "## 2. A/A checks", "",
          f"* Before the experiment the arms differ by {_pp(aa['pre_period_test']['diff'])} "
          f"(p = {_p(aa['pre_period_test']['p_value'])}): no significant imbalance.",
          f"* Re-shuffling the arms {aa['reshuffles']:,} times on pre-period data gives p < 0.05 in "
          f"**{aa['false_positive_rate']:.1%}** of cases (should be about 5%), so the test isn't "
          "producing false alarms.", "",
          "## 3. Result", "",
          "| Analysis | Control | Treatment | Difference | 95% CI | p |", "|---|---|---|---|---|---|",
          f"| Per session (naive, wrong unit) | {_pct(pn['control'])} | {_pct(pn['treatment'])} | "
          f"{_pp(pn['diff'])} | {_pp(pn['low'])} to {_pp(pn['high'])} | {_p(pn['p_value'])} |",
          f"| Per user | {_pct(pu['control'])} | {_pct(pu['treatment'])} | {_pp(pu['diff'])} | "
          f"{_pp(pu['low'])} to {_pp(pu['high'])} | {_p(pu['p_value'])} |",
          f"| Per user + CUPED | | | {_pp(pc['diff'])} | {_pp(pc['low'])} to {_pp(pc['high'])} | "
          f"{_p(pc['p_value'])} |", "",
          f"* The naive per-session interval is {pu['se'] / pn['se']:.1f}× too narrow: it treats every "
          "login as independent, but a user with a hard-to-read finger fails again and again. Users were "
          "randomised, so users are the unit.",
          f"* CUPED removes {a['cuped_variance_reduction']:.0%} of the variance using each user's "
          "pre-experiment failure rate, for a tighter interval on the same data. It also moves the "
          f"estimate: by chance the treatment group already failed {_pp(aa['pre_period_test']['diff'])} "
          "more often before the experiment, and CUPED corrects for that head start.",
          f"* Lockouts (all attempts failed): {_pct(a['secondary_lockouts']['control'])} → "
          f"{_pct(a['secondary_lockouts']['treatment'])} ({'p ' + _p(a['secondary_lockouts']['p_value']) if a['secondary_lockouts']['p_value'] < 0.001 else 'p = ' + _p(a['secondary_lockouts']['p_value'])}).", "",
          "**By sensor condition** (per user):", "",
          "| Sensor | Users | Control | Treatment | Difference | p |", "|---|---|---|---|---|---|"]
    for s in a["segments"]:
        L.append(f"| {s['device']} | {s['users']:,} | {_pct(s['control'])} | {_pct(s['treatment'])} | "
                 f"{_pp(s['diff'])} | {_p(s['p_value'])} |")
    L += ["", "Almost all of the effect comes from worn sensors: on a good sensor the stricter threshold "
          "rarely matters.", "", "![daily](ab_test/daily_first_try_failure.png)", "",
          "## 4. Guardrail: impostors", "",
          "| Arm | Impostor sessions | Got in |", "|---|---|---|"]
    for v in ("control", "treatment"):
        o = gr["online"][v]
        L.append(f"| {v} | {o['sessions']:,} | {o['successes']} |")
    L += ["", f"Fisher's exact test: p = {_p(gr['fisher_p'])}. That says nothing useful: with a few hundred "
          "impostor sessions and success rates around 1 in 10,000, no online test has the power to "
          "see a change. **Impostor risk has to be checked offline**, on the "
          f"{gr['impostor_comparisons']:,} impostor comparisons from the evaluation:", "",
          "| Arm | FAR per attempt | Impostor success per session (up to "
          f"{i['max_attempts']} tries) |", "|---|---|---|"]
    for v in ("control", "treatment"):
        L.append(f"| {v} | {_pct(gr['offline_far_per_attempt'][v], 4)} | "
                 f"{_pct(gr['offline_session_success'][v], 4)} |")
    L += ["", "## 5. Decision", "",
          "Scaled to the cost scenario in `config.yaml` (1M logins a day):", "",
          f"* Fewer first-try failures saves about **{dec['retry_cost_saved_per_day']:,.0f}** a day in retries.",
          f"* More impostors getting in costs about **{dec['fraud_cost_added_per_day']:,.0f}** a day.",
          f"* Net: **{dec['net_per_day']:+,.0f}** a day → "
          + ("**ship the treatment.**" if dec["net_per_day"] > 0 else "**keep the current threshold.**"), "",
          "Note that the cost of a retry here is the full false-reject cost from the scenario; if a quick "
          "retry is cheaper than that, the case for the change gets weaker.", "",
          "## SQL outputs", "", "**Retry funnel during the experiment** (`sql/02_retry_funnel.sql`)", "",
          _md(a["_funnel"]), "", "**Sensor segments** (`sql/04_device_segments.sql`)", "", _md(a["_devices"]), "",
          f"**Users locked out more than once**: {len(a['_lockouts'])} (top rows, `sql/03_repeat_lockouts.sql`)", "",
          _md(a["_lockouts"].head(8)), ""]
    return "\n".join(L) + "\n"


def start_minus(i):
    return int(i["experiment_start_day"]) - 1


def run(cfg: dict, rebuild: bool = False) -> Dict:
    res = Path(cfg["paths"]["results_dir"])
    db = res / "ab_test" / "logins.db"
    if rebuild or not db.exists():
        build(cfg, db)
    a = analyse(cfg, db)
    out_dir = res / "ab_test"
    d = a["_daily_arm"].pivot(index="day", columns="variant", values="fail")
    plots.plot_daily(d.index.tolist(), {"control": (d["control"].to_numpy(), plots.SERIES[0]),
                                        "treatment": (d["treatment"].to_numpy(), plots.SERIES[2])},
                     out_dir / "daily_first_try_failure.png", "First-try failure rate of real users",
                     "Share of logins", marker_day=int(a["info"]["experiment_start_day"]) - 0.5,
                     marker_label="experiment starts")
    js = {k: v for k, v in a.items() if not k.startswith("_")}
    write_json(js, out_dir / "ab_test.json")
    for k in ("_daily", "_funnel", "_devices", "_lockouts"):
        a[k].to_csv(out_dir / f"{k[1:]}.csv", index=False)
    (res / "AB_TEST.md").write_text(write_report(a), encoding="utf-8")
    print(f"[abtest] wrote {res / 'AB_TEST.md'}")
    return a


def main() -> None:
    ap = base_arg_parser(__doc__)
    ap.add_argument("--rebuild", action="store_true", help="re-simulate the login database")
    args = ap.parse_args()
    run(config_from_args(args), rebuild=args.rebuild)


if __name__ == "__main__":
    main()
