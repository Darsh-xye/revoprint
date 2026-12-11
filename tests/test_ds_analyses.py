"""Fairness, calibration, login simulation and A/B test helpers."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src import abtest, calibration, fairness, login_sim


def test_holm_matches_hand_computation():
    # p = [0.01, 0.04, 0.03] -> sorted 0.01*3, 0.03*2, 0.04*1 with monotonicity
    assert fairness.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert fairness.holm([0.5]) == [0.5]


def test_group_stats_from_weights():
    # two people; unit weights give plain pooled rates
    s = {"g_n": np.array([2., 2.]), "g_err": np.array([1., 0.]), "g_s1": np.array([1.6, 1.8]),
         "g_s2": np.array([1.3, 1.62]), "i_n": np.array([4., 4.]), "i_err": np.array([0., 1.]),
         "i_s1": np.array([0.4, 0.4]), "i_s2": np.array([0.1, 0.1])}
    out = fairness.stats_from_sums(s, np.ones((1, 2)))
    assert out["frr"][0] == pytest.approx(0.25) and out["far"][0] == pytest.approx(0.125)
    # doubling one person's weight counts them twice
    out2 = fairness.stats_from_sums(s, np.array([[2., 0.]]))
    assert out2["frr"][0] == pytest.approx(0.5)


def test_cllr_reference_values():
    y = np.array([1, 1, 0, 0])
    assert calibration.cllr(np.zeros(4), y) == pytest.approx(1.0)          # LR = 1: no information
    assert calibration.cllr(np.array([6, 6, -6, -6.]), y) < 1e-5            # confident and right
    assert calibration.cllr(np.array([-2, -2, 2, 2.]), y) > 1               # confident and wrong


def test_calibrators_beat_reading_scores_as_probabilities():
    rng = np.random.default_rng(0)
    g, i = rng.normal(0.8, 0.1, 500), rng.normal(0.1, 0.15, 5000)
    s, y = calibration.flatten(g, i)
    groups = np.arange(len(s)) % 50
    oof = calibration.cross_validate(s, y, groups, 5, 0)
    prior = y.mean()
    naive = calibration.scores_metrics(oof["Naive"], y, prior)
    for m in ("Platt", "Isotonic"):
        assert calibration.scores_metrics(oof[m], y, prior)["cllr"] < naive["cllr"]
    assert calibration.cllr_min(s, y) <= calibration.scores_metrics(oof["Isotonic"], y, prior)["cllr"] + 1e-9


def test_power_formulas_are_inverse():
    n = abtest.required_n(sigma=0.06, delta=0.005, alpha=0.05, power=0.8)
    assert abtest.mde(0.06, n, 0.05, 0.8) == pytest.approx(0.005)


def test_cuped_keeps_the_mean_and_cuts_variance():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 5000)
    y = 0.8 * x + rng.normal(0, 0.5, 5000)
    yc = abtest.cuped(y, x)
    assert yc.mean() == pytest.approx(y.mean())
    assert yc.var() < 0.5 * y.var()


def test_welch_finds_real_effect_only():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, 2000)
    assert abtest.welch(a, rng.normal(0.3, 1, 2000))["p_value"] < 0.001
    r = abtest.welch(a, a[::-1].copy())            # same data: zero effect, CI around 0
    assert r["diff"] == pytest.approx(0) and r["low"] < 0 < r["high"] and r["p_value"] > 0.99


def test_sampler_draws_from_the_right_identity():
    scores = np.array([0.1, 0.2, 0.9, 0.95, 0.5])
    ident = np.array([0, 0, 1, 1, 2])
    smp = login_sim.Sampler(scores, ident, 3)
    d = smp.draw(np.array([1, 1, 0, 2]), np.random.default_rng(0), k=50)
    assert set(np.unique(d[0])) <= {0.9, 0.95} and set(np.unique(d[2])) <= {0.1, 0.2}
    assert np.all(d[3] == 0.5)


def _fake_run(n_ids=30, per=8, seed=0):
    rng = np.random.default_rng(seed)
    g_id = np.repeat(np.arange(n_ids), per)
    i_id = rng.integers(0, n_ids, n_ids * per * 5)
    pairs = {"genuine": np.r_[np.ones(len(g_id), bool), np.zeros(len(i_id), bool)],
             "probe_identity": np.r_[g_id, (i_id + 1) % n_ids], "enroll_identity": np.r_[g_id, i_id]}
    g = np.clip(rng.normal(0.85, 0.08, len(g_id)), -1, 1)
    i = np.clip(rng.normal(0.05, 0.15, len(i_id)), -1, 1)
    return (g, i), pairs


def test_simulated_log_is_consistent(tmp_path):
    scores, pairs = _fake_run()
    p = {**login_sim.DEFAULTS, "users": 200, "days": 8, "experiment_start_day": 5,
         "worn_sensor_share": 0.3}
    sim = login_sim.simulate(scores, pairs, None, (0.8, 0.7), p)
    db = login_sim.write_db(sim, {"experiment_start_day": "5", "max_attempts": "3"}, tmp_path / "l.db")
    con = sqlite3.connect(db)
    a = pd.read_sql("SELECT * FROM attempts JOIN users USING (user_id)", con)
    assert a.attempt_no.max() <= 3
    # a session stops at the first accepted attempt
    per = a.groupby("session_id").agg(n=("attempt_no", "max"), acc=("accepted", "sum"),
                                      last=("accepted", "last"))
    assert (per.acc <= 1).all() and ((per.acc == 0) | (per["last"] == 1)).all()
    # thresholds: everyone on control before the experiment, by arm after it
    assert (a.loc[a.day < 5, "threshold"] == 0.8).all()
    exp = a[a.day >= 5]
    assert (exp.loc[exp.variant == "treatment", "threshold"] == 0.7).all()
    assert (exp.loc[exp.variant == "control", "threshold"] == 0.8).all()
    assert (a.accepted == (a.score >= a.threshold)).all()


def test_every_sql_file_runs(tmp_path):
    scores, pairs = _fake_run()
    p = {**login_sim.DEFAULTS, "users": 150, "days": 6, "experiment_start_day": 4}
    sim = login_sim.simulate(scores, pairs, None, (0.8, 0.7), p)
    con = sqlite3.connect(login_sim.write_db(sim, {"experiment_start_day": "4"}, tmp_path / "l.db"))
    for f in sorted(abtest.SQL_DIR.glob("*.sql")):
        df = pd.read_sql(f.read_text(), con)
        assert df.columns.size > 0, f.name
