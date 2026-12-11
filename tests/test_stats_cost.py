"""Bootstrap statistics and the cost model."""
import numpy as np
import pytest

from src import cost, stats
from src.metrics import eer


def _scores(n_g=400, n_i=4000, gap=2.0, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(gap, 1.0, n_g), rng.normal(0.0, 1.0, n_i)


def test_fast_eer_matches_reference():
    for seed in range(3):
        g, i = _scores(seed=seed)
        assert stats.fast_eer(g, i) == pytest.approx(eer(g, i)[0], abs=2e-3)


def test_perfect_separation():
    g, i = np.array([0.9, 0.95, 1.0]), np.array([0.1, 0.2, 0.3])
    assert stats.fast_eer(g, i) == 0.0
    assert stats.frr_at_far(g, i, 1e-3) == 0.0


def test_decidability_known_value():
    # two unit-variance normals 2 apart -> d' close to 2
    g, i = _scores(20000, 20000, gap=2.0)
    assert stats.decidability(g, i) == pytest.approx(2.0, abs=0.05)


def test_weighted_scoreset_equals_plain_with_unit_weights():
    g, i = _scores()
    s = stats.ScoreSet(g, i)
    assert s.eer() == pytest.approx(stats.fast_eer(g, i))
    assert s.eer(np.ones(len(g)), np.ones(len(i))) == pytest.approx(s.eer())
    assert s.dprime() == pytest.approx(stats.decidability(g, i))


def test_weights_are_a_resample():
    g, i = _scores(50, 50)
    s = stats.ScoreSet(g, i)
    rng = np.random.default_rng(1)
    idx_g, idx_i = rng.integers(0, 50, 50), rng.integers(0, 50, 50)
    wg, wi = np.bincount(idx_g, minlength=50), np.bincount(idx_i, minlength=50)
    assert s.dprime(wg, wi) == pytest.approx(stats.decidability(g[idx_g], i[idx_i]))
    assert s.eer(wg, wi) == pytest.approx(stats.fast_eer(g[idx_g], i[idx_i]), abs=1e-9)


def test_bootstrap_interval_contains_estimate():
    g, i = _scores()
    iv = stats.bootstrap("dprime", g, i, n_boot=200, seed=0)
    assert iv.low <= iv.value <= iv.high
    assert iv.high - iv.low < 0.5


def test_clustered_bootstrap_is_wider_for_correlated_data():
    # every identity repeated 10 times: resampling single rows underestimates the spread
    rng = np.random.default_rng(0)
    base_g, base_i = rng.normal(2, 1, 40), rng.normal(0, 1, 400)
    g, i = np.repeat(base_g, 10), np.repeat(base_i, 10)
    gc, ic = np.repeat(np.arange(40), 10), np.repeat(np.arange(400), 10)
    flat = stats.bootstrap("dprime", g, i, n_boot=300, seed=0)
    clus = stats.bootstrap("dprime", g, i, n_boot=300, seed=0, g_clusters=gc, i_clusters=ic)
    assert (clus.high - clus.low) > 1.5 * (flat.high - flat.low)


def test_paired_bootstrap_detects_a_real_difference_only():
    g, i = _scores(seed=0)
    better = (g + 1.0, i)                        # same comparisons, shifted genuine scores
    r = stats.paired_bootstrap("dprime", better, (g, i), n_boot=300, seed=0)
    assert r.diff.value > 0 and r.diff.low > 0 and r.p_value < 0.01
    same = stats.paired_bootstrap("dprime", (g, i), (g, i), n_boot=300, seed=0)
    assert same.diff.value == 0 and same.p_value > 0.5


def test_rule_of_three():
    assert stats.rule_of_three(300) == pytest.approx(0.01)


def test_cost_model_and_operating_points():
    sc = cost.Scenario(daily_attempts=1_000_000, impostor_share=0.001,
                       cost_false_accept=1000, cost_false_reject=2)
    out = cost.daily_outcomes(far=0.01, frr=0.001, sc=sc)
    assert out["false_accepts_per_day"] == pytest.approx(10)
    assert out["false_rejects_per_day"] == pytest.approx(999)
    assert out["cost_per_day"] == pytest.approx(10 * 1000 + 999 * 2)

    g, i = _scores()
    thr, far, frr, c = cost.cost_curve(g, i, sc)
    assert np.all(np.diff(thr) < 0)                      # thresholds go from strict to loose
    assert np.all(np.diff(far) >= 0) and np.all(np.diff(frr) <= 1e-12)
    pts = {p["operating_point"]: p for p in cost.operating_points(g, i, sc)}
    assert pts["minimum cost"]["cost_per_day"] == pytest.approx(c.min())
    assert all(p["cost_per_day"] >= pts["minimum cost"]["cost_per_day"] - 1e-6 for p in pts.values())
    # the dearer a false accept, the stricter the cheapest threshold
    best = [cost.operating_points(g, i, cost.Scenario(cost_false_accept=c))[-1]["threshold"]
            for c in (10, 1000, 100000)]
    assert best[0] <= best[1] <= best[2]
