"""Statistics for verification results: error rates, bootstrap confidence
intervals and paired comparisons between two systems.

Scores: genuine ``g`` and impostor ``i`` (higher = more similar; accept when
score >= threshold). When two systems were scored on the *same* comparison
pairs, their arrays line up item by item and a paired test can be used.

Bootstrap trick: instead of re-sorting 200k scores for every resample, the
scores are sorted once and every resample is expressed as integer weights
(how many times each comparison was drawn). Error curves then become weighted
cumulative sums, which is fast enough for thousands of resamples.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np


# --------------------------------------------------------------------------- #
# Sorted score set with weighted error curves
# --------------------------------------------------------------------------- #
class ScoreSet:
    def __init__(self, g: np.ndarray, i: np.ndarray):
        self.g = np.asarray(g, dtype=np.float64)
        self.i = np.asarray(i, dtype=np.float64)
        s = np.concatenate([self.g, self.i])
        self.is_g = np.concatenate([np.ones(len(self.g), bool), np.zeros(len(self.i), bool)])
        self.order = np.argsort(-s, kind="mergesort")
        self.sorted = s[self.order]
        self.sorted_is_g = self.is_g[self.order]
        # last index of each group of tied scores
        self.last = np.r_[self.sorted[1:] != self.sorted[:-1], True]

    def curves(self, wg: Optional[np.ndarray] = None, wi: Optional[np.ndarray] = None):
        """(thresholds, FAR, FRR) for the given per-item weights (default: all 1)."""
        wg = np.ones(len(self.g)) if wg is None else wg
        wi = np.ones(len(self.i)) if wi is None else wi
        w = np.concatenate([wg, wi])[self.order]
        tp = np.cumsum(np.where(self.sorted_is_g, w, 0.0))
        fp = np.cumsum(np.where(self.sorted_is_g, 0.0, w))
        far = fp[self.last] / max(wi.sum(), 1e-12)
        frr = 1.0 - tp[self.last] / max(wg.sum(), 1e-12)
        return self.sorted[self.last], far, frr

    def eer(self, wg=None, wi=None) -> float:
        _, far, frr = self.curves(wg, wi)
        return _eer_from_curves(far, frr)

    def frr_at_far(self, far_target: float, wg=None, wi=None) -> float:
        _, far, frr = self.curves(wg, wi)
        ok = far <= far_target
        return float(frr[ok].min()) if ok.any() else 1.0

    def dprime(self, wg=None, wi=None) -> float:
        return _weighted_dprime(self.g, self.i, wg, wi)


def _eer_from_curves(far: np.ndarray, frr: np.ndarray) -> float:
    d = far - frr                                 # grows as the threshold drops
    k = int(np.searchsorted(d, 0.0))
    if k == 0:
        return float((far[0] + frr[0]) / 2)
    if k >= len(d):
        return float((far[-1] + frr[-1]) / 2)
    w = -d[k - 1] / (d[k] - d[k - 1])
    return float(far[k - 1] + w * (far[k] - far[k - 1]))


def _weighted_dprime(g, i, wg=None, wi=None) -> float:
    def mv(x, w):
        if w is None:
            return x.mean(), x.var()
        m = np.average(x, weights=w)
        return m, np.average((x - m) ** 2, weights=w)
    mg, vg = mv(g, wg)
    mi, vi = mv(i, wi)
    return float(abs(mg - mi) / np.sqrt((vg + vi) / 2 + 1e-12))


# --------------------------------------------------------------------------- #
# Plain (non-bootstrap) helpers
# --------------------------------------------------------------------------- #
def error_curves(g: np.ndarray, i: np.ndarray):
    """(thresholds descending, FAR, FRR) at every distinct threshold."""
    return ScoreSet(g, i).curves()


def fast_eer(g: np.ndarray, i: np.ndarray) -> float:
    return ScoreSet(g, i).eer()


def frr_at_far(g: np.ndarray, i: np.ndarray, far_target: float) -> float:
    return ScoreSet(g, i).frr_at_far(far_target)


def decidability(g: np.ndarray, i: np.ndarray) -> float:
    """Daugman's decidability index d' = |mean_g - mean_i| / sqrt((var_g + var_i) / 2).

    Unlike EER it keeps telling systems apart when both make almost no errors:
    a larger d' means the genuine and impostor score clouds are further apart.
    """
    return _weighted_dprime(np.asarray(g, float), np.asarray(i, float))


def rule_of_three(n: int) -> float:
    """95% upper bound on an error rate when 0 errors were seen in n trials."""
    return 3.0 / n if n > 0 else 1.0


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
STATS: Dict[str, Callable] = {
    "eer": lambda ss, wg, wi: ss.eer(wg, wi),
    "dprime": lambda ss, wg, wi: ss.dprime(wg, wi),
    "frr@far=1e-3": lambda ss, wg, wi: ss.frr_at_far(1e-3, wg, wi),
    "frr@far=1e-4": lambda ss, wg, wi: ss.frr_at_far(1e-4, wg, wi),
}


@dataclass
class Interval:
    value: float
    low: float
    high: float

    def fmt(self, pct: bool = True, digits: int = 3) -> str:
        f = (lambda x: f"{100 * x:.{digits}f}%") if pct else (lambda x: f"{x:.{digits}f}")
        return f"{f(self.value)} [{f(self.low)}, {f(self.high)}]"

    def as_dict(self) -> Dict[str, float]:
        return {"value": self.value, "low": self.low, "high": self.high}


class _Weights:
    """Draws bootstrap weights, per item or per cluster (e.g. per finger)."""

    def __init__(self, n: int, clusters: Optional[np.ndarray] = None):
        self.n = n
        self.inv = None
        if clusters is not None:
            _, self.inv = np.unique(np.asarray(clusters), return_inverse=True)
            self.k = int(self.inv.max()) + 1

    def draw(self, rng) -> np.ndarray:
        if self.inv is None:
            return np.bincount(rng.integers(0, self.n, self.n), minlength=self.n).astype(float)
        counts = np.bincount(rng.integers(0, self.k, self.k), minlength=self.k)
        return counts[self.inv].astype(float)


def bootstrap(stat: str, g: np.ndarray, i: np.ndarray, n_boot: int = 1000, seed: int = 0,
              g_clusters: Optional[np.ndarray] = None, i_clusters: Optional[np.ndarray] = None,
              level: float = 0.95) -> Interval:
    """Percentile bootstrap CI for one statistic (a key of ``STATS``).

    Genuine and impostor comparisons are resampled separately. With cluster
    ids (e.g. the finger each comparison belongs to) whole fingers are
    resampled, which is more honest because scores of one finger are correlated.
    """
    fn, ss = STATS[stat], ScoreSet(g, i)
    rng = np.random.default_rng(seed)
    wg, wi = _Weights(len(g), g_clusters), _Weights(len(i), i_clusters)
    vals = np.array([fn(ss, wg.draw(rng), wi.draw(rng)) for _ in range(n_boot)])
    a = (1 - level) / 2
    return Interval(fn(ss, None, None), float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a)))


@dataclass
class PairedResult:
    diff: Interval          # stat(A) - stat(B)
    p_value: float          # two-sided bootstrap p-value for "no difference"

    def as_dict(self) -> Dict[str, float]:
        return {**{f"diff_{k}": v for k, v in self.diff.as_dict().items()}, "p_value": self.p_value}


def paired_bootstrap(stat: str, a, b, n_boot: int = 1000, seed: int = 0,
                     g_clusters: Optional[np.ndarray] = None,
                     i_clusters: Optional[np.ndarray] = None, level: float = 0.95) -> PairedResult:
    """Compare systems A and B that were scored on the SAME pairs.

    ``a`` and ``b`` are (genuine, impostor) tuples whose arrays line up. Each
    resample applies the same weights to both systems, so only the difference
    between the systems on identical comparisons is measured.
    """
    (ga, ia), (gb, ib) = a, b
    assert len(ga) == len(gb) and len(ia) == len(ib), "systems must share the same pairs"
    fn = STATS[stat]
    sa, sb = ScoreSet(ga, ia), ScoreSet(gb, ib)
    rng = np.random.default_rng(seed)
    wg, wi = _Weights(len(ga), g_clusters), _Weights(len(ia), i_clusters)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        w1, w2 = wg.draw(rng), wi.draw(rng)
        diffs[k] = fn(sa, w1, w2) - fn(sb, w1, w2)
    point = fn(sa, None, None) - fn(sb, None, None)
    q = (1 - level) / 2
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return PairedResult(Interval(point, float(np.quantile(diffs, q)), float(np.quantile(diffs, 1 - q))),
                        float(min(1.0, max(p, 1.0 / n_boot))))
