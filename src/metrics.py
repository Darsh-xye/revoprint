"""Verification metrics: ROC, EER, TAR@FAR and the unlinkability measure D_sys."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import roc_curve


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64).ravel()


def roc(genuine, impostor) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (FAR, TAR, thresholds). Higher score = more similar."""
    g, i = _np(genuine), _np(impostor)
    y = np.r_[np.ones_like(g), np.zeros_like(i)]
    far, tar, thr = roc_curve(y, np.r_[g, i])
    return far, tar, thr


def eer(genuine, impostor) -> Tuple[float, float]:
    """Equal Error Rate and the threshold where FAR == FRR."""
    far, tar, thr = roc(genuine, impostor)
    frr = 1 - tar
    idx = int(np.nanargmin(np.abs(far - frr)))
    # linear interpolation between the two closest ROC points
    j = min(idx + 1, len(far) - 1)
    d0, d1 = far[idx] - frr[idx], far[j] - frr[j]
    if j != idx and d0 * d1 < 0:
        w = d0 / (d0 - d1)
        e = far[idx] + w * (far[j] - far[idx])
        t = thr[idx] + w * (thr[j] - thr[idx])
    else:
        e, t = (far[idx] + frr[idx]) / 2, thr[idx]
    t = float(np.clip(t, -1e6, 1e6))  # sklearn's first threshold is +inf
    return float(e), t


def tar_at_far(genuine, impostor, far_target: float = 1e-3) -> float:
    far, tar, _ = roc(genuine, impostor)
    ok = far <= far_target
    return float(tar[ok].max()) if ok.any() else 0.0


def summarize(genuine, impostor) -> Dict[str, float]:
    g, i = _np(genuine), _np(impostor)
    e, t = eer(g, i)
    return {"eer": e, "threshold": t, "tar@far=1e-2": tar_at_far(g, i, 1e-2),
            "tar@far=1e-3": tar_at_far(g, i, 1e-3), "genuine_mean": float(g.mean()),
            "impostor_mean": float(i.mean()), "n_genuine": int(g.size), "n_impostor": int(i.size)}


def d_sys(mated, non_mated, bins: int | None = None, omega: float = 1.0) -> float:
    """Global unlinkability score D_sys in [0, 1] (Gomez-Barrero et al., 2017).

    ``mated``: scores between templates of the SAME finger made with different
    keys; ``non_mated``: different fingers, different keys. 0 = fully
    unlinkable, 1 = fully linkable.
    """
    m, n = _np(mated), _np(non_mated)
    if bins is None:  # adaptive: fewer bins for few samples (less estimator bias)
        bins = int(np.clip(np.sqrt(m.size), 10, 100))
    lo, hi = min(m.min(), n.min()), max(m.max(), n.max())
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    pm, _ = np.histogram(m, edges)
    pn, _ = np.histogram(n, edges)
    pm = pm / pm.sum()
    pn = pn / pn.sum()
    d_local = np.zeros_like(pm)
    only_mated = (pn == 0) & (pm > 0)          # infinite likelihood ratio
    d_local[only_mated] = 1.0
    ok = pn > 0
    lr = omega * pm[ok] / pn[ok]
    d_local[ok] = np.where(lr > 1, 2 * (lr / (1 + lr)) - 1, 0.0)
    return float(np.clip((d_local * pm).sum(), 0.0, 1.0))


def d_sys_floor(mated, non_mated, seed: int = 0) -> float:
    """D_sys after randomly shuffling the mated / non-mated labels.

    Both groups then come from the SAME distribution, so this is the value
    the histogram estimator reports for a perfectly unlinkable system with
    this many samples (its small-sample bias). Compare D_sys against it.
    """
    m, n = _np(mated), _np(non_mated)
    allv = np.random.default_rng(seed).permutation(np.r_[m, n])
    return d_sys(allv[:m.size], allv[m.size:])
