"""Turning error rates into a deployment decision.

A bank or office doesn't care about EER. It cares about how many fraudsters
get in and how many real customers get annoyed per day, and what that costs.
This module picks the decision threshold that minimises the expected cost.

Every number in ``Scenario`` is an assumption you can change in config.yaml
(section ``cost``). The defaults describe a bank-style login service.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np

from .stats import error_curves, fast_eer


@dataclass
class Scenario:
    daily_attempts: int = 1_000_000      # verification attempts per day
    impostor_share: float = 0.001        # fraction of attempts that are impostors
    cost_false_accept: float = 1000.0    # cost of letting one impostor in (fraud)
    cost_false_reject: float = 2.0       # cost of rejecting a real user (retry, support call)

    @property
    def impostors_per_day(self) -> float:
        return self.daily_attempts * self.impostor_share

    @property
    def genuine_per_day(self) -> float:
        return self.daily_attempts * (1 - self.impostor_share)


def daily_outcomes(far: float, frr: float, sc: Scenario) -> Dict[str, float]:
    fa = far * sc.impostors_per_day
    fr = frr * sc.genuine_per_day
    return {"far": far, "frr": frr, "false_accepts_per_day": fa, "false_rejects_per_day": fr,
            "cost_per_day": fa * sc.cost_false_accept + fr * sc.cost_false_reject}


def cost_curve(g: np.ndarray, i: np.ndarray, sc: Scenario):
    """Expected daily cost at every distinct threshold."""
    thr, far, frr = error_curves(g, i)
    cost = (far * sc.impostors_per_day * sc.cost_false_accept
            + frr * sc.genuine_per_day * sc.cost_false_reject)
    return thr, far, frr, cost


def operating_points(g: np.ndarray, i: np.ndarray, sc: Scenario) -> List[Dict]:
    """A few candidate thresholds and what each one means per day."""
    thr, far, frr, cost = cost_curve(g, i, sc)
    rows = []

    def add(name, k):
        rows.append({"operating_point": name, "threshold": float(thr[k]),
                     **daily_outcomes(float(far[k]), float(frr[k]), sc)})

    eer = fast_eer(g, i)
    add("EER", int(np.argmin(np.abs(far - frr))))
    for target in (1e-3, 1e-4):
        ok = np.nonzero(far <= target)[0]
        if len(ok):
            add(f"FAR <= {target:g}", int(ok[-1]))    # loosest threshold that meets the target
    add("minimum cost", int(np.argmin(cost)))
    rows[0]["eer"] = eer
    return rows


def scenario_dict(sc: Scenario) -> Dict:
    return {**asdict(sc), "impostors_per_day": sc.impostors_per_day,
            "genuine_per_day": sc.genuine_per_day}
