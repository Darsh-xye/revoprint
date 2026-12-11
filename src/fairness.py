"""Fairness audit: does the system work equally well for everyone?

For each group (gender, hand, finger) it measures, at the ONE threshold the
deployed system uses for everybody:

* FRR: how often real users in the group are rejected
* FAR: how often impostors get into accounts of people in the group
* d′:  how well genuine and impostor scores are separated for the group

Confidence intervals and tests come from a bootstrap over *people*: all
fingers of a person are correlated (same skin, same ridge spacing), so a
person is the independent unit, not a finger or a comparison. Every resample
draws people with replacement and recomputes every group's numbers on the same
draw, which handles both paired comparisons (hands and fingers: same people in
both groups) and unpaired ones (gender: different people).

Many groups x metrics means many tests, so p-values are Holm-adjusted.

Usage:
    python -m src.fairness --results-dir results
Writes results/fairness/FAIRNESS.md, fairness.json and plots.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import plots
from .analyze import SCHEMES, load_meta, load_scores, robust_files
from .cost import Scenario, operating_points
from .utils import Timer, base_arg_parser, config_from_args, write_json

ATTRIBUTES = {"gender": "Gender", "hand": "Hand", "finger": "Finger"}
METRICS = ("frr", "far", "dprime")
MIN_ERRORS = 10     # FRR gaps are only tested when there are at least this many rejections


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def identity_table(images: pd.DataFrame) -> pd.DataFrame:
    """One row per enrolled finger with its owner's attributes."""
    ids = images[images["enrolled"] == 1].drop_duplicates("identity_id").copy()
    ids["gender"] = ids["file"].str.split("__").str[1].str[0].map({"M": "male", "F": "female"})
    return ids.set_index("identity_id").sort_index()


class GroupAggregates:
    """Per-person sums for one system/condition, split by attribute level.

    For each level L and person p it keeps counts and score sums, so any
    bootstrap draw of people (a weight per person) gives every statistic with
    one matrix product.
    """

    def __init__(self, g: np.ndarray, i: np.ndarray, pairs: Dict, ids: pd.DataFrame,
                 threshold: float):
        gm = pairs["genuine"].astype(bool)
        g_id, i_id = pairs["probe_identity"][gm], pairs["enroll_identity"][~gm]
        subjects = np.sort(ids["subject"].unique())
        self.subjects = subjects
        s_index = {s: k for k, s in enumerate(subjects)}
        subj_of_id = ids["subject"].map(s_index)
        self.g_subj = subj_of_id.loc[g_id].to_numpy()
        self.i_subj = subj_of_id.loc[i_id].to_numpy()       # victim's person
        self.g_id, self.i_id = g_id, i_id
        self.g, self.i, self.thr, self.ids = g, i, threshold, ids
        self.n_subj = len(subjects)

    def level_sums(self, attr: str, level) -> Dict[str, np.ndarray]:
        """Per-person sums restricted to identities whose ``attr`` == level."""
        lv = self.ids[attr]
        gsel = (lv.loc[self.g_id] == level).to_numpy()
        isel = (lv.loc[self.i_id] == level).to_numpy()
        n = self.n_subj

        def bc(idx, w):
            return np.bincount(idx, weights=w, minlength=n)

        g, i = self.g[gsel], self.i[isel]
        gs, is_ = self.g_subj[gsel], self.i_subj[isel]
        return {"g_n": bc(gs, None), "g_err": bc(gs, (g < self.thr).astype(float)),
                "g_s1": bc(gs, g), "g_s2": bc(gs, g * g),
                "i_n": bc(is_, None), "i_err": bc(is_, (i >= self.thr).astype(float)),
                "i_s1": bc(is_, i), "i_s2": bc(is_, i * i)}


def stats_from_sums(s: Dict[str, np.ndarray], W: np.ndarray) -> Dict[str, np.ndarray]:
    """FRR, FAR and d′ for every row of the weight matrix ``W`` (draws x people)."""
    t = {k: W @ v for k, v in s.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        frr = t["g_err"] / t["g_n"]
        far = t["i_err"] / t["i_n"]
        mg, mi = t["g_s1"] / t["g_n"], t["i_s1"] / t["i_n"]
        vg = np.maximum(t["g_s2"] / t["g_n"] - mg ** 2, 0)
        vi = np.maximum(t["i_s2"] / t["i_n"] - mi ** 2, 0)
        dp = np.abs(mg - mi) / np.sqrt((vg + vi) / 2)
    return {"frr": frr, "far": far, "dprime": dp}


def holm(pvals: List[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[k]))
        adj[k] = running
    return adj.tolist()


def _p_two_sided(d: np.ndarray, n_boot: int) -> float:
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan")
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(min(1.0, max(p, 1.0 / n_boot)))


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #
def comparisons_for(attr: str, levels: List) -> List[Tuple[str, object, object]]:
    """Which groups to compare: the two levels of a binary attribute, else each level vs the rest."""
    if len(levels) < 2:
        return []
    if len(levels) == 2:
        return [(f"{levels[0]} vs {levels[1]}", levels[0], levels[1])]
    return [(f"{lv} vs other fingers", lv, ("not", lv)) for lv in levels]


def audit_condition(scores: Dict[str, Tuple], pairs: Dict, ids: pd.DataFrame,
                    thresholds: Dict[str, float], n_boot: int, seed: int) -> Dict:
    rng = np.random.default_rng(seed)
    aggs = {k: GroupAggregates(*scores[k], pairs, ids, thresholds[k]) for k, _, _ in SCHEMES}
    n_subj = aggs["neural_stolen"].n_subj
    W = rng.multinomial(n_subj, np.full(n_subj, 1.0 / n_subj), size=n_boot).astype(float)
    W0 = np.ones((1, n_subj))
    out = {"groups": [], "tests": []}
    for attr, title in ATTRIBUTES.items():
        levels = sorted(ids[attr].dropna().unique().tolist())
        sums = {}
        for k, _, _ in SCHEMES:
            for lv in levels:
                sums[(k, lv)] = aggs[k].level_sums(attr, lv)
            # complement sums for "vs the rest" comparisons
            for lv in levels:
                sums[(k, ("not", lv))] = {f: sum((sums[(k, o)][f] for o in levels if o != lv),
                                              np.zeros(n_subj)) for f in sums[(k, lv)]}
        boot = {key: stats_from_sums(s, W) for key, s in sums.items() if key[0] == "neural_stolen"}
        for lv in levels:
            row = {"attribute": attr, "group": str(lv),
                   "people": int((ids[ids[attr] == lv]["subject"]).nunique()),
                   "fingers": int((ids[attr] == lv).sum()),
                   "genuine_attempts": int(sums[("neural_stolen", lv)]["g_n"].sum())}
            for k, label, _ in SCHEMES:
                point = stats_from_sums(sums[(k, lv)], W0)
                row[k] = {m: float(point[m][0]) for m in METRICS}
            b = boot[("neural_stolen", lv)]
            for m in METRICS:
                lo, hi = np.nanpercentile(b[m], [2.5, 97.5])
                row["neural_stolen"][f"{m}_low"], row["neural_stolen"][f"{m}_high"] = float(lo), float(hi)
            out["groups"].append(row)
        for name, a, b_ in comparisons_for(attr, levels):
            for m in ("frr", "dprime"):
                if m == "frr":     # too few rejections to test anything
                    errs = sums[("neural_stolen", a)]["g_err"].sum() + sums[("neural_stolen", b_)]["g_err"].sum()
                    if errs < MIN_ERRORS:
                        continue
                pa = stats_from_sums(sums[("neural_stolen", a)], W0)[m][0]
                pb = stats_from_sums(sums[("neural_stolen", b_)], W0)[m][0]
                d = boot[("neural_stolen", a)][m] - boot[("neural_stolen", b_)][m]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                out["tests"].append({"attribute": attr, "comparison": name, "metric": m,
                                     "difference": float(pa - pb), "low": float(lo), "high": float(hi),
                                     "p_value": _p_two_sided(d, n_boot)})
    adj = holm([t["p_value"] for t in out["tests"]])
    for t, a in zip(out["tests"], adj):
        t["p_holm"] = a
    return out


def deployed_thresholds(scores: Dict[str, Tuple], sc: Scenario) -> Dict[str, float]:
    """Each system's cost-optimal threshold on clean probes (what would be deployed)."""
    return {k: next(r["threshold"] for r in operating_points(*scores[k], sc)
                    if r["operating_point"] == "minimum cost") for k, _, _ in SCHEMES}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _pct(x, d=2):
    return "–" if x != x else f"{100 * x:.{d}f}%"


def _p(p, n_boot):
    return f"< {1 / n_boot:.3f}" if p <= 1 / n_boot + 1e-12 else f"{p:.3f}"


def write_report(res: Path, out: Dict, n_boot: int) -> str:
    L = ["# Fairness audit", "",
         "Does the system reject some groups of people more often, or make some accounts easier "
         "to break into? Every group is measured at the **same threshold** (the cost-optimal one "
         "from the clean test, i.e. what would be deployed), because that's what users experience.", "",
         f"95% intervals come from {n_boot:,} bootstrap resamples of **people** (all fingers of a "
         "person are correlated, so a person is the independent unit). Tests use the same "
         "resamples; p-values are Holm-adjusted because there are many tests. RevoPrint numbers are "
         "in the stolen-key setting.", "",
         "Groups come from the SOCOFing file names (gender, hand, finger). Age and ethnicity aren't "
         "recorded, so they can't be checked.", ""]
    for cond, title in (("clean", "Clean probes"), ("partial_0.5", "Half of the print missing")):
        if cond not in out["conditions"]:
            continue
        c = out["conditions"][cond]
        L += [f"## {title}", "",
              "| Group | People | Fingers | RevoPrint FRR | RevoPrint FAR | RevoPrint d′ | Raw CNN d′ | BioHashing d′ |",
              "|---|---|---|---|---|---|---|---|"]
        for r in c["groups"]:
            n = r["neural_stolen"]
            L.append(f"| {ATTRIBUTES[r['attribute']]}: {r['group']} | {r['people']} | {r['fingers']} | "
                     f"{_pct(n['frr'])} ({_pct(n['frr_low'])} – {_pct(n['frr_high'])}) | "
                     f"{_pct(n['far'], 3)} | "
                     f"{n['dprime']:.2f} ({n['dprime_low']:.2f} – {n['dprime_high']:.2f}) | "
                     f"{r['raw']['dprime']:.2f} | {r['biohash_stolen']['dprime']:.2f} |")
        L += ["", f"![d′ by group](fairness/dprime_{cond}.png)", "",
              "**Are the gaps real?** (RevoPrint)", "",
              "| Comparison | Metric | Difference | 95% CI | p | p (Holm) |", "|---|---|---|---|---|---|"]
        for t in c["tests"]:
            fmt = (lambda x: _pct(x)) if t["metric"] == "frr" else (lambda x: f"{x:+.2f}")
            sig = " **✱**" if t["p_holm"] < 0.05 else ""
            L.append(f"| {t['comparison']} | {'FRR' if t['metric'] == 'frr' else 'd′'} | "
                     f"{fmt(t['difference'])} | {fmt(t['low'])} – {fmt(t['high'])} | "
                     f"{_p(t['p_value'], n_boot)} | {_p(t['p_holm'], n_boot)}{sig} |")
        L += ["", "✱ significant after Holm correction (p < 0.05).", ""]
    L += ["## How to read it", "",
          "* On clean probes almost nobody is rejected, so FRR gaps can't show up there (FRR is only "
          f"tested when there are at least {MIN_ERRORS} rejections); d′ (how far apart genuine and "
          "impostor scores are) is the more sensitive measure.",
          "* A significant d′ gap means the system is *less certain* for that group, which turns into "
          "more rejections as soon as prints get worse (see the half-print section, if present).",
          "* FAR is shown but not tested: impostor acceptances are too rare at the deployed threshold "
          "for a group-level test to have any power.",
          "* Only 29 of the 120 test people are women, so the gender intervals are the widest."]
    return "\n".join(L) + "\n"


def run(cfg: dict) -> Dict:
    res = Path(cfg["paths"]["results_dir"])
    out_dir = res / "fairness"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_boot = int(cfg.get("analysis", {}).get("n_boot", 1000))
    seed = int(cfg["seed"])
    scores = {k: load_scores(res, k) for k, _, _ in SCHEMES}
    if any(v is None for v in scores.values()):
        raise SystemExit("missing score files; run src.evaluate first")
    meta = load_meta(res, len(scores["raw"][0]), len(scores["raw"][1]))
    if meta is None:
        raise SystemExit("needs scores/pairs.npz and test_images.csv (saved by src.evaluate)")
    ids = identity_table(meta["images"])
    thr = deployed_thresholds(scores, Scenario(**cfg.get("analysis", {}).get("cost", {})))
    conds = {"clean": scores}
    worst = robust_files(res).get(("partial", 0.5))
    if worst:
        conds["partial_0.5"] = {"raw": worst["raw"], "biohash_stolen": worst["biohash"],
                                "neural_stolen": worst["neural"]}
    out = {"n_boot": n_boot, "thresholds": thr, "conditions": {}}
    for cond, sc in conds.items():
        with Timer(f"fairness ({cond})"):
            c = audit_condition(sc, meta["pairs"], ids, thr, n_boot, seed)
        out["conditions"][cond] = c
        labels = [f"{ATTRIBUTES[r['attribute']]}: {r['group']}" for r in c["groups"]]
        n = [r["neural_stolen"] for r in c["groups"]]
        plots.plot_group_ci(labels, {"RevoPrint": ([x["dprime"] for x in n], [x["dprime_low"] for x in n],
                                                    [x["dprime_high"] for x in n], plots.SCHEME_COLOR["neural"])},
                            out_dir / f"dprime_{cond}.png", f"d′ by group ({cond.replace('_', ' ')}, 95% CI)",
                            "d′ (higher = better separated)")
        if cond != "clean":
            plots.plot_group_ci(labels, {"RevoPrint": ([x["frr"] for x in n], [x["frr_low"] for x in n],
                                                        [x["frr_high"] for x in n], plots.SCHEME_COLOR["neural"])},
                                out_dir / f"frr_{cond}.png", "Real users rejected, by group (95% CI)",
                                "FRR at the deployed threshold", percent=True)
    write_json(out, out_dir / "fairness.json")
    (res / "FAIRNESS.md").write_text(write_report(res, out, n_boot), encoding="utf-8")
    print(f"[fairness] wrote {res / 'FAIRNESS.md'}")
    return out


def main() -> None:
    run(config_from_args(base_arg_parser(__doc__).parse_args()))


if __name__ == "__main__":
    main()
