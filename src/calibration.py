"""Calibration: turn match scores into probabilities and likelihood ratios.

A score of 0.72 means nothing on its own. A bank wants "how likely is this the
real user?", and forensic fingerprint reporting wants a likelihood ratio:
how much more likely the score is if the prints come from the same finger
than if they don't.

Two standard calibrators are fitted on the scores:
* Platt scaling: logistic regression on the score (smooth, 2 parameters)
* isotonic regression: any increasing step function (flexible, can overfit)

Everything is cross-validated with folds split by *person*, so no person is
in both the training and the test fold. Quality is measured with:
* Brier score and log loss (probability accuracy)
* expected calibration error (ECE): average gap between predicted and observed
* Cllr: the log-likelihood-ratio cost used in forensic biometrics. Cllr_min is
  the best any calibration of these scores could reach, so
  Cllr - Cllr_min is the part lost to calibration.

Usage:
    python -m src.calibration --results-dir results
Writes results/CALIBRATION.md, results/calibration/*.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from . import plots
from .analyze import SCHEMES, load_meta, load_scores, robust_files
from .utils import Timer, base_arg_parser, config_from_args, write_json

EPS = 1e-6


# --------------------------------------------------------------------------- #
# Calibrators
# --------------------------------------------------------------------------- #
def _weak_regularisation() -> dict:
    # scikit-learn >= 1.10 renamed C to alpha (= 1/C); support both
    import inspect
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return {"alpha": 1e-6}
    return {"C": 1e6}


class Platt:
    name = "Platt scaling"

    def fit(self, s, y):
        self.m = LogisticRegression(max_iter=1000, **_weak_regularisation()).fit(s[:, None], y)
        return self

    def predict(self, s):
        return self.m.predict_proba(np.asarray(s)[:, None])[:, 1]


class Isotonic:
    name = "isotonic regression"

    def fit(self, s, y):
        self.m = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(s, y)
        return self

    def predict(self, s):
        return self.m.predict(np.asarray(s))


class Naive:
    """What you'd get by reading the cosine score as a probability. Not fitted."""
    name = "score read as a probability"

    def fit(self, s, y):
        return self

    def predict(self, s):
        return np.clip((np.asarray(s) + 1) / 2, EPS, 1 - EPS)


CALIBRATORS = (Naive, Platt, Isotonic)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def log_lr(p: np.ndarray, prior: float) -> np.ndarray:
    """log10 likelihood ratio from a posterior p fitted at training prevalence ``prior``."""
    p = np.clip(p, EPS, 1 - EPS)
    return np.log10(p / (1 - p)) - np.log10(prior / (1 - prior))


def cllr(llr: np.ndarray, y: np.ndarray) -> float:
    """Log-likelihood-ratio cost (Brümmer & du Preez 2006). 0 = perfect, 1 = useless."""
    lr = 10.0 ** np.clip(llr, -30, 30)
    g, i = lr[y == 1], lr[y == 0]
    return float(0.5 * (np.mean(np.log2(1 + 1 / g)) + np.mean(np.log2(1 + i))))


def cllr_min(s: np.ndarray, y: np.ndarray) -> float:
    """Cllr after the best possible monotone calibration (PAV fitted on the data itself)."""
    prior = y.mean()
    p = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(s, y).predict(s)
    return cllr(log_lr(p, prior), y)


def reliability(p: np.ndarray, y: np.ndarray, n_bins: int = 10):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum():
            xs.append(float(p[m].mean()))
            ys.append(float(y[m].mean()))
            ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    xs, ys, ns = reliability(p, y, n_bins)
    return float(np.sum(np.abs(xs - ys) * ns) / ns.sum())


def scores_metrics(p: np.ndarray, y: np.ndarray, prior: float) -> Dict[str, float]:
    pc = np.clip(p, EPS, 1 - EPS)
    return {"brier": float(np.mean((pc - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
            "ece": ece(pc, y), "cllr": cllr(log_lr(pc, prior), y)}


# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #
def cross_validate(s: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int, seed: int):
    """Out-of-fold predictions for every calibrator, folds split by person."""
    oof = {c.__name__: np.zeros(len(s)) for c in CALIBRATORS}
    for tr, te in GroupKFold(n_splits=folds).split(s, y, groups):
        for C in CALIBRATORS:
            oof[C.__name__][te] = C().fit(s[tr], y[tr]).predict(s[te])
    return oof


def flatten(g, i):
    s = np.concatenate([g, i])
    y = np.concatenate([np.ones(len(g)), np.zeros(len(i))])
    return s, y


def calibrate_condition(scores: Dict[str, Tuple], groups: Tuple[np.ndarray, np.ndarray],
                        folds: int, seed: int) -> Dict:
    out = {}
    for key, label, _ in SCHEMES:
        s, y = flatten(*scores[key])
        grp = np.concatenate(groups)
        prior = y.mean()
        oof = cross_validate(s, y, grp, folds, seed)
        out[key] = {"label": label, "prior": float(prior), "cllr_min": cllr_min(s, y),
                    "methods": {c.__name__: scores_metrics(oof[c.__name__], y, prior) for c in CALIBRATORS}}
        out[key]["_oof"] = oof
        out[key]["_y"] = y
    return out


def shift_test(clean: Dict[str, Tuple], shifted: Dict[str, Tuple]) -> Dict:
    """Fit on clean probes, apply to damaged probes: does the calibration still hold?"""
    out = {}
    for key, label, _ in SCHEMES:
        s0, y0 = flatten(*clean[key])
        s1, y1 = flatten(*shifted[key])
        out[key] = {"label": label}
        for C in (Platt, Isotonic):
            p = C().fit(s0, y0).predict(s1)
            refit = C().fit(s1, y1).predict(s1)         # in-sample, as a reference only
            out[key][C.__name__] = {"applied_from_clean": scores_metrics(p, y1, y0.mean()),
                                    "refitted": scores_metrics(refit, y1, y1.mean()),
                                    "mean_predicted": float(p[y1 == 1].mean()),
                                    "observed_genuine_accept": None}
    return out


def bayes_threshold(g: np.ndarray, i: np.ndarray, deploy_prior_genuine: float,
                    cost_fa: float, cost_fr: float, method=None) -> float:
    """Threshold implied by calibrated probabilities: accept when the expected cost of
    accepting is lower than that of rejecting, i.e. P(impostor) * cost_fa < P(genuine) * cost_fr."""
    s, y = flatten(g, i)
    m = (method or Platt)().fit(s, y)
    grid = np.linspace(-1, 1, 20001)
    llr = log_lr(m.predict(grid), y.mean())
    post_odds = 10 ** llr * deploy_prior_genuine / (1 - deploy_prior_genuine)
    ok = np.nonzero(post_odds > cost_fa / cost_fr)[0]
    return float(grid[ok[0]]) if len(ok) else float("nan")


def threshold_cv(g: np.ndarray, i: np.ndarray, groups: Tuple[np.ndarray, np.ndarray], folds: int,
                 deploy_prior_genuine: float, sc) -> Dict[str, Dict[str, float]]:
    """Which way of choosing the threshold holds up on people it hasn't seen?

    Each method picks a threshold on the training people; the cost is then
    measured on the held-out people. Out-of-fold counts are pooled over folds.
    """
    from .cost import daily_outcomes, operating_points
    s, y = flatten(g, i)
    grp = np.concatenate(groups)
    methods = {
        "cost-curve search": lambda gt, it: next(r["threshold"] for r in operating_points(gt, it, sc)
                                                 if r["operating_point"] == "minimum cost"),
        "Platt + Bayes rule": lambda gt, it: bayes_threshold(gt, it, deploy_prior_genuine,
                                                             sc.cost_false_accept, sc.cost_false_reject, Platt),
        "isotonic + Bayes rule": lambda gt, it: bayes_threshold(gt, it, deploy_prior_genuine,
                                                                sc.cost_false_accept, sc.cost_false_reject, Isotonic),
    }
    acc = {m: {"fa": 0, "fr": 0, "thr": []} for m in methods}
    for tr, te in GroupKFold(n_splits=folds).split(s, y, grp):
        gt, it = s[tr][y[tr] == 1], s[tr][y[tr] == 0]
        ge, ie = s[te][y[te] == 1], s[te][y[te] == 0]
        for m, fn in methods.items():
            t = fn(gt, it)
            acc[m]["thr"].append(t)
            acc[m]["fa"] += int((ie >= t).sum())
            acc[m]["fr"] += int((ge < t).sum())
    out = {}
    for m, a in acc.items():
        o = daily_outcomes(a["fa"] / len(i), a["fr"] / len(g), sc)
        out[m] = {"threshold_mean": float(np.mean(a["thr"])), "threshold_sd": float(np.std(a["thr"])),
                  "false_accepts": a["fa"], "false_rejects": a["fr"], **o}
    return out


def lr_table(g: np.ndarray, i: np.ndarray, deploy_prior_genuine: float,
             points=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> list:
    s, y = flatten(g, i)
    m = Platt().fit(s, y)
    prior = y.mean()
    rows = []
    for x in points:
        llr = float(log_lr(m.predict(np.array([x])), prior)[0])
        lr = 10 ** llr
        odds = lr * deploy_prior_genuine / (1 - deploy_prior_genuine)
        rows.append({"score": x, "log10_lr": llr, "posterior_deploy": odds / (1 + odds),
                     "posterior_even": lr / (1 + lr)})
    return rows


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
NAMES = {c.__name__: c.name for c in CALIBRATORS}


def write_report(out: Dict) -> str:
    L = ["# Calibration: from scores to probabilities", "",
         "The systems output a similarity score. Here it's turned into the probability that the "
         "two prints come from the same finger, and into a likelihood ratio (LR): how much more "
         "likely the score is for the same finger than for different fingers. The LR doesn't "
         "depend on how common impostors are, so it can be combined with any prior.", "",
         f"All numbers are out-of-fold from {out['folds']}-fold cross-validation, with folds split by "
         "person. Lower is better for every metric. Cllr is 0 for a perfect system and 1 for one "
         "that carries no information; Cllr_min is the best any calibration of these scores could do.", ""]
    for cond, title in (("clean", "Clean probes"), ("partial_0.5", "Half of the print missing")):
        if cond not in out["conditions"]:
            continue
        c = out["conditions"][cond]
        L += [f"## {title}", "",
              "| System | Calibration | Brier | Log loss | ECE | Cllr | Cllr_min |", "|---|---|---|---|---|---|---|"]
        for key, label, _ in SCHEMES:
            for m, v in c[key]["methods"].items():
                L.append(f"| {label} | {NAMES[m]} | {v['brier']:.5f} | {v['log_loss']:.4f} | "
                         f"{v['ece']:.4f} | {v['cllr']:.4f} | {c[key]['cllr_min']:.4f} |")
        L += ["", f"![reliability](calibration/reliability_{cond}.png)", ""]
    if "shift" in out:
        L += ["## Does a calibration fitted on clean prints still hold on damaged ones?", "",
              "Calibrators fitted on clean probes, applied unchanged to half-missing prints, compared "
              "with calibrators refitted on the damaged prints (in-sample, so the refitted row is a "
              "best case).", "",
              "| System | Calibration | Cllr (fitted on clean) | Cllr (refitted) | ECE (fitted on clean) | ECE (refitted) |",
              "|---|---|---|---|---|---|"]
        for key, label, _ in SCHEMES:
            for m in ("Platt", "Isotonic"):
                v = out["shift"][key][m]
                L.append(f"| {label} | {NAMES[m]} | {v['applied_from_clean']['cllr']:.4f} | "
                         f"{v['refitted']['cllr']:.4f} | {v['applied_from_clean']['ece']:.4f} | "
                         f"{v['refitted']['ece']:.4f} |")
        L += ["", "If the clean-fitted numbers are much worse, the probabilities a deployed system "
              "reports would be wrong as soon as sensor quality drops. That's the case for monitoring "
              "score drift in production.", ""]
    L += ["## What a RevoPrint score means", "",
          "Likelihood ratio and probability of a genuine match (Platt scaling on clean probes, which "
          "gives smooth numbers; below about 0.65 it understates the impostor risk, see the next section). "
          f"'Deployed' uses the cost scenario's prior ({out['deploy_prior']:.1%} of attempts genuine); "
          "'even' assumes a 50/50 prior, as in a forensic comparison.", "",
          "| Score | log10 LR | P(genuine), deployed | P(genuine), even prior |", "|---|---|---|---|"]
    for r in out["lr_table"]:
        L.append(f"| {r['score']:.1f} | {r['log10_lr']:+.1f} | {r['posterior_deploy']:.4%} | "
                 f"{r['posterior_even']:.4%} |")
    L += ["", "A log10 LR of +3 means the score is 1,000 times more likely for the same finger than for "
          "different fingers.", "",
          "Note how much the prior matters: under the deployed prior (almost every attempt is genuine) "
          "even a middling score is probably the real user, while in a 50/50 forensic setting the same "
          "score is weak evidence.", "",
          "## Calibration and the threshold", "",
          "With calibrated probabilities the threshold follows from the costs: accept when "
          f"P(impostor) × {out['cost_ratio']:,.0f} < P(genuine) (a false accept costs "
          f"{out['cost_ratio']:,.0f} times a false reject). That only works if the probabilities are "
          "right in the far tail of the impostor scores, which is where the threshold sits.", "",
          "Which way of picking the threshold holds up on people it hasn't seen? Each method chooses a "
          "threshold on the training people, and the cost is measured on the held-out people "
          f"({out['folds']}-fold, split by person, RevoPrint, clean probes):", "",
          "| Method | Threshold (mean ± sd over folds) | Impostors let in | Real users rejected | Cost / day |",
          "|---|---|---|---|---|"]
    for m, v in out["threshold_cv"].items():
        L.append(f"| {m} | {v['threshold_mean']:.3f} ± {v['threshold_sd']:.3f} | {v['false_accepts']} | "
                 f"{v['false_rejects']} | {v['cost_per_day']:,.0f} |")
    cv = out["threshold_cv"]
    best_cost = min(v["cost_per_day"] for v in cv.values())
    best = [m for m, v in cv.items() if abs(v["cost_per_day"] - best_cost) < 1e-9]
    platt, search = cv["Platt + Bayes rule"], cv["cost-curve search"]
    direction = ("underestimates" if platt["threshold_mean"] < search["threshold_mean"] else "overestimates")
    L += ["", f"Cheapest on held-out people: **{' and '.join(best)}** ({best_cost:,.0f} a day).", "",
          f"* **Platt scaling {direction} how likely a mid-range score is to come from an impostor.** "
          "Its logistic curve fits the bulk of the scores well (low ECE above), but the impostor tail "
          f"isn't logistic, so its threshold lands at {platt['threshold_mean']:.3f} and lets in "
          f"{platt['false_accepts']} impostors. Good calibration *on average* doesn't mean good "
          "calibration in the tail, and the tail is all a security threshold cares about.",
          "* **Isotonic regression follows the tail**, so its Bayes threshold matches the direct "
          "cost-curve search. Its advantage is that the threshold can be recomputed instantly when "
          "the costs or the impostor rate change.",
          f"* **The in-sample cost in ANALYSIS.md ({out['empirical_cost']:,.0f} a day) is optimistic.** "
          "That threshold was chosen and evaluated on the same comparisons. On people the threshold "
          f"wasn't tuned on, the same procedure costs about {search['cost_per_day']:,.0f} a day. The "
          f"threshold also moves a lot between folds (± {search['threshold_sd']:.2f}), because it's set "
          "by a handful of rare high-scoring impostors."]
    return "\n".join(L) + "\n"


def run(cfg: dict) -> Dict:
    res = Path(cfg["paths"]["results_dir"])
    out_dir = res / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = int(cfg.get("calibration", {}).get("folds", 5))
    seed = int(cfg["seed"])
    scores = {k: load_scores(res, k) for k, _, _ in SCHEMES}
    if any(v is None for v in scores.values()):
        raise SystemExit("missing score files; run src.evaluate first")
    meta = load_meta(res, len(scores["raw"][0]), len(scores["raw"][1]))
    if meta is None:
        raise SystemExit("needs scores/pairs.npz and test_images.csv (saved by src.evaluate)")
    pairs, images = meta["pairs"], meta["images"]
    subj = images.drop_duplicates("identity_id").set_index("identity_id")["subject"]
    gm = pairs["genuine"].astype(bool)
    groups = (subj.loc[pairs["probe_identity"][gm]].to_numpy(),
              subj.loc[pairs["probe_identity"][~gm]].to_numpy())
    folds = min(folds, len(np.unique(np.concatenate(groups))))

    conds = {"clean": scores}
    worst = robust_files(res).get(("partial", 0.5))
    if worst:
        conds["partial_0.5"] = {"raw": worst["raw"], "biohash_stolen": worst["biohash"],
                                "neural_stolen": worst["neural"]}
    out = {"folds": folds, "conditions": {}}
    for cond, sc in conds.items():
        with Timer(f"calibration ({cond})"):
            c = calibrate_condition(sc, groups, folds, seed)
        n = c["neural_stolen"]
        curves = {}
        for m, color in (("Naive", plots.TEXT2), ("Platt", plots.SERIES[0]), ("Isotonic", plots.SERIES[2])):
            x, y_, _ = reliability(np.clip(n["_oof"][m], EPS, 1 - EPS), n["_y"])
            curves[NAMES[m]] = (x, y_, color)
        plots.plot_reliability(curves, out_dir / f"reliability_{cond}.png",
                               f"RevoPrint reliability ({cond.replace('_', ' ')})")
        for k in c:
            c[k].pop("_oof"), c[k].pop("_y")
        out["conditions"][cond] = c
    if "partial_0.5" in conds:
        out["shift"] = shift_test(conds["clean"], conds["partial_0.5"])
    share = float(cfg.get("analysis", {}).get("cost", {}).get("impostor_share", 0.001))
    out["deploy_prior"] = 1 - share
    out["lr_table"] = lr_table(*scores["neural_stolen"], 1 - share)
    from .cost import Scenario, operating_points
    sc = Scenario(**cfg.get("analysis", {}).get("cost", {}))
    out["bayes_threshold"] = bayes_threshold(*scores["neural_stolen"], 1 - share,
                                             sc.cost_false_accept, sc.cost_false_reject)
    best_op = next(r for r in operating_points(*scores["neural_stolen"], sc)
                   if r["operating_point"] == "minimum cost")
    out["empirical_threshold"], out["empirical_cost"] = best_op["threshold"], best_op["cost_per_day"]
    out["cost_ratio"] = sc.cost_false_accept / sc.cost_false_reject
    with Timer("threshold cross-validation"):
        out["threshold_cv"] = threshold_cv(*scores["neural_stolen"], groups, folds, 1 - share, sc)
    write_json(out, out_dir / "calibration.json")
    (res / "CALIBRATION.md").write_text(write_report(out), encoding="utf-8")
    print(f"[calibration] wrote {res / 'CALIBRATION.md'}")
    return out


def main() -> None:
    run(config_from_args(base_arg_parser(__doc__).parse_args()))


if __name__ == "__main__":
    main()
