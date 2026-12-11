"""Statistical analysis of the evaluation scores -> results/ANALYSIS.md.

Runs on the score files written by ``src.evaluate`` (``results/scores``) and
needs no GPU or dataset, so it can be re-run anywhere.

What it adds on top of RESULTS.md:
  1. 95% bootstrap confidence intervals for EER, FRR at fixed FAR and d'
  2. paired bootstrap tests: is RevoPrint really better than BioHashing / raw?
  3. a cost analysis: what each threshold means per day for a 1M-logins service
  4. robustness with confidence intervals and significance tests  (*)
  5. error analysis by alteration level / type / finger, and the worst
     impostor pairs                                                    (*)
(*) needs the extra files that evaluate.py saves since schema 2
    (scores/robust_*.npz, scores/pairs.npz, test_images.csv).

Usage:
    python -m src.analyze --results-dir results
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import plots
from .cost import Scenario, cost_curve, operating_points, scenario_dict
from .stats import ScoreSet, bootstrap, paired_bootstrap, rule_of_three
from .utils import Timer, base_arg_parser, config_from_args, write_json

SCHEMES = [("raw", "Raw CNN", "raw"),
           ("biohash_stolen", "BioHashing", "biohash"),
           ("neural_stolen", "RevoPrint", "neural")]
ROBUST_RE = re.compile(r"robust_(rotation|partial)_([0-9.]+)_(raw|biohash|neural)\.npz$")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_scores(res: Path, name: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    p = res / "scores" / f"{name}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return d["genuine"].astype(np.float64), d["impostor"].astype(np.float64)


def load_meta(res: Path, n_gen: int, n_imp: int):
    """Pair metadata + test image table, if this run saved them."""
    p, csv = res / "scores" / "pairs.npz", res / "test_images.csv"
    if not (p.exists() and csv.exists()):
        return None
    import pandas as pd
    pairs = dict(np.load(p))
    if pairs["genuine"].sum() != n_gen or (~pairs["genuine"]).sum() != n_imp:
        print("[analysis] pairs.npz does not match the score files; skipping error analysis")
        return None
    return {"pairs": pairs, "images": pd.read_csv(csv)}


def robust_files(res: Path) -> Dict[Tuple[str, float], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    out: Dict = {}
    for f in sorted((res / "scores").glob("robust_*.npz")):
        m = ROBUST_RE.search(f.name)
        if m:
            d = np.load(f)
            out.setdefault((m[1], float(m[2])), {})[m[3]] = (d["genuine"].astype(np.float64),
                                                              d["impostor"].astype(np.float64))
    return {k: v for k, v in out.items() if len(v) == 3}


# --------------------------------------------------------------------------- #
# Analysis parts
# --------------------------------------------------------------------------- #
def confidence_intervals(scores, n_boot, seed, gc, ic) -> Dict:
    out = {}
    for key, label, _ in SCHEMES:
        g, i = scores[key]
        out[key] = {"label": label, "n_genuine": len(g), "n_impostor": len(i)}
        for stat in ("eer", "frr@far=1e-3", "frr@far=1e-4", "dprime"):
            out[key][stat] = bootstrap(stat, g, i, n_boot, seed, gc, ic).as_dict()
    return out


def comparisons(scores, n_boot, seed, gc, ic) -> Dict:
    out = {}
    for other in ("biohash_stolen", "raw"):
        for stat in ("eer", "dprime"):
            r = paired_bootstrap(stat, scores["neural_stolen"], scores[other], n_boot, seed, gc, ic)
            out[f"neural_vs_{other}_{stat}"] = r.as_dict()
    return out


def robustness(robust, n_boot, seed, gc, ic) -> List[Dict]:
    rows = []
    for (kind, val), s in sorted(robust.items()):
        row = {"condition": kind, "value": val}
        for name in ("raw", "biohash", "neural"):
            row[name] = bootstrap("eer", *s[name], n_boot, seed, gc, ic).as_dict()
        for other in ("biohash", "raw"):
            row[f"neural_vs_{other}"] = paired_bootstrap("eer", s["neural"], s[other],
                                                         n_boot, seed, gc, ic).as_dict()
        rows.append(row)
        print(f"[analysis] robustness {kind}={val} done")
    return rows


def cost_analysis(scores, sc: Scenario, out_dir: Path, tag: str) -> Dict:
    res = {key: operating_points(*scores[key], sc) for key, _, _ in SCHEMES}
    thr, far, frr, cost = cost_curve(*scores["neural_stolen"], sc)
    chosen = {r["operating_point"]: r["threshold"] for r in res["neural_stolen"]
              if r["operating_point"] in ("EER", "minimum cost")}
    plots.plot_cost(thr, cost, chosen, out_dir / f"cost_{tag}.png",
                    "RevoPrint: expected daily cost vs threshold", "Cost per day (log)")
    curves = {}
    for key, label, scheme in SCHEMES:
        _, fa, fr = ScoreSet(*scores[key]).curves()
        curves[label] = (fa, fr, plots.SCHEME_COLOR[scheme])
    plots.plot_det(curves, out_dir / f"det_{tag}.png")
    return res


def error_analysis(meta, scores_by_cond: Dict[str, Dict[str, Tuple]], thresholds: Dict[str, float],
                   out_dir: Path) -> Dict:
    """Genuine scores and false rejects broken down by probe metadata."""
    import pandas as pd
    pairs, images = meta["pairs"], meta["images"].set_index("image")
    gmask = pairs["genuine"].astype(bool)
    probe = images.loc[pairs["probe_image"][gmask]].reset_index()
    tables = {}
    for cond, sc in scores_by_cond.items():
        df = probe[["level", "alteration", "finger", "hand"]].copy()
        for key, label, _ in SCHEMES:
            df[label] = sc[key][0]
            df[f"{label} rejected"] = sc[key][0] < thresholds[key]
        for col in ("level", "alteration", "finger"):
            agg = {"probes": ("RevoPrint", "size")}
            for _, label, _ in SCHEMES:
                agg[f"{label} mean score"] = (label, "mean")
                agg[f"{label} FRR"] = (f"{label} rejected", "mean")
            t = df.groupby(col).agg(**agg).reset_index()
            tables[f"{cond}_by_{col}"] = t
        if cond != "clean":
            t = tables[f"{cond}_by_level"]
            plots.plot_grouped_bars(
                list(t["level"]), {label: (t[f"{label} FRR"].values, plots.SCHEME_COLOR[s])
                                   for _, label, s in SCHEMES},
                out_dir / f"frr_by_level_{cond}.png", f"False rejects by alteration level ({cond})",
                "FRR", percent=True)

    # worst impostors: pairs of different fingers that look most alike
    imask = ~gmask
    raw_i, neu_i = scores_by_cond["clean"]["raw"][1], scores_by_cond["clean"]["neural_stolen"][1]
    # impostor pairs are sampled with replacement, so drop repeats before ranking
    order = np.argsort(-neu_i)[:2000]
    pi, ei = pairs["probe_image"][imask][order], pairs["enroll_image"][imask][order]
    worst = pd.DataFrame({
        "probe": images.loc[pi, "file"].values, "enrolled finger": images.loc[ei, "identity"].values,
        "probe subject": images.loc[pi, "subject"].values,
        "enrolled subject": images.loc[ei, "subject"].values,
        "RevoPrint score": neu_i[order], "raw score": raw_i[order]})
    worst = worst.drop_duplicates(["probe", "enrolled finger"]).head(15).reset_index(drop=True)
    worst["same person"] = worst["probe subject"] == worst["enrolled subject"]
    tables["worst_impostors"] = worst
    return tables


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _pct(x: float, d: int = 3) -> str:
    return f"{100 * x:.{d}f}%"


def _ci(iv: Dict, pct: bool = True, d: int = 3) -> str:
    f = (lambda x: _pct(x, d)) if pct else (lambda x: f"{x:.{d}f}")
    return f"{f(iv['value'])} ({f(iv['low'])} – {f(iv['high'])})"


def _p(p: float, n_boot: int) -> str:
    return f"< {1 / n_boot:.3f}" if p <= 1 / n_boot else f"{p:.3f}"


def _md_table(df, float_fmt=None) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append(float_fmt(c, v) if float_fmt else f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(res: Path, a: Dict, n_boot: int, clustered: bool) -> str:
    ci, cmp_, sc = a["ci"], a["comparisons"], a["scenario"]
    n_g = ci["raw"]["n_genuine"]
    L = ["# Statistical analysis", "",
         f"95% bootstrap confidence intervals ({n_boot} resamples"
         + (", resampling whole fingers" if clustered else "") + "). "
         "All protected numbers are in the stolen-key setting.", "",
         "## Accuracy with confidence intervals", "",
         "| | EER | FRR at FAR = 0.1% | FRR at FAR = 0.01% | d′ |", "|---|---|---|---|---|"]
    for key, label, _ in SCHEMES:
        c = ci[key]
        L.append(f"| {label} | {_ci(c['eer'])} | {_ci(c['frr@far=1e-3'])} | "
                 f"{_ci(c['frr@far=1e-4'])} | {_ci(c['dprime'], pct=False, d=2)} |")
    L += ["", f"With {n_g:,} genuine comparisons, one rejected genuine pair is already "
          f"{_pct(1 / n_g)}, and zero errors would still only prove an error rate below "
          f"{_pct(rule_of_three(n_g))} (rule of three). On clean probes all three systems sit at "
          "this floor, so their error rates can't be told apart.",
          "",
          "d′ (decidability) measures how far apart the genuine and impostor score distributions "
          "are, so it still separates systems that make almost no errors.", "",
          "## Is RevoPrint better? (paired tests)", "",
          "Both systems are scored on exactly the same comparisons, and each bootstrap resample "
          "uses the same comparisons for both, so these tests only look at the difference.", "",
          "| Comparison | Difference (RevoPrint − other) | p-value |", "|---|---|---|"]
    for other, name in (("biohash_stolen", "BioHashing"), ("raw", "raw CNN")):
        e, d = cmp_[f"neural_vs_{other}_eer"], cmp_[f"neural_vs_{other}_dprime"]
        L.append(f"| EER vs {name} | {_pct(e['diff_value'])} ({_pct(e['diff_low'])} – "
                 f"{_pct(e['diff_high'])}) | {_p(e['p_value'], n_boot)} |")
        L.append(f"| d′ vs {name} | {d['diff_value']:+.2f} ({d['diff_low']:+.2f} – "
                 f"{d['diff_high']:+.2f}) | {_p(d['p_value'], n_boot)} |")

    if a.get("robustness"):
        L += ["", "## Robustness with confidence intervals", "",
              "EER when probes are rotated or partly missing (enrollment stays clean).", "",
              "| Probe | Raw CNN | BioHashing | RevoPrint | RevoPrint vs BioHashing (p) |",
              "|---|---|---|---|---|"]
        for r in a["robustness"]:
            cond = (f"rotated {r['value']:g}°" if r["condition"] == "rotation"
                    else f"{round(100 * (1 - r['value']))}% missing")
            vb = r["neural_vs_biohash"]
            L.append(f"| {cond} | {_ci(r['raw'], d=2)} | "
                     f"{_ci(r['biohash'], d=2)} | {_ci(r['neural'], d=2)} | "
                     f"{_pct(vb['diff_value'], 2)} ({_p(vb['p_value'], n_boot)}) |")
        L += ["", "![rotation](analysis/robustness_rotation_ci.png) "
              "![partial](analysis/robustness_partial_ci.png)"]

    L += ["", "## What the error rates mean in practice", "",
          f"Scenario (change it in `config.yaml`, section `analysis.cost`): "
          f"{sc['daily_attempts']:,} login attempts a day, {sc['impostor_share']:.1%} of them "
          f"impostors ({sc['impostors_per_day']:,.0f} a day). Letting an impostor in costs "
          f"{sc['cost_false_accept']:,.0f}, rejecting a real user costs {sc['cost_false_reject']:,.0f} "
          "(same currency units).", ""]
    for tag, title in (("clean", "Clean probes"), ("partial_0.5", "Half of the print missing")):
        if tag not in a["cost"]:
            continue
        L += [f"**{title}**", "", "| System | Operating point | Threshold | Impostors let in / day | "
              "Real users rejected / day | Cost / day |", "|---|---|---|---|---|---|"]
        for key, label, _ in SCHEMES:
            for r in a["cost"][tag][key]:
                L.append(f"| {label} | {r['operating_point']} | {r['threshold']:.3f} | "
                         f"{r['false_accepts_per_day']:.2f} | {r['false_rejects_per_day']:,.0f} | "
                         f"{r['cost_per_day']:,.0f} |")
        L += ["", f"![DET](analysis/det_{tag}.png) ![cost](analysis/cost_{tag}.png)", ""]
    L += [f"FAR was measured on {ci['raw']['n_impostor']:,} impostor comparisons, so FAR values "
          f"below about {_pct(rule_of_three(ci['raw']['n_impostor']), 4)} can't be confirmed "
          "from this test set.", ""]

    ea = a.get("error_tables")
    if ea:
        fmt = (lambda c, v: _pct(v, 2) if "FRR" in c else f"{v:.3f}")
        L += ["## Error analysis", ""]
        for cond, title in (("clean", "clean probes"), ("partial_0.5", "half of the print missing")):
            for col in ("level", "alteration", "finger"):
                k = f"{cond}_by_{col}"
                if k in ea:
                    L += [f"**By {col}, {title}**", "", _md_table(ea[k], fmt), ""]
        if Path(res / "analysis" / "frr_by_level_partial_0.5.png").exists():
            L += ["![frr by level](analysis/frr_by_level_partial_0.5.png)", ""]
        L += ["**Impostor pairs with the highest RevoPrint scores**", "",
              "Different fingers that the system finds most alike. 'Same person' means the two "
              "fingers belong to the same subject.", "", _md_table(ea["worst_impostors"]), ""]
    text = "\n".join(L) + "\n"
    (res / "ANALYSIS.md").write_text(text, encoding="utf-8")
    return text


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run(cfg: dict) -> Dict:
    res = Path(cfg["paths"]["results_dir"])
    out_dir = res / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    acfg = cfg.get("analysis", {})
    n_boot, seed = int(acfg.get("n_boot", 1000)), int(cfg["seed"])
    scores = {key: load_scores(res, key) for key, _, _ in SCHEMES}
    missing = [k for k, v in scores.items() if v is None]
    if missing:
        raise SystemExit(f"missing score files in {res / 'scores'}: {missing}. Run src.evaluate first.")

    n_g, n_i = len(scores["raw"][0]), len(scores["raw"][1])
    meta = load_meta(res, n_g, n_i)
    gc = ic = None
    if meta is not None:           # resample whole fingers (probe identity)
        g = meta["pairs"]["genuine"].astype(bool)
        gc, ic = meta["pairs"]["probe_identity"][g], meta["pairs"]["probe_identity"][~g]

    a: Dict = {"n_boot": n_boot, "clustered": meta is not None}
    with Timer("confidence intervals"):
        a["ci"] = confidence_intervals(scores, n_boot, seed, gc, ic)
        a["comparisons"] = comparisons(scores, n_boot, seed, gc, ic)

    robust = robust_files(res)
    if robust:
        with Timer("robustness statistics"):
            a["robustness"] = robustness(robust, n_boot, seed, gc, ic)
        for kind, xlabel in (("rotation", "Probe rotation (degrees)"),
                             ("partial", "Fraction of print missing")):
            rows = [r for r in a["robustness"] if r["condition"] == kind]
            if rows:
                xs = [r["value"] if kind == "rotation" else 1 - r["value"] for r in rows]
                series = {}
                for name, label in (("raw", "raw CNN"), ("biohash", "BioHashing"),
                                    ("neural", "RevoPrint")):
                    series[label] = ([r[name]["value"] for r in rows], [r[name]["low"] for r in rows],
                                     [r[name]["high"] for r in rows], plots.SCHEME_COLOR[name])
                plots.plot_lines_ci(xs, series, out_dir / f"robustness_{kind}_ci.png",
                                    f"EER vs {kind} (95% CI)", xlabel)

    sc = Scenario(**acfg.get("cost", {}))
    a["scenario"] = scenario_dict(sc)
    a["cost"] = {"clean": cost_analysis(scores, sc, out_dir, "clean")}
    worst = robust.get(("partial", 0.5))
    if worst:
        ws = {"raw": worst["raw"], "biohash_stolen": worst["biohash"], "neural_stolen": worst["neural"]}
        a["cost"]["partial_0.5"] = cost_analysis(ws, sc, out_dir, "partial_0.5")

    if meta is not None:
        thresholds = {k: next(r["threshold"] for r in a["cost"]["clean"][k]
                              if r["operating_point"] == "minimum cost") for k, _, _ in SCHEMES}
        by_cond = {"clean": scores}
        if worst:
            by_cond["partial_0.5"] = ws
        tables = error_analysis(meta, by_cond, thresholds, out_dir)
        a["error_tables"] = tables
        for name, t in tables.items():
            t.to_csv(out_dir / f"{name}.csv", index=False)

    write_report(res, a, n_boot, meta is not None)
    js = {k: v for k, v in a.items() if k != "error_tables"}
    write_json(js, out_dir / "analysis.json")
    print(f"[analysis] wrote {res / 'ANALYSIS.md'}")
    return a


def main() -> None:
    args = base_arg_parser(__doc__).parse_args()
    run(config_from_args(args))


if __name__ == "__main__":
    main()
