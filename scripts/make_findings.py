"""Build notebooks/findings.ipynb, the write-up of what the results show.

    python scripts/make_findings.py            # build and run it (needs nbconvert)
    python scripts/make_findings.py --no-run   # build only

It reads the score files and metrics committed under results/, so it runs on a
laptop in a couple of minutes with no GPU and no dataset.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "findings.ipynb"

cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# RevoPrint: what the results say

This notebook goes through the test results of the full SOCOFing run and asks three questions:

1. Does protecting the template cost any accuracy?
2. Are the differences between systems real, or just noise from one test set?
3. If you ran this for a real login system, which threshold would you pick, and what would it cost?

Everything here runs on the score files in `results/scores/` (one similarity score per comparison), so no GPU or dataset is needed.
""")

code("""
import json, os, sys
from pathlib import Path

# run from the repo root whether the notebook is opened from notebooks/ or not
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import stats, cost

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
COLORS = {"Raw CNN": "#257de0", "BioHashing": "#f47230", "RevoPrint": "#00b894"}
FILES = {"Raw CNN": "raw", "BioHashing": "biohash_stolen", "RevoPrint": "neural_stolen"}
""")

md("""
## 1. The data

The test set holds 1,200 fingers (10 fingers of 120 people) that the encoder never saw during training. Each finger is enrolled with its clean print, then every altered print (obliteration, central rotation, z-cut, at three levels) is compared against it.

* **genuine** comparison: an altered print against the same finger's enrollment
* **impostor** comparison: an altered print against a different finger (randomly sampled)

For the two protected systems the attacker is assumed to have stolen the user's key (the harder case). If the key stays secret, things only get better.
""")

code("""
scores = {name: np.load(f"results/scores/{f}.npz") for name, f in FILES.items()}
scores = {k: (v["genuine"].astype(np.float64), v["impostor"].astype(np.float64)) for k, v in scores.items()}

summary = pd.DataFrame([
    {"system": k, "genuine pairs": len(g), "impostor pairs": len(i),
     "genuine mean": g.mean(), "genuine std": g.std(),
     "impostor mean": i.mean(), "impostor std": i.std(),
     "lowest genuine": g.min(), "highest impostor": i.max()}
    for k, (g, i) in scores.items()]).set_index("system")
summary
""")

md("""
Two things stand out already. RevoPrint pushes impostor scores down to around 0 (raw embeddings sit around 0.07 and BioHashing around 0.5, which is what you'd expect from random bit strings). And in every system the highest impostor score is above the lowest genuine score, so none of them separates the two groups perfectly.
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
bins = np.linspace(-0.3, 1.0, 131)
for ax, (name, (g, i)) in zip(axes, scores.items()):
    ax.hist(i, bins=bins, color="#9aa4b2", alpha=0.8, label="impostor")
    ax.hist(g, bins=bins, color=COLORS[name], alpha=0.85, label="genuine")
    ax.set_yscale("log"); ax.set_title(name); ax.set_xlabel("similarity score")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("comparisons (log scale)"); axes[0].legend(frameon=False)
plt.tight_layout(); plt.show()
""")

md("""
## 2. Accuracy, with error bars

The usual headline number is the equal error rate (EER). The problem is that all three systems make so few mistakes here that the EER hits the resolution of the test set: with 9,869 genuine comparisons, one rejected genuine pair is already 0.01%.

So I also report **d′ (decidability)**: the distance between the genuine and impostor score means, in units of their pooled standard deviation. It keeps working when the error count is near zero.

Every number gets a 95% confidence interval from 1,000 bootstrap resamples (`python -m src.analyze`). Ideally the resamples are drawn by test finger, not by single comparison, because all comparisons involving the same finger are correlated. That needs to know which finger each comparison used, which only newer evaluation runs save; the cell below says which kind of resampling these numbers came from. It just loads the output of `src.analyze`.
""")

code("""
a = json.load(open("results/analysis/analysis.json"))
print("resampling:", "by finger (clustered)" if a["clustered"] else
      "single comparisons (no per-finger metadata yet, so intervals are a bit optimistic)")
rows = []
for key, name in [("raw", "Raw CNN"), ("biohash_stolen", "BioHashing"), ("neural_stolen", "RevoPrint")]:
    c = a["ci"][key]
    for stat, label in [("eer", "EER %"), ("frr@far=1e-3", "FRR @ FAR 0.1% (%)"), ("dprime", "d′")]:
        s = 1 if stat == "dprime" else 100
        rows.append({"system": name, "metric": label, "value": c[stat]["value"] * s,
                     "95% low": c[stat]["low"] * s, "95% high": c[stat]["high"] * s})
ci = pd.DataFrame(rows).pivot_table(index="system", columns="metric", values=["value", "95% low", "95% high"])
ci = ci.swaplevel(axis=1).sort_index(axis=1)[["EER %", "FRR @ FAR 0.1% (%)", "d′"]]
ci.loc[["Raw CNN", "BioHashing", "RevoPrint"]]
""")

code("""
n_gen = a["ci"]["raw"]["n_genuine"]
print(f"Zero errors on {n_gen:,} genuine pairs still only shows FRR < {stats.rule_of_three(n_gen):.4%} (rule of three)")

fig, ax = plt.subplots(figsize=(6, 2.6))
for y, (key, name) in enumerate([("raw", "Raw CNN"), ("biohash_stolen", "BioHashing"), ("neural_stolen", "RevoPrint")]):
    d = a["ci"][key]["dprime"]
    ax.errorbar(d["value"], y, xerr=[[d["value"] - d["low"]], [d["high"] - d["value"]]],
                fmt="o", color=COLORS[name], capsize=4, ms=7)
ax.set_yticks(range(3), ["Raw CNN", "BioHashing", "RevoPrint"]); ax.set_xlabel("d′ (higher = better separated)")
ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.show()
""")

md("""
## 3. Is the difference real?

Because every system is scored on exactly the same comparisons, the right test is a **paired** bootstrap: each resample picks the same comparisons for both systems and records the difference. The p-value is the share of resamples where the difference flips sign (two-sided).
""")

code("""
names = {"neural_vs_biohash_stolen": "RevoPrint vs BioHashing", "neural_vs_raw": "RevoPrint vs raw CNN"}
rows = []
for k, v in a["comparisons"].items():
    base, stat = k.rsplit("_", 1)
    s = 1 if stat == "dprime" else 100
    rows.append({"comparison": names[base], "metric": "d′" if stat == "dprime" else "EER %",
                 "difference": v["diff_value"] * s, "95% low": v["diff_low"] * s,
                 "95% high": v["diff_high"] * s, "p-value": v["p_value"]})
pd.DataFrame(rows).set_index(["comparison", "metric"])
""")

md("""
**Reading this:** the EER differences are not significant (p = 0.77 and 1.0), so on clean prints the honest statement is "protection costs no measurable accuracy", not "RevoPrint is more accurate". The d′ gap, on the other hand, is large and its interval is nowhere near zero: RevoPrint's genuine and impostor scores are much further apart, which is what you'd expect to matter once prints get worse (next section).
""")

md("""
## 4. Picking a threshold: what does an error cost?

An EER is a convenient summary, but no one deploys at the EER. The threshold should come from what each kind of mistake costs. A made-up but plausible scenario:

* 1,000,000 logins a day, 0.1% of them impostors (1,000 a day)
* letting an impostor in costs 1,000 (fraud)
* rejecting a real user costs 2 (they retry, or call support)

Expected daily cost at threshold t = FAR(t) × impostors × 1000 + FRR(t) × genuine users × 2.
""")

code("""
sc = cost.Scenario()
rows = []
for name, (g, i) in scores.items():
    for r in cost.operating_points(g, i, sc):
        rows.append({"system": name, "operating point": r["operating_point"], "threshold": r["threshold"],
                     "impostors in / day": r["false_accepts_per_day"],
                     "real users rejected / day": r["false_rejects_per_day"], "cost / day": r["cost_per_day"]})
ops = pd.DataFrame(rows).set_index(["system", "operating point"])
ops.style.format({"threshold": "{:.3f}", "impostors in / day": "{:.2f}",
                  "real users rejected / day": "{:,.0f}", "cost / day": "{:,.0f}"})
""")

code("""
fig, ax = plt.subplots(figsize=(7, 3.8))
for name, (g, i) in scores.items():
    thr, far, frr, c = cost.cost_curve(g, i, sc)
    ax.plot(thr, c, color=COLORS[name], label=name, lw=1.8)
    k = np.argmin(c); ax.plot(thr[k], c[k], "o", color=COLORS[name])
ax.set_yscale("symlog", linthresh=100); ax.set_xlim(0.3, 1.0)
ax.set_xlabel("decision threshold"); ax.set_ylabel("expected cost / day")
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
""")

md("""
RevoPrint's cost curve has a wide, flat bottom: there's a broad range of thresholds where it lets almost nobody in and rejects almost no one. For the other two the good region is narrower, so the choice of threshold matters more.

### How sensitive is this to the cost assumptions?

The 1000 : 2 ratio is a guess. A bank would care far more about fraud; a gym door far less. So sweep the cost of a false accept and see how the cheapest achievable daily cost moves.
""")

code("""
fa_costs = np.logspace(0, 5, 21)
sweep = []
for fa in fa_costs:
    s = cost.Scenario(cost_false_accept=float(fa))
    for name, (g, i) in scores.items():
        thr, far, frr, c = cost.cost_curve(g, i, s)
        k = int(np.argmin(c))
        sweep.append({"false accept cost": fa, "system": name, "min cost / day": c[k], "threshold": thr[k]})
sweep = pd.DataFrame(sweep)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for name, d in sweep.groupby("system"):
    axes[0].plot(d["false accept cost"], d["min cost / day"], color=COLORS[name], label=name, lw=1.8)
    axes[1].plot(d["false accept cost"], d["threshold"], color=COLORS[name], label=name, lw=1.8)
axes[0].set_xscale("log"); axes[0].set_yscale("symlog", linthresh=10)
axes[0].set_ylabel("lowest possible cost / day"); axes[1].set_xscale("log"); axes[1].set_ylabel("best threshold")
for ax in axes:
    ax.set_xlabel("cost of one false accept (false reject = 2)"); ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False); plt.tight_layout(); plt.show()

sweep.pivot(index="false accept cost", columns="system", values="min cost / day").iloc[::4]
""")

md("""
## 5. Where do the errors come from?

The clean test is too easy to learn much from, so this section uses the hardest condition: half of each probe print cut away. To compare systems fairly, each one is set to the same false accept rate (0.1%) and we look at how many real users it then rejects.
""")

code("""
fixed = []
for name, f in FILES.items():
    # robustness score files are not committed; use the cost table computed from them instead
    pts = {p["operating_point"]: p for p in a["cost"]["partial_0.5"][f]}
    fixed.append({"system": name, "real users rejected at FAR 0.1%": pts["FAR <= 0.001"]["frr"],
                  "real users rejected at FAR 0.01%": pts["FAR <= 0.0001"]["frr"]})
pd.DataFrame(fixed).set_index("system").style.format("{:.1%}")
""")

md("""
With half the print missing, RevoPrint rejects 4.7% of real users at a 0.1% false accept rate, against 5.3% for the raw embeddings and 13.9% for BioHashing. BioHashing's sign quantization throws away the information a damaged print still carries.

Does it depend on the type or strength of the alteration? The breakdown below uses each system's own cost-optimal threshold from the clean test, the way a deployed system would behave if prints suddenly got worse. (Because the thresholds differ, this table shows how each deployed system degrades; the fixed-FAR table above is the one for comparing them.)
""")

code("""
by_level = pd.read_csv("results/analysis/partial_0.5_by_level.csv").set_index("level")
by_alt = pd.read_csv("results/analysis/partial_0.5_by_alteration.csv").set_index("alteration")
frr_cols = [c for c in by_level.columns if c.endswith("FRR")]
display(by_level[["probes"] + frr_cols].style.format({c: "{:.1%}" for c in frr_cols}))
display(by_alt[["probes"] + frr_cols].style.format({c: "{:.1%}" for c in frr_cols}))
""")

md("""
Harder alterations hurt every system, but the alteration *type* barely matters once half the print is gone: what's missing dominates what was edited.

### Which impostors get closest?

Each impostor comparison pairs a probe with someone else's enrolled finger. Some of those "someone else" fingers actually belong to the same person (their left index against their own left middle, say). Joining the scores with the image metadata shows whether that matters.
""")

code("""
pairs = np.load("results/scores/pairs.npz")
images = pd.read_csv("results/test_images.csv")
imp = ~pairs["genuine"]
df = pd.DataFrame({"probe": pairs["probe_image"][imp], "enrolled": pairs["enroll_image"][imp],
                   "RevoPrint": scores["RevoPrint"][1], "Raw CNN": scores["Raw CNN"][1]})
df["same person"] = images.loc[df.probe, "subject"].values == images.loc[df.enrolled, "subject"].values

thr = a["cost"]["clean"]["neural_stolen"][-1]["threshold"]     # RevoPrint's cost-optimal threshold
summary = df.groupby("same person").agg(
    pairs=("RevoPrint", "size"), mean_score=("RevoPrint", "mean"),
    p99_9=("RevoPrint", lambda x: x.quantile(0.999)),
    accepted=("RevoPrint", lambda x: (x >= thr).mean()))
top = df.nlargest(200, "RevoPrint")
print(f"share of same-person pairs: {df['same person'].mean():.2%} of all impostor pairs, "
      f"{top['same person'].mean():.0%} of the 200 highest-scoring ones")
summary.style.format({"mean_score": "{:.3f}", "p99_9": "{:.3f}", "accepted": "{:.3%}"})
""")

md("""
Fingers of the same person are noticeably more alike than fingers of strangers: their mean score is about six times higher and they would be accepted roughly 60 times as often. They are under 1% of impostor pairs but about a fifth of the top 200. For verification that's mostly harmless (it's the same person), but it's worth knowing for identification or for anyone who enrolls several fingers.

The single highest impostor score (0.993) is `219__M_Left_little_finger_CR` against subject 64's left little finger, and the raw embeddings agree (0.988). Nothing else comes close (the next one is 0.80), so this is most likely a duplicated image in SOCOFing rather than a model failure.

## 6. Ablation: which parts of the protector matter?

Four versions of the protector were retrained from scratch with 20 epochs each (`python -m src.ablation`), switching parts off one at a time.
""")

code("""
ab = json.load(open("results/ablation/ablation.json"))["variants"]
desc = {"concat": "key appended to input", "film": "+ key gates hidden units",
        "film_mix_no_adversary": "+ key mixing, no attacker in training", "full": "+ attacker in training (main model)"}
abl = pd.DataFrame([{
    "variant": desc.get(k, k), "EER %": v["eer"] * 100, "d′": v["dprime"]["value"],
    "cross-key similarity": v["cross_key_mean"], "D_sys": v["d_sys"],
    "attacker without key, rank-1": v["attacker_no_key"]["rank1"],
    "attacker with key, rank-1": v["attacker_with_key"]["rank1"]} for k, v in ab.items()]).set_index("variant")
abl.style.format({"EER %": "{:.3f}", "d′": "{:.2f}", "cross-key similarity": "{:+.3f}", "D_sys": "{:.3f}",
                  "attacker without key, rank-1": "{:.2%}", "attacker with key, rank-1": "{:.2%}"})
""")

md("""
* **Appending the key isn't enough.** The network learns to mostly ignore it: templates of the same finger under different keys stay linked (D_sys 0.51), and an attacker without the key identifies the finger 99.75% of the time.
* **Key gating helps but doesn't finish the job.** Linkability halves and the keyless attacker drops to 35%, which is still far above chance (0.08%).
* **Key mixing is what does the work.** Adding it brings linkability to the noise floor, the keyless attacker to chance, and also gives the best accuracy (d′ 10.8).
* **The attacker during training added nothing measurable** on top of key mixing: the last two rows are identical within their intervals. Once the mixing makes keyless inversion hopeless, the adversarial loss has nothing left to push against. It's kept in the main model because it costs nothing, but the honest conclusion is that the security comes from the mixing.
* Every variant falls to an attacker who also has the key (99%+), as expected.
""")

md("""
## 7. Would it hold up in production?

Three checks a deployment would need: is it fair across groups, can its scores be read as probabilities, and how would you safely roll out a threshold change? (Full reports: `results/FAIRNESS.md`, `results/CALIBRATION.md`, `results/AB_TEST.md`.)

### Fairness

Each group is measured at the one threshold everyone shares. The bootstrap resamples *people*, and p-values are Holm-adjusted because there are many tests.
""")

code("""
fair = json.load(open("results/fairness/fairness.json"))["conditions"]["clean"]
tests = pd.DataFrame(fair["tests"])
tests["metric"] = tests["metric"].map({"frr": "FRR", "dprime": "d′"})
tests.set_index(["comparison", "metric"])[["difference", "low", "high", "p_value", "p_holm"]]
""")

md("""
No gender gap (d′ difference +0.00, interval −0.21 to +0.22). The one real pattern is by finger: thumbs are separated better than other fingers and ring fingers worse, both significant after correction. That fits the physics: a thumb has the largest print area, so there is more ridge detail to match.

### Calibration

A cosine score isn't a probability. Calibrators are fitted with person-level cross-validation; Cllr is the forensic-biometrics cost (0 = perfect, 1 = no information).
""")

code("""
cal = json.load(open("results/calibration/calibration.json"))
rows = [{"calibration": m, "Cllr": v["cllr"], "ECE": v["ece"], "Brier": v["brier"]}
        for m, v in cal["conditions"]["clean"]["neural_stolen"]["methods"].items()]
display(pd.DataFrame(rows).set_index("calibration"))
pd.DataFrame(cal["threshold_cv"]).T[["threshold_mean", "threshold_sd", "false_accepts", "false_rejects", "cost_per_day"]]
""")

md("""
* Reading the score as a probability is badly wrong (Cllr above 2, worse than no information). Both calibrators fix it on average.
* But the threshold lives in the far tail of the impostor scores, and there **Platt scaling is wrong**: its logistic curve underestimates impostor risk at mid-range scores, so the threshold it implies lets in about 6× more impostors on held-out people. Isotonic regression follows the tail.
* The out-of-sample check also shows the cost from section 4 was optimistic: a threshold tuned and measured on the same comparisons looks cheaper (190 a day) than it is on new people (about 350 a day).

### A/B test on simulated login traffic

10,000 simulated users log in for 28 days; every score is drawn from the real test comparisons of the finger that user is assigned. From day 15, half the users get the looser, cost-optimal threshold. The log is a SQLite database queried with the SQL files in `sql/`.
""")

code("""
ab = json.load(open("results/ab_test/ab_test.json"))
res_rows = [("per session (naive)", ab["primary_session_level_naive"]), ("per user", ab["primary_user_level"]),
            ("per user + CUPED", ab["primary_cuped"])]
pd.DataFrame([{"analysis": n, "difference (pp)": 100 * r["diff"], "95% low": 100 * r["low"],
               "95% high": 100 * r["high"], "p": r["p_value"]} for n, r in res_rows]).set_index("analysis")
""")

code("""
print(f"A/A false-positive rate over {ab['aa']['reshuffles']} reshuffles: {ab['aa']['false_positive_rate']:.1%}")
print(f"CUPED variance reduction: {ab['cuped_variance_reduction']:.0%}")
print(f"impostor sessions that got in (control / treatment): "
      f"{ab['guardrail']['online']['control']['successes']} / {ab['guardrail']['online']['treatment']['successes']}")
print(f"net value of the change: {ab['decision']['net_per_day']:+,.0f} per day at 1M logins")
""")

md("""
* **Unit of analysis matters.** Users were randomised, so a user's logins are one correlated unit. Treating every login as independent gives an interval about 1.7× too narrow.
* **CUPED** uses each user's pre-experiment failure rate to remove about half the variance, for a tighter estimate on the same data.
* **The guardrail can't be tested online.** Impostors get in about once per 10,000 attempts, so a few hundred impostor sessions show nothing. That risk has to come from the offline evaluation, which is why the decision combines the online effect (fewer retries) with the offline FAR (more impostors) in money terms.
* **Caveat:** the worn-sensor users' scores come from the half-print test when those score files are present, otherwise from a labelled synthetic degradation (see the report header).
""")

md("""
## 8. The security side

Accuracy is only half the job. The point of RevoPrint is that a leaked template should be useless and replaceable. Numbers from `results/metrics/`:
""")

code("""
m = {k: json.load(open(f"results/metrics/{k}.json")) for k in ("revocability", "unlinkability", "irreversibility")}
rev, unl, irr = m["revocability"], m["unlinkability"], m["irreversibility"]
security = pd.DataFrame({
    "BioHashing": {
        "old template accepted after re-keying": rev["biohash"]["old_template_accept_rate"],
        "old vs new template similarity": rev["biohash"]["old_vs_new_mean"],
        "linkability D_sys (0 = none)": unl["biohash"]["d_sys"],
        "keyless attacker: rank-1 identification": irr["biohash"]["rank1_identification"],
    },
    "RevoPrint": {
        "old template accepted after re-keying": rev["neural"]["old_template_accept_rate"],
        "old vs new template similarity": rev["neural"]["old_vs_new_mean"],
        "linkability D_sys (0 = none)": unl["neural"]["d_sys"],
        "keyless attacker: rank-1 identification": irr["neural"]["rank1_identification"],
    }})
print(f"D_sys you'd get from pure noise at this sample size: about {unl['neural']['d_sys_floor']:.3f}")
print(f"rank-1 identification by chance: {irr['rank1_chance']:.4f}")
print(f"attacker who ALSO has the key: rank-1 {irr['neural_key']['rank1_identification']:.3f}, "
      f"cosine to the real embedding {irr['neural_key']['mean_cosine']:.3f}")
security
""")

md("""
Old templates are never accepted after a key change, the two templates of the same finger under different keys look like strangers (D_sys at the noise floor), and an attacker without the key does no better than chance at recovering who a template belongs to.

The last printed line is the honest limitation: an attacker who steals **both** the template and the key can invert it almost perfectly. RevoPrint protects the template, not the key.

## 9. Conclusions

* **Protection is free in accuracy terms on this data.** EERs of all three systems are at the test set's resolution floor (about 0.01%) and the paired tests can't tell them apart.
* **RevoPrint separates genuine from impostor scores much more clearly** (d′ 11.1 vs 9.5 for BioHashing and 8.2 for raw embeddings, all intervals tight and non-overlapping). That margin is what shows up as better robustness on damaged prints.
* **Threshold choice should come from costs, not the EER.** Under the 1000 : 2 scenario RevoPrint's cheapest threshold (≈ 0.67) lets in about 0.2 impostors a day and rejects nobody, for the lowest daily cost of the three. It stays the cheapest at every point of the cost sweep, from a false accept costing 1 to 100,000.
* **On damaged prints RevoPrint is clearly better than BioHashing** (4.7% vs 13.9% of real users rejected at a 0.1% false accept rate with half the print missing) and about level with the unprotected embeddings (4.7% vs 5.3% at 0.1%, 25.7% vs 25.3% at 0.01%).
* **The security comes from the key mixing step.** The ablation shows it's what removes linkability and keyless inversion; the adversarial training added nothing measurable on top of it.
* **It's fair across gender** (no measurable gap); thumbs match better and ring fingers worse.
* **Picking the threshold is a statistics problem in itself.** Platt-calibrated probabilities put it in the wrong place, and an in-sample cost estimate is optimistic. The A/B test shows that loosening it would cut first-try failures, mostly for worn sensors, while the impostor side has to be judged offline.
* **Limits:** SOCOFing's alterations are synthetic edits of one scan per finger, so these error rates are optimistic compared with real sensors. A person's other fingers score noticeably higher than strangers', and the dataset seems to contain at least one duplicated print.
""")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "language_info": {"name": "python"}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")
    if not args.no_run:
        subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=600", str(OUT)], check=True, cwd=ROOT / "notebooks")
        print("executed")


if __name__ == "__main__":
    main()
