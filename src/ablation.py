"""Ablation study: which parts of the protector actually matter?

Each variant in ``config.yaml -> ablation.variants`` is a set of overrides for
the ``protection`` section. Every variant is trained from scratch for
``ablation.epochs`` epochs (fewer than the main model, so it fits in one Colab
session) on the same cached embeddings, then scored on the test set for:

* accuracy with the key stolen (EER, d′ with a bootstrap interval)
* unlinkability (D_sys between templates of the same finger under two keys)
* irreversibility (a fresh attacker without the key, and one with it)

Everything is logged to MLflow (if enabled) and summarised in
``<results_dir>/ablation/ABLATION.md`` and ``ablation.json``.

    python -m src.ablation [--smoke-test] [--only key_gated,full]

Checkpoints go to ``<out_dir>/ablation/<variant>/`` and each variant's metrics
to ``<results_dir>/ablation/<variant>.json``; finished variants are skipped,
so the run can be interrupted and restarted.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from . import stats, tracking
from .evaluate import EvalContext, _cross_key, _genuine_pairs, _train_fresh_attacker
from .losses import reconstruction_cosine
from .metrics import d_sys, d_sys_floor, eer
from .train_protection import attacker_view, train as train_protector
from .utils import (Timer, base_arg_parser, config_from_args, get_device, read_json, set_seed,
                    write_json)
from .verification import Pairs, split_scores

# filled in once from the first variant's context, then reused, so the test set
# is embedded only once for the whole study
SHARED = ("splits", "test", "protocol", "encoder", "emb", "enroll_emb", "probe_emb",
          "probe_labels", "pairs", "seeds_old", "seeds_new", "keys_old", "keys_new")


def variant_cfg(cfg: dict, name: str, overrides: Dict) -> dict:
    v = copy.deepcopy(cfg)
    v["protection"].update(overrides)
    v["protection"]["epochs"] = cfg["ablation"]["epochs"]
    v["protection"]["run_name"] = f"ablation/{name}"
    v["protection"]["adv_warmup_epochs"] = min(v["protection"]["adv_warmup_epochs"],
                                               max(1, cfg["ablation"]["epochs"] // 6))
    v["evaluation"]["attacker_epochs"] = cfg["ablation"].get(
        "attacker_epochs", cfg["evaluation"]["attacker_epochs"])
    v["paths"]["results_dir"] = str(Path(cfg["paths"]["results_dir"]) / "ablation" / name)
    return v


def _context(cfg: dict, shared: Dict) -> EvalContext:
    ctx = EvalContext.__new__(EvalContext)       # skip the score folders a variant doesn't use
    ctx.cfg, ctx.device = cfg, get_device(cfg.get("device"))
    ctx.results = Path(cfg["paths"]["results_dir"])
    ctx.ev, ctx.n_bits = cfg["evaluation"], cfg["biohash"]["n_bits"]
    ctx.key_dim = cfg["protection"]["key_dim"]
    ctx.__dict__.update(shared)
    return ctx


def _attack(ctx: EvalContext, kind: str, thr: float) -> Dict[str, float]:
    att = _train_fresh_attacker(ctx, kind)
    dev, e_true = ctx.device, ctx.enroll_emb
    with torch.no_grad():
        k = ctx.keys_old.to(dev)
        t = ctx.protector(e_true.to(dev), k)
        rec = att(attacker_view(ctx.protector, t, k), k) if kind == "neural_key" else att(t)
    cos = reconstruction_cosine(rec.cpu(), e_true).numpy()
    rank1 = (rec.cpu() @ e_true.t()).argmax(1).eq(torch.arange(len(e_true))).float().mean().item()
    return {"mean_cosine": float(cos.mean()), "rank1": rank1,
            "success_rate": float((cos >= thr).mean())}


def evaluate_variant(ctx: EvalContext, n_boot: int, raw_thr: float) -> Dict:
    seed = ctx.cfg["seed"]
    scores = ctx.neural_scores("claimed")
    g, i = (x.numpy() for x in split_scores(scores, ctx.pairs))
    dp = stats.bootstrap("dprime", g, i, n_boot=n_boot, seed=seed)
    out = {"eer": eer(g, i)[0],
           "dprime": dp.as_dict(), "genuine_mean": float(g.mean()), "impostor_mean": float(i.mean())}

    gp = _genuine_pairs(ctx)
    rng = torch.Generator().manual_seed(seed + 33)
    n = min(len(gp.probe) * 4, ctx.ev["max_impostors"])
    n_ids = ctx.test.num_classes
    probe = torch.randint(len(ctx.probe_labels), (n,), generator=rng)
    shift = torch.randint(1, max(n_ids, 2), (n,), generator=rng)
    nm = Pairs(probe, (ctx.probe_labels[probe] + shift) % n_ids, torch.zeros(n, dtype=torch.bool))
    mated, non_mated = _cross_key(ctx, "neural", gp).numpy(), _cross_key(ctx, "neural", nm).numpy()
    out["d_sys"] = d_sys(mated, non_mated)
    out["d_sys_floor"] = d_sys_floor(mated, non_mated, seed)
    out["cross_key_mean"] = float(mated.mean())

    with Timer("fresh attacker (no key)"):
        out["attacker_no_key"] = _attack(ctx, "neural", raw_thr)
    with Timer("fresh attacker (stolen key)"):
        out["attacker_with_key"] = _attack(ctx, "neural_key", raw_thr)
    return out


def run(cfg: dict, only: List[str] | None = None) -> Dict:
    set_seed(cfg["seed"])
    ab = cfg["ablation"]
    res_root = Path(cfg["paths"]["results_dir"]) / "ablation"
    res_root.mkdir(parents=True, exist_ok=True)
    n_boot = cfg.get("analysis", {}).get("n_boot", 1000)
    variants = {k: v for k, v in ab["variants"].items() if not only or k in only}
    shared: Dict = {}
    results = {}
    for name, overrides in variants.items():
        out_json = res_root / f"{name}.json"
        done = read_json(out_json)
        if done:
            print(f"[ablation] {name}: already done, skipping")
            results[name] = done
            continue
        vcfg = variant_cfg(cfg, name, overrides or {})
        with Timer(f"ablation '{name}' training"):
            summary = train_protector(vcfg)
        ctx = _context(vcfg, shared)
        if not shared:
            base = EvalContext(cfg)                   # main results dir: raw threshold, test embeddings
            raw_thr = base.raw_threshold()
            shared.update({k: getattr(base, k) for k in SHARED})
            shared["_raw_thr"] = raw_thr
            ctx.__dict__.update({k: shared[k] for k in SHARED})
        with Timer(f"ablation '{name}' evaluation"):
            m = evaluate_variant(ctx, n_boot, shared["_raw_thr"])
        m["overrides"] = overrides or {}
        m["val_eer"] = summary.get("final", {}).get("val_eer")
        m["epochs"] = vcfg["protection"]["epochs"]
        write_json(m, out_json)
        results[name] = m
        with tracking.run(vcfg, "revoprint-ablation", name) as tr:
            tr.set_tags({"variant": name, "smoke_test": cfg.get("smoke_test", False)})
            tr.log_params({"protection": vcfg["protection"]})
            tr.log_metrics({k: v for k, v in m.items() if k not in ("overrides",)})
        print(f"[ablation] {name}: EER {m['eer']:.4%} d′ {m['dprime']['value']:.2f} "
              f"D_sys {m['d_sys']:.3f} attacker rank-1 {m['attacker_no_key']['rank1']:.4f}")

    write_json({"epochs": ab["epochs"], "variants": results}, res_root / "ablation.json")
    (res_root / "ABLATION.md").write_text(report(results, ab, shared.get("test")), encoding="utf-8")
    print(f"[ablation] wrote {res_root / 'ABLATION.md'}")
    return results


def report(results: Dict, ab: Dict, test=None) -> str:
    L = ["# Ablation study", "",
         f"Each variant was trained from scratch for {ab['epochs']} epoch{'s' if ab['epochs'] != 1 else ''} on the same embeddings "
         "and tested on the same comparisons. Accuracy is with the key stolen. The fresh attackers "
         "are new networks trained after the protector is frozen, so they never took part in training.", "",
         "| Variant | Changes | EER | d′ (95% CI) | Cross-key similarity | D_sys (floor) | "
         "Attacker, no key: rank-1 | Attacker, with key: rank-1 |",
         "|---|---|---|---|---|---|---|---|"]
    for name, m in results.items():
        ch = ", ".join(f"{k}={v}" for k, v in m.get("overrides", {}).items()) or "none (main model)"
        d = m["dprime"]
        L.append(f"| {name} | {ch} | {m['eer']:.3%} | {d['value']:.2f} ({d['low']:.2f} – {d['high']:.2f}) | "
                 f"{m['cross_key_mean']:+.3f} | {m['d_sys']:.3f} ({m['d_sys_floor']:.3f}) | "
                 f"{m['attacker_no_key']['rank1']:.2%} | {m['attacker_with_key']['rank1']:.2%} |")
    L += ["", "How to read it:", "",
          "* **Cross-key similarity** near 0 means two templates of the same finger made with different "
          "keys look unrelated (that's what makes re-keying work). D_sys close to its floor means "
          "they can't be linked at all.",
          "* **Rank-1** is how often an attacker's reconstruction is closest to the right finger out of "
          "the whole test gallery. Chance level is 1 / number of test fingers.",
          "* An attacker who has the key as well as the template is expected to win against every "
          "variant; it's listed to show how much the key alone protects."]
    if test is not None:
        L.append(f"* Chance rank-1 here: {1 / test.num_classes:.2%}.")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = base_arg_parser(__doc__)
    ap.add_argument("--only", default="", help="comma list of variant names")
    args = ap.parse_args()
    cfg = config_from_args(args)
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    with Timer("ablation study"):
        run(cfg, only)


if __name__ == "__main__":
    main()
