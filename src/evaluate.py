"""Stage 3: evaluation of raw CNN, BioHashing and neural protection.

Stages (``--stages`` comma list, default ``all``):
  raw             EER/ROC of unprotected CNN embeddings
  biohash         BioHashing baseline (stolen-token and own-token impostors)
  neural          neural protection (stolen-key and own-key impostors)
  revocability    genuine vs old-template-vs-new-key vs impostor distributions
  unlinkability   mated vs non-mated cross-key scores + D_sys
  irreversibility fresh attackers trained from scratch to invert templates
  robustness      rotated (0-30 deg) and partial (30-50% missing) probes
  report          ROC plot + results/RESULTS.md from everything computed so far

Each stage writes ``<results_dir>/metrics/<stage>.json`` so stages can be run
separately (the Colab notebook does exactly that) and the report always
includes whatever exists.

Usage:
    python -m src.evaluate --stages raw
    python -m src.evaluate --smoke-test
"""
from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from . import plots
from .datasets import build_splits, enrollment_protocol, partial_print, rotate
from .losses import attacker_loss, reconstruction_cosine
from .metrics import d_sys, d_sys_floor, roc, summarize
from .protection import Attacker, biohash, bits_to_signed, hamming_similarity, keys_from_seeds, random_keys
from .train_encoder import embed_images, load_trained_encoder
from .train_protection import attacker_view, build_attacker, get_embedding_cache, load_trained_protector
from .utils import Timer, base_arg_parser, config_from_args, get_device, read_json, set_seed, write_json
from .verification import Pairs, cosine_scores, make_pairs, protected_scores, split_scores

# Bumped when a stage starts saving new files; the Colab notebook re-runs
# stages whose metrics file has an older schema.
SCHEMA = 2

ALL_STAGES = ["raw", "biohash", "neural", "revocability", "unlinkability", "irreversibility",
              "robustness", "report"]


class EvalContext:
    """Lazily loads everything the stages share (data, models, embeddings, keys)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.device = get_device(cfg.get("device"))
        self.results = Path(cfg["paths"]["results_dir"])
        (self.results / "metrics").mkdir(parents=True, exist_ok=True)
        (self.results / "scores").mkdir(parents=True, exist_ok=True)
        self.ev = cfg["evaluation"]
        self.n_bits = cfg["biohash"]["n_bits"]
        self.key_dim = cfg["protection"]["key_dim"]

    # ---------------- data & models ----------------
    @cached_property
    def splits(self):
        return build_splits(self.cfg)

    @cached_property
    def test(self):
        return self.splits["test"]

    @cached_property
    def protocol(self):
        return enrollment_protocol(self.test)

    @cached_property
    def encoder(self):
        return load_trained_encoder(self.cfg, self.device)

    @cached_property
    def protector(self):
        return load_trained_protector(self.cfg, self.device)

    def embed(self, transform: Optional[Callable] = None) -> torch.Tensor:
        return embed_images(self.encoder, self.test.images, self.device, self.ev["batch_size"],
                            transform=transform, amp=self.cfg["encoder"]["amp"])

    @cached_property
    def emb(self) -> torch.Tensor:
        with Timer("embedding test set"):
            return self.embed()

    @property
    def enroll_emb(self):
        return self.emb[self.protocol[0]]

    @property
    def probe_emb(self):
        return self.emb[self.protocol[1]]

    @cached_property
    def probe_labels(self):
        return self.test.labels[self.protocol[1]]

    @cached_property
    def pairs(self) -> Pairs:
        pairs = make_pairs(self.probe_labels, self.test.num_classes, self.ev["max_impostors"],
                           self.cfg["seed"])
        self.save_pair_metadata(pairs)
        return pairs

    def save_pair_metadata(self, pairs: Pairs) -> None:
        """Which images and fingers every score belongs to (for error analysis).

        scores/pairs.npz has one row per comparison, in the same order as the
        genuine-then-impostor scores of every scores/*.npz file.
        test_images.csv describes every test image.
        """
        import csv
        enroll_idx, probe_idx = self.protocol
        g, imp = pairs.genuine, ~pairs.genuine
        order = torch.cat([torch.nonzero(g).flatten(), torch.nonzero(imp).flatten()])
        np.savez_compressed(
            self.results / "scores" / "pairs.npz",
            probe_image=probe_idx[pairs.probe[order]].numpy(),
            enroll_image=enroll_idx[pairs.enroll[order]].numpy(),
            probe_identity=self.probe_labels[pairs.probe[order]].numpy(),
            enroll_identity=pairs.enroll[order].numpy(),
            genuine=pairs.genuine[order].numpy())
        enrolled = set(enroll_idx.tolist())
        with open(self.results / "test_images.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "file", "subject", "identity", "identity_id", "hand", "finger",
                        "alteration", "level", "enrolled"])
            for k, r in enumerate(self.test.records):
                _, hand, finger = r.identity.split("_", 2)
                w.writerow([k, Path(r.path).name, r.subject, r.identity,
                            self.test.id_to_label[r.identity], hand, finger, r.alteration,
                            r.level, int(k in enrolled)])
        summary = {name: {"images": len(ds), "identities": ds.num_classes,
                          "subjects": len({r.subject for r in ds.records})}
                   for name, ds in self.splits.items()}
        write_json(summary, self.results / "dataset_summary.json")

    # ---------------- keys ----------------
    @cached_property
    def seeds_old(self) -> List[int]:
        g = torch.Generator().manual_seed(self.cfg["seed"] + 11)
        return torch.randint(0, 2**62, (self.test.num_classes,), generator=g).tolist()

    @cached_property
    def seeds_new(self) -> List[int]:
        g = torch.Generator().manual_seed(self.cfg["seed"] + 22)
        return torch.randint(0, 2**62, (self.test.num_classes,), generator=g).tolist()

    @cached_property
    def keys_old(self):
        return keys_from_seeds(self.seeds_old, self.key_dim)

    @cached_property
    def keys_new(self):
        return keys_from_seeds(self.seeds_new, self.key_dim)

    # ---------------- scoring helpers ----------------
    def raw_scores(self, probe_emb=None):
        pe = self.probe_emb if probe_emb is None else probe_emb
        return cosine_scores(pe, self.enroll_emb, self.pairs)

    def biohash_scores(self, mode: str = "claimed", probe_emb=None):
        """mode: claimed (stolen token) | own (impostor uses own token)."""
        pe = self.probe_emb if probe_emb is None else probe_emb
        enroll_bits = biohash(self.enroll_emb, self.seeds_old, self.n_bits)
        key_ids = self.pairs.enroll if mode == "claimed" else self.probe_labels[self.pairs.probe]
        probe_bits = biohash(pe[self.pairs.probe], [self.seeds_old[i] for i in key_ids.tolist()],
                             self.n_bits)
        return hamming_similarity(probe_bits, enroll_bits[self.pairs.enroll])

    def neural_scores(self, mode: str = "claimed", probe_emb=None):
        pe = self.probe_emb if probe_emb is None else probe_emb
        return protected_scores(self.protector, pe, self.enroll_emb, self.keys_old, self.pairs,
                                self.probe_labels, mode, self.device)

    # ---------------- persistence ----------------
    def save_scores(self, name: str, scores: torch.Tensor, pairs: Optional[Pairs] = None):
        pairs = pairs or self.pairs
        g, i = split_scores(scores, pairs)
        np.savez_compressed(self.results / "scores" / f"{name}.npz",
                            genuine=g.numpy().astype(np.float32),
                            impostor=i.numpy().astype(np.float32))
        return g, i

    def load_scores(self, name: str):
        p = self.results / "scores" / f"{name}.npz"
        if not p.exists():
            return None
        d = np.load(p)
        return d["genuine"], d["impostor"]

    def save_metrics(self, stage: str, metrics: Dict):
        metrics = {"smoke_test": self.cfg.get("smoke_test", False), "schema": SCHEMA, **metrics}
        write_json(metrics, self.results / "metrics" / f"{stage}.json")
        print(f"[eval] {stage}: saved metrics")

    def metrics(self, stage: str) -> Optional[Dict]:
        return read_json(self.results / "metrics" / f"{stage}.json")

    def raw_threshold(self) -> float:
        m = self.metrics("raw") or stage_raw(self)
        return m["raw"]["threshold"]


# =========================================================================== #
# Stages
# =========================================================================== #
def stage_raw(ctx: EvalContext) -> Dict:
    g, i = ctx.save_scores("raw", ctx.raw_scores())
    m = {"raw": summarize(g, i)}
    ctx.save_metrics("raw", m)
    print(f"[eval] raw CNN EER {m['raw']['eer']:.4f}")
    return m


def stage_biohash(ctx: EvalContext) -> Dict:
    m = {}
    for mode, name in (("claimed", "biohash_stolen"), ("own", "biohash_own")):
        g, i = ctx.save_scores(name, ctx.biohash_scores(mode))
        m[name] = summarize(g, i)
        print(f"[eval] {name} EER {m[name]['eer']:.4f}")
    ctx.save_metrics("biohash", m)
    return m


def stage_neural(ctx: EvalContext) -> Dict:
    m = {}
    for mode, name in (("claimed", "neural_stolen"), ("own", "neural_own")):
        g, i = ctx.save_scores(name, ctx.neural_scores(mode))
        m[name] = summarize(g, i)
        print(f"[eval] {name} EER {m[name]['eer']:.4f}")
    ctx.save_metrics("neural", m)
    return m


def _genuine_pairs(ctx: EvalContext) -> Pairs:
    gp = ctx.pairs.genuine
    return Pairs(ctx.pairs.probe[gp], ctx.pairs.enroll[gp], ctx.pairs.genuine[gp])


def _cross_key(ctx: EvalContext, scheme: str, pairs: Pairs) -> torch.Tensor:
    """Enrollment template made with the OLD key vs probe template made with the
    probe owner's NEW key (after revocation / in another database)."""
    probe_owner = ctx.probe_labels[pairs.probe]
    if scheme == "biohash":
        e_bits = biohash(ctx.enroll_emb, ctx.seeds_old, ctx.n_bits)[pairs.enroll]
        p_bits = biohash(ctx.probe_emb[pairs.probe],
                         [ctx.seeds_new[i] for i in probe_owner.tolist()], ctx.n_bits)
        return hamming_similarity(p_bits, e_bits)
    prot, dev = ctx.protector, ctx.device
    with torch.no_grad():
        e_t = prot(ctx.enroll_emb.to(dev), ctx.keys_old.to(dev)).cpu()[pairs.enroll]
        out = []
        for s in range(0, len(pairs.probe), 16384):
            sl = slice(s, s + 16384)
            out.append(prot(ctx.probe_emb[pairs.probe[sl]].to(dev),
                            ctx.keys_new[probe_owner[sl]].to(dev)).cpu())
    return (torch.cat(out) * e_t).sum(1) if out else torch.empty(0)


def stage_revocability(ctx: EvalContext) -> Dict:
    """Is a leaked OLD template useless once the user is re-enrolled with a NEW key?"""
    gp = _genuine_pairs(ctx)
    m = {}
    for scheme, base in (("neural", "neural_stolen"), ("biohash", "biohash_stolen")):
        s = ctx.load_scores(base)
        if s is None:
            (stage_neural if scheme == "neural" else stage_biohash)(ctx)
            s = ctx.load_scores(base)
        gen, imp = s
        thr = summarize(gen, imp)["threshold"]
        old_new = _cross_key(ctx, scheme, gp).numpy()
        m[scheme] = {"genuine_mean": float(gen.mean()), "old_vs_new_mean": float(old_new.mean()),
                     "impostor_mean": float(imp.mean()), "threshold": thr,
                     "old_template_accept_rate": float((old_new >= thr).mean()),
                     "impostor_accept_rate": float((imp >= thr).mean()),
                     "genuine_accept_rate": float((gen >= thr).mean())}
        plots.plot_distributions(
            {"genuine (same key)": gen, "old template vs new key": old_new, "impostor": imp},
            ctx.results / f"revocability_{scheme}.png",
            f"Revocability - {'neural protection' if scheme == 'neural' else 'BioHashing'}",
            threshold=thr)
        print(f"[eval] revocability {scheme}: old-template accept rate "
              f"{m[scheme]['old_template_accept_rate']:.4f}")
    ctx.save_metrics("revocability", m)
    return m


def stage_unlinkability(ctx: EvalContext) -> Dict:
    """Can two templates from different keys be linked to the same finger?"""
    gp = _genuine_pairs(ctx)
    # non-mated: different fingers, different keys
    rng = torch.Generator().manual_seed(ctx.cfg["seed"] + 33)
    n = min(len(gp.probe) * 4, ctx.ev["max_impostors"])
    n_ids = ctx.test.num_classes
    probe = torch.randint(len(ctx.probe_labels), (n,), generator=rng)
    shift = torch.randint(1, max(n_ids, 2), (n,), generator=rng)
    nm = Pairs(probe, (ctx.probe_labels[probe] + shift) % n_ids, torch.zeros(n, dtype=torch.bool))
    m = {}
    for scheme in ("neural", "biohash"):
        mated = _cross_key(ctx, scheme, gp).numpy()
        non_mated = _cross_key(ctx, scheme, nm).numpy()
        m[scheme] = {"d_sys": d_sys(mated, non_mated),
                     "d_sys_floor": d_sys_floor(mated, non_mated, ctx.cfg["seed"]),
                     "mated_mean": float(mated.mean()),
                     "non_mated_mean": float(non_mated.mean())}
        plots.plot_distributions({"mated (same finger, different keys)": mated,
                                  "non-mated (different fingers & keys)": non_mated},
                                 ctx.results / f"unlinkability_{scheme}.png",
                                 f"Unlinkability - {scheme} (D_sys = {m[scheme]['d_sys']:.3f})")
        print(f"[eval] unlinkability {scheme}: D_sys {m[scheme]['d_sys']:.4f}")
    ctx.save_metrics("unlinkability", m)
    return m


def _train_fresh_attacker(ctx: EvalContext, kind: str) -> Attacker:
    """Train a NEW attacker from scratch on TRAIN-identity templates.

    kind: neural (template only) | neural_key (template + stolen key) |
          biohash (bit string only).
    """
    cfg, dev, ev = ctx.cfg, ctx.device, ctx.ev
    cache = get_embedding_cache(cfg, dev, ctx.splits)
    emb = cache["train_emb"]
    emb_dim = emb.shape[1]
    if kind == "biohash":
        p = cfg["protection"]
        att = Attacker(ctx.n_bits, emb_dim, p["attacker_hidden_dim"], p["attacker_layers"]).to(dev)
    else:
        att = build_attacker(cfg, emb_dim, use_key=(kind == "neural_key")).to(dev)
    opt = torch.optim.AdamW(att.parameters(), lr=cfg["protection"]["attacker_lr"], weight_decay=1e-4)
    total = ev["attacker_epochs"] * ev["attacker_steps_per_epoch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    g = torch.Generator().manual_seed(cfg["seed"] + 44)
    prot = ctx.protector if kind != "biohash" else None
    for step in range(total):
        idx = torch.randint(len(emb), (ev["attacker_batch_size"],), generator=g)
        e = emb[idx].float()
        with torch.no_grad():
            if kind == "biohash":
                seed = int(torch.randint(0, 2**62, (1,), generator=g))
                inp, key = bits_to_signed(biohash(e, seed, ctx.n_bits)).to(dev), None
            else:
                # every sample has its own random key (the attacker never knows it
                # unless kind == neural_key)
                key = random_keys(len(idx), ctx.key_dim, generator=g).to(dev)
                inp = prot(e.to(dev), key)
                if kind == "neural_key":
                    inp = attacker_view(prot, inp, key)
        pred = att(inp, key) if kind == "neural_key" else att(inp)
        loss = attacker_loss(pred, e.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return att.eval()


def stage_irreversibility(ctx: EvalContext) -> Dict:
    """Fresh attackers try to reconstruct the CNN embedding from leaked templates."""
    thr = ctx.raw_threshold()
    dev = ctx.device
    e_true = ctx.enroll_emb
    m, recs = {}, {}
    for kind in ("neural", "neural_key", "biohash"):
        with Timer(f"fresh attacker ({kind})"):
            att = _train_fresh_attacker(ctx, kind)
        with torch.no_grad():
            if kind == "biohash":
                inp = bits_to_signed(biohash(e_true, ctx.seeds_old, ctx.n_bits)).to(dev)
                rec = att(inp)
            else:
                t = ctx.protector(e_true.to(dev), ctx.keys_old.to(dev))
                k = ctx.keys_old.to(dev)
                rec = (att(attacker_view(ctx.protector, t, k), k) if kind == "neural_key"
                       else att(t))
        cos = reconstruction_cosine(rec.cpu(), e_true).numpy()
        recs[kind] = cos
        # reference-free: is the reconstruction closest to ITS OWN finger in the gallery?
        rank1 = (rec.cpu() @ e_true.t()).argmax(1).eq(torch.arange(len(e_true))).float().mean().item()
        m[kind] = {"mean_cosine": float(cos.mean()), "std_cosine": float(cos.std()),
                   "rank1_identification": rank1,
                   # would the reconstructed embedding be ACCEPTED by the raw system?
                   "attack_success_rate": float((cos >= thr).mean())}
        print(f"[eval] attacker {kind}: mean cos {cos.mean():+.3f} success {m[kind]['attack_success_rate']:.3f}")
    m["raw_threshold"] = thr
    m["rank1_chance"] = 1.0 / len(e_true)
    raw = ctx.metrics("raw")
    m["reference_impostor_cosine"] = raw["raw"]["impostor_mean"] if raw else None
    plots.plot_distributions({"neural (no key)": recs["neural"], "neural (stolen key)": recs["neural_key"],
                              "BioHash (no key)": recs["biohash"]},
                             ctx.results / "irreversibility.png",
                             "Fresh attacker: cosine(reconstruction, true embedding)",
                             xlabel="Cosine similarity", threshold=thr)
    ctx.save_metrics("irreversibility", m)
    return m


def stage_robustness(ctx: EvalContext) -> Dict:
    """EER when probes are rotated or partial (enrollment stays clean)."""
    probe_idx = ctx.protocol[1]
    gen = torch.Generator().manual_seed(ctx.cfg["seed"] + 55)
    conditions = [("rotation", d, (lambda x, d=d: rotate(x, d))) for d in ctx.ev["rotations"]]
    conditions += [("partial", k, (lambda x, k=k: partial_print(x, k, gen)))
                   for k in ctx.ev["partial_keep"]]
    rows = []
    for kind, val, tf in conditions:
        pe = ctx.embed(tf)[probe_idx]
        row = {"condition": kind, "value": val}
        for name, fn in (("raw", lambda: ctx.raw_scores(pe)),
                         ("biohash", lambda: ctx.biohash_scores("claimed", pe)),
                         ("neural", lambda: ctx.neural_scores("claimed", pe))):
            g, i = ctx.save_scores(f"robust_{kind}_{val}_{name}", fn())
            row[name] = summarize(g, i)["eer"]
        rows.append(row)
        print(f"[eval] robustness {kind}={val}: raw {row['raw']:.4f} "
              f"biohash {row['biohash']:.4f} neural {row['neural']:.4f}")
    for kind, xlabel, fname in (("rotation", "Probe rotation (degrees)", "robustness_rotation.png"),
                                ("partial", "Fraction of print missing", "robustness_partial.png")):
        rs = [r for r in rows if r["condition"] == kind]
        xs = [r["value"] if kind == "rotation" else 1 - r["value"] for r in rs]
        plots.plot_lines(xs, {"raw CNN": ([r["raw"] for r in rs], plots.SCHEME_COLOR["raw"]),
                              "BioHashing": ([r["biohash"] for r in rs], plots.SCHEME_COLOR["biohash"]),
                              "neural protection": ([r["neural"] for r in rs], plots.SCHEME_COLOR["neural"])},
                         ctx.results / fname, f"Robustness: EER vs {kind}", xlabel)
    m = {"rows": rows}
    ctx.save_metrics("robustness", m)
    return m


# =========================================================================== #
# Report
# =========================================================================== #
def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.2f}%"


def _f(x) -> str:
    return "n/a" if x is None else f"{x:+.3f}"


def stage_report(ctx: EvalContext) -> str:
    curves = {}
    for name, label, scheme in (("raw", "Raw CNN (unprotected)", "raw"),
                                ("biohash_stolen", "BioHashing (stolen token)", "biohash"),
                                ("neural_stolen", "Neural protection (stolen key)", "neural")):
        s = ctx.load_scores(name)
        if s is not None:
            far, tar, _ = roc(*s)
            curves[label] = (far, tar, plots.SCHEME_COLOR[scheme], summarize(*s)["eer"])
    if curves:
        plots.plot_roc(curves, ctx.results / "roc.png")

    L: List[str] = ["# RevoPrint results", ""]
    if ctx.cfg.get("smoke_test"):
        L += ["> Smoke test on synthetic data. These numbers don't mean anything, "
              "they only show the pipeline runs.", ""]
    L += ["Test fingers come from people not seen in training. Each finger is enrolled with its "
          "real scan and probed with its altered scans.", ""]

    ver = {**(ctx.metrics("raw") or {}), **(ctx.metrics("biohash") or {}), **(ctx.metrics("neural") or {})}
    rows = [("Raw CNN embedding (unprotected)", "raw"),
            ("BioHashing - stolen token (impostor uses victim's key)", "biohash_stolen"),
            ("BioHashing - own token (impostor uses own key)", "biohash_own"),
            ("Neural protection - stolen key (main result)", "neural_stolen"),
            ("Neural protection - own key", "neural_own")]
    L += ["## 1. Verification accuracy", "",
          "| Scheme | EER | TAR @ FAR=1% | TAR @ FAR=0.1% |", "|---|---|---|---|"]
    for label, key in rows:
        if key in ver and isinstance(ver[key], dict):
            v = ver[key]
            L.append(f"| {label} | {_pct(v['eer'])} | {_pct(v['tar@far=1e-2'])} | {_pct(v['tar@far=1e-3'])} |")
    L += ["", "![ROC](roc.png)", ""]

    rev = ctx.metrics("revocability")
    if rev:
        L += ["## 2. Revocability", "",
              "After a breach the user gets a new key and re-enrolls. These are the scores of the "
              "leaked old template against the new one.", "",
              "| Scheme | genuine mean | old-vs-new mean | impostor mean | old template accepted |",
              "|---|---|---|---|---|"]
        for s in ("neural", "biohash"):
            if s in rev:
                r = rev[s]
                L.append(f"| {s} | {r['genuine_mean']:.3f} | {r['old_vs_new_mean']:.3f} | "
                         f"{r['impostor_mean']:.3f} | {_pct(r['old_template_accept_rate'])} |")
        L += ["", "![revocability](revocability_neural.png) ![revocability](revocability_biohash.png)", ""]

    unl = ctx.metrics("unlinkability")
    if unl:
        L += ["## 3. Unlinkability", "",
              "D_sys (Gomez-Barrero et al. 2017) goes from 0 (can't be linked) to 1 (fully linkable). "
              "The floor is D_sys with shuffled labels, which is roughly what the estimator gives for a "
              "perfectly unlinkable system with this many samples.", "",
              "| Scheme | D_sys | estimator floor | mated mean | non-mated mean |", "|---|---|---|---|---|"]
        for s in ("neural", "biohash"):
            if s in unl:
                u = unl[s]
                L.append(f"| {s} | {u['d_sys']:.3f} | {u.get('d_sys_floor', float('nan')):.3f} | "
                         f"{u['mated_mean']:.3f} | {u['non_mated_mean']:.3f} |")
        L += ["", "![unlinkability](unlinkability_neural.png)", ""]

    irr = ctx.metrics("irreversibility")
    if irr:
        L += ["## 4. Irreversibility", "",
              "A new attacker network is trained from scratch on templates of training fingers, then "
              "tries to rebuild the embeddings of test fingers from their templates. Success means the "
              "reconstruction would pass the unprotected system "
              f"(cosine of at least {irr['raw_threshold']:.3f}). Rank-1 means the reconstruction is "
              "closer to its own finger than to any other enrolled finger "
              f"(chance is {_pct(irr.get('rank1_chance'))}).", "",
              "| Attacker | mean cosine | attack success rate | rank-1 identification |", "|---|---|---|---|"]
        for k, label in (("neural", "Neural template, key unknown"),
                         ("neural_key", "Neural template + stolen key"),
                         ("biohash", "BioHash bits, key unknown")):
            if k in irr:
                L.append(f"| {label} | {_f(irr[k]['mean_cosine'])} | {_pct(irr[k]['attack_success_rate'])} | "
                         f"{_pct(irr[k].get('rank1_identification'))} |")
        if irr.get("reference_impostor_cosine") is not None:
            L += ["", f"For reference, two different fingers have an average cosine of "
                      f"{irr['reference_impostor_cosine']:+.3f}."]
        L += ["", "![irreversibility](irreversibility.png)", ""]

    rob = ctx.metrics("robustness")
    if rob:
        L += ["## 5. Robustness (EER)", "", "| Probe condition | Raw CNN | BioHashing | Neural |",
              "|---|---|---|---|"]
        for r in rob["rows"]:
            cond = (f"rotated {r['value']} deg" if r["condition"] == "rotation"
                    else f"partial, {round(100 * (1 - r['value']))}% missing")
            L.append(f"| {cond} | {_pct(r['raw'])} | {_pct(r['biohash'])} | {_pct(r['neural'])} |")
        L += ["", "![rotation](robustness_rotation.png) ![partial](robustness_partial.png)", ""]

    text = "\n".join(L) + "\n"
    (ctx.results / "RESULTS.md").write_text(text, encoding="utf-8")
    print(f"[eval] wrote {ctx.results / 'RESULTS.md'}")
    return text


STAGES = {"raw": stage_raw, "biohash": stage_biohash, "neural": stage_neural,
          "revocability": stage_revocability, "unlinkability": stage_unlinkability,
          "irreversibility": stage_irreversibility, "robustness": stage_robustness,
          "report": stage_report}


def run(cfg: dict, stages: List[str]) -> None:
    set_seed(cfg["seed"])
    ctx = EvalContext(cfg)
    for s in stages:
        with Timer(f"eval stage '{s}'"):
            STAGES[s](ctx)


def main() -> None:
    ap = base_arg_parser(__doc__)
    ap.add_argument("--stages", default="all", help=f"comma list of {ALL_STAGES} or 'all'")
    args = ap.parse_args()
    cfg = config_from_args(args)
    stages = ALL_STAGES if args.stages == "all" else [s.strip() for s in args.stages.split(",")]
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f"unknown stage(s): {sorted(unknown)}; choose from {ALL_STAGES}")
    run(cfg, stages)


if __name__ == "__main__":
    main()
