"""Stage 2: adversarial training of the protection network vs. an attacker.

1. The trained encoder embeds every train/val image once (plus ``aug_views``
   augmented copies of each train image) -> cached in
   ``<out_dir>/protection/emb_cache.pt``. Protection training then works on
   512-d vectors only, which makes it fast.
2. Min-max game, per step:
     * attacker  : min  1 - cos(A(t), e)                     (reconstruct e)
     * protector : min  w_match  * matching(t_k1) + matching(t_k2)
                      + w_geom   * geometry(t, e)
                      + w_unlink * cos^2(t_k1, t_k2) same finger, other key
                      + w_irrev  * cos^2(A(t), e)               (fool attacker)
   where t_k = P(e, k) and k1, k2 are fresh random keys every batch.
3. Checkpoints every epoch (``last.pt``) and resumes automatically;
   ``done.json`` marks completion.

Usage:
    python -m src.train_protection --config config.yaml --out-dir runs/x
    python -m src.train_protection --smoke-test
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import torch

from .datasets import FingerprintSet, PKSampler, build_splits, enrollment_protocol, random_augment
from .losses import (attacker_loss, geometry_loss, irreversibility_loss, matching_loss,
                     reconstruction_cosine, unlinkability_loss)
from .metrics import summarize
from .protection import Attacker, NeuralProtector, keys_from_seeds, random_keys
from .train_encoder import embed_images, encoder_dir, load_trained_encoder
from . import tracking
from .utils import (Timer, atomic_torch_save, base_arg_parser, config_from_args, get_device,
                    load_checkpoint, read_json, set_seed, write_json)
from .verification import make_pairs, protected_scores, split_scores


def protection_dir(cfg: dict) -> Path:
    """Where the protector is trained. Ablation variants set protection.run_name."""
    return Path(cfg["paths"]["out_dir"]) / cfg["protection"].get("run_name", "protection")


def embedding_cache_path(cfg: dict) -> Path:
    # shared by every protector run (main model and ablation variants)
    return Path(cfg["paths"]["out_dir"]) / "protection" / "emb_cache.pt"


def build_protector(cfg: dict, emb_dim: int) -> NeuralProtector:
    p = cfg["protection"]
    return NeuralProtector(emb_dim, p["key_dim"], p["hidden_dim"], p["template_dim"],
                           p["num_layers"], p["dropout"], p.get("conditioning", "film"),
                           p.get("key_mixing", True))


def build_attacker(cfg: dict, emb_dim: int, use_key: bool = False) -> Attacker:
    p = cfg["protection"]
    return Attacker(p["template_dim"], emb_dim, p["attacker_hidden_dim"], p["attacker_layers"],
                    key_dim=p["key_dim"] if use_key else 0)


def attacker_view(protector: NeuralProtector, t: torch.Tensor, key) -> torch.Tensor:
    """What a STOLEN-KEY attacker sees: knowing the key and the (public)
    algorithm, it undoes the orthogonal key mixing exactly (Kerckhoffs'
    principle) and only has to invert the learned network. Without a key the
    template is used as-is."""
    if key is None or protector.mixing is None:
        return t
    if key.dim() == 1:
        key = key.unsqueeze(0).expand(t.shape[0], -1)
    return protector.mixing.inverse(t, key)


def load_trained_protector(cfg: dict, device) -> NeuralProtector:
    d = protection_dir(cfg)
    ckpt = load_checkpoint(d / "final.pt") or load_checkpoint(d / "last.pt")
    if ckpt is None:
        raise FileNotFoundError(f"No protector checkpoint in {d}. Run src.train_protection first.")
    prot = NeuralProtector(**ckpt["protector_cfg"])
    prot.load_state_dict(ckpt["protector"])
    return prot.to(device).eval()


# --------------------------------------------------------------------------- #
# Embedding cache
# --------------------------------------------------------------------------- #
def get_embedding_cache(cfg: dict, device, splits: Dict[str, FingerprintSet] | None = None) -> Dict:
    """Embeddings of train (clean + augmented views) and val (clean) images.

    Cached on disk; invalidated automatically if the encoder checkpoint changes.
    """
    path = embedding_cache_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    enc_ckpt = load_checkpoint(encoder_dir(cfg) / "best.pt")
    enc_tag = (enc_ckpt or {}).get("epoch"), (enc_ckpt or {}).get("val_eer")
    cache = load_checkpoint(path)
    if cache is not None and cache.get("encoder_tag") == enc_tag:
        return cache
    splits = splits or build_splits(cfg)
    encoder = load_trained_encoder(cfg, device)
    bs, amp = cfg["evaluation"]["batch_size"], cfg["encoder"]["amp"]
    tr = splits["train"]
    with Timer("embedding train set"):
        views = [embed_images(encoder, tr.images, device, bs, amp=amp)]
        for v in range(cfg["protection"]["aug_views"]):
            torch.manual_seed(cfg["seed"] + 100 + v)
            views.append(embed_images(encoder, tr.images, device, bs, amp=amp,
                                      transform=lambda x: random_augment(x, cfg["augment"])))
    va = splits["val"]
    enroll_idx, probe_idx = enrollment_protocol(va)
    cache = {"encoder_tag": enc_tag,
             "train_emb": torch.cat(views).half(),
             "train_labels": tr.labels.repeat(len(views)),
             "val_emb": embed_images(encoder, va.images, device, bs, amp=amp).half(),
             "val_labels": va.labels, "val_enroll": enroll_idx, "val_probe": probe_idx,
             "val_num_ids": va.num_classes}
    atomic_torch_save(cache, path)
    return cache


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def validate(protector, attacker, cache: Dict, cfg: dict, device) -> Dict[str, float]:
    emb = cache["val_emb"].float()
    labels, enroll_idx, probe_idx = cache["val_labels"], cache["val_enroll"], cache["val_probe"]
    n_ids = cache["val_num_ids"]
    g = torch.Generator().manual_seed(cfg["seed"] + 7)
    seeds1 = torch.randint(0, 2**62, (n_ids,), generator=g).tolist()
    seeds2 = torch.randint(0, 2**62, (n_ids,), generator=g).tolist()
    k1 = keys_from_seeds(seeds1, cfg["protection"]["key_dim"])
    k2 = keys_from_seeds(seeds2, cfg["protection"]["key_dim"])
    pairs = make_pairs(labels[probe_idx], n_ids, cfg["encoder"]["max_val_impostors"], cfg["seed"])
    scores = protected_scores(protector, emb[probe_idx], emb[enroll_idx], k1, pairs,
                              labels[probe_idx], "claimed", device)
    m = summarize(*split_scores(scores, pairs))
    protector.eval()
    attacker.eval()
    e_en = emb[enroll_idx].to(device)
    t1, t2 = protector(e_en, k1.to(device)), protector(e_en, k2.to(device))
    cross = (t1 * t2).sum(1)                         # same finger, different keys
    ka = k1.to(device) if attacker.use_key else None
    rec = reconstruction_cosine(attacker(attacker_view(protector, t1, ka), ka), e_en)
    protector.train()
    attacker.train()
    return {"val_eer": m["eer"], "val_genuine_mean": m["genuine_mean"],
            "val_impostor_mean": m["impostor_mean"],
            "val_crosskey_mated_mean": cross.mean().item(),
            "val_crosskey_mated_absmean": cross.abs().mean().item(),
            "val_attacker_cos": rec.mean().item()}


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(cfg: dict, force: bool = False) -> Dict:
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device"))
    p = cfg["protection"]
    out = protection_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    done = read_json(out / "done.json")
    if done and not force:
        print(f"[protection] already trained; skipping (val EER {done['final']['val_eer']:.4f}). "
              "Use --force to retrain.")
        return done

    cache = get_embedding_cache(cfg, device)
    emb_all, lab_all = cache["train_emb"], cache["train_labels"]
    emb_dim = emb_all.shape[1]
    protector = build_protector(cfg, emb_dim).to(device)
    att_key = p.get("attacker_uses_key", True)
    attacker = build_attacker(cfg, emb_dim, use_key=att_key).to(device)
    opt_p = torch.optim.AdamW(protector.parameters(), lr=p["lr"], weight_decay=1e-4)
    opt_a = torch.optim.AdamW(attacker.parameters(), lr=p["attacker_lr"], weight_decay=1e-4)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_p, p["epochs"] * p["steps_per_epoch"], eta_min=p["lr"] * 0.1)

    start_epoch, history = 0, []
    resume = None if force else load_checkpoint(out / "last.pt")
    if resume is not None:
        protector.load_state_dict(resume["protector"])
        attacker.load_state_dict(resume["attacker"])
        opt_p.load_state_dict(resume["opt_p"])
        opt_a.load_state_dict(resume["opt_a"])
        sched_p.load_state_dict(resume["sched_p"])
        start_epoch, history = resume["epoch"] + 1, resume["history"]
        print(f"[protection] resumed from epoch {start_epoch}/{p['epochs']}")

    sampler = PKSampler(lab_all, p["classes_per_batch"], p["samples_per_class"], cfg["seed"] + start_epoch)
    kgen = torch.Generator().manual_seed(cfg["seed"] + 1000 + start_epoch)
    print(f"[protection] device={device} train vectors={len(emb_all)} dim={emb_dim}")

    run_id = (resume or {}).get("mlflow_run_id")
    with tracking.run(cfg, "revoprint-protection", p.get("run_name", "protection"), run_id) as tr:
        tr.log_params({"protection": p, "seed": cfg["seed"], "smoke_test": cfg.get("smoke_test", False)})
        for epoch in range(start_epoch, p["epochs"]):
            t0 = time.time()
            ramp = 1.0 if p["adv_warmup_epochs"] <= 0 else min(1.0, epoch / p["adv_warmup_epochs"])
            sums = {"match": 0.0, "geom": 0.0, "unlink": 0.0, "irrev": 0.0, "attacker": 0.0}
            for _ in range(p["steps_per_epoch"]):
                idx = sampler.sample()
                e, y = emb_all[idx].float().to(device), lab_all[idx].to(device)
                k1, k2 = random_keys(2, p["key_dim"], generator=kgen).to(device)

                # ---- attacker step(s): learn to invert the (frozen) templates ----
                n = e.shape[0]
                k_both = torch.cat([k1.expand(n, -1), k2.expand(n, -1)])
                with torch.no_grad():
                    t_det = torch.cat([protector(e, k1), protector(e, k2)])
                for _ in range(p["attacker_steps"]):
                    kb = k_both if att_key else None
                    loss_a = attacker_loss(attacker(attacker_view(protector, t_det, kb), kb),
                                           torch.cat([e, e]))
                    opt_a.zero_grad(set_to_none=True)
                    loss_a.backward()
                    opt_a.step()

                # ---- protector step: accurate, key-dependent, hard to invert ----
                t1, t2 = protector(e, k1), protector(e, k2)
                l_match = 0.5 * (matching_loss(t1, y, p["margin_pos"], p["margin_neg"]) +
                                 matching_loss(t2, y, p["margin_pos"], p["margin_neg"]))
                l_geom = 0.5 * (geometry_loss(t1, e) + geometry_loss(t2, e))
                l_unlink = unlinkability_loss(t1, t2, y)
                ka1 = k1.expand(n, -1) if att_key else None
                ka2 = k2.expand(n, -1) if att_key else None
                a1 = attacker(attacker_view(protector, t1, ka1), ka1)
                a2 = attacker(attacker_view(protector, t2, ka2), ka2)
                l_irrev = 0.5 * (irreversibility_loss(a1, e) + irreversibility_loss(a2, e))
                loss = (p["w_match"] * l_match + p["w_geometry"] * l_geom + p["w_unlink"] * l_unlink
                        + p["w_irrev"] * ramp * l_irrev)
                opt_p.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(protector.parameters(), 5.0)
                opt_p.step()
                sched_p.step()
                for k, v in zip(sums, (l_match, l_geom, l_unlink, l_irrev, loss_a)):
                    sums[k] += v.item()

            entry = {"epoch": epoch + 1, "time_s": time.time() - t0,
                     **{f"loss_{k}": v / p["steps_per_epoch"] for k, v in sums.items()},
                     **validate(protector, attacker, cache, cfg, device)}
            history.append(entry)
            tr.log_metrics(entry, step=epoch + 1)
            print(f"[protection] epoch {epoch + 1}/{p['epochs']} val EER {entry['val_eer']:.4f} "
                  f"cross-key {entry['val_crosskey_mated_mean']:+.3f} "
                  f"attacker cos {entry['val_attacker_cos']:+.3f} "
                  f"(match {entry['loss_match']:.3f} unlink {entry['loss_unlink']:.3f} "
                  f"irrev {entry['loss_irrev']:.3f}) {entry['time_s']:.0f}s", flush=True)
            atomic_torch_save({"protector": protector.state_dict(), "attacker": attacker.state_dict(),
                               "opt_p": opt_p.state_dict(), "opt_a": opt_a.state_dict(),
                               "sched_p": sched_p.state_dict(), "protector_cfg": protector.config(),
                               "epoch": epoch, "history": history, "mlflow_run_id": tr.run_id},
                              out / "last.pt")

        atomic_torch_save({"protector": protector.state_dict(), "protector_cfg": protector.config(),
                           "attacker": attacker.state_dict()}, out / "final.pt")
        summary = {"final": history[-1] if history else {}, "history": history}
        write_json(summary, out / "done.json")
        tr.log_artifact(out / "done.json")
    return summary


def main() -> None:
    ap = base_arg_parser(__doc__)
    ap.add_argument("--force", action="store_true", help="retrain even if done.json exists")
    args = ap.parse_args()
    cfg = config_from_args(args)
    with Timer("protection training"):
        train(cfg, force=args.force)


if __name__ == "__main__":
    main()
