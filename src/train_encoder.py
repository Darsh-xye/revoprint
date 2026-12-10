"""Stage 1: train the fingerprint encoder (ResNet-18 + ArcFace, or triplet).

* Checkpoints EVERY epoch to ``<out_dir>/encoder/last.pt`` (atomic write) and
  automatically resumes from it, so a Colab disconnect only loses <1 epoch.
* Keeps the best validation-EER weights in ``<out_dir>/encoder/best.pt``.
* Writes ``<out_dir>/encoder/done.json`` at the end; re-running is then a no-op
  (use ``--force`` to retrain).

Usage:
    python -m src.train_encoder --config config.yaml --out-dir runs/x
    python -m src.train_encoder --smoke-test
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import torch

from .datasets import (FingerprintSet, PKSampler, build_splits, enrollment_protocol, normalize,
                       random_augment, random_batches, to_float)
from .encoders import BaseEncoder, build_encoder
from .losses import ArcFaceHead, batch_hard_triplet_loss
from .metrics import summarize
from .utils import (Timer, atomic_torch_save, base_arg_parser, config_from_args, get_device,
                    load_checkpoint, read_json, set_seed, write_json)
from .verification import cosine_scores, make_pairs, split_scores


# --------------------------------------------------------------------------- #
# Helpers reused by the other stages
# --------------------------------------------------------------------------- #
@torch.no_grad()
def embed_images(encoder: BaseEncoder, images_u8: torch.Tensor, device: torch.device,
                 batch_size: int = 256,
                 transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                 amp: bool = True) -> torch.Tensor:
    """Embed uint8 images ``[N,H,W]`` -> ``[N, D]`` (CPU float32).

    ``transform`` (optional) is applied to the [B,1,H,W] float batch in [0,1]
    before normalisation, e.g. a rotation for robustness tests.
    """
    encoder.eval()
    outs = []
    use_amp = amp and device.type == "cuda"
    for i in range(0, len(images_u8), batch_size):
        x = to_float(images_u8[i:i + batch_size]).to(device, non_blocking=True)
        if transform is not None:
            x = transform(x)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outs.append(encoder(normalize(x)).float().cpu())
    return torch.cat(outs) if outs else torch.empty(0, encoder.embedding_dim)


def encoder_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["out_dir"]) / "encoder"


def load_trained_encoder(cfg: dict, device: torch.device) -> BaseEncoder:
    """Load the best (else last) trained encoder weights for later stages."""
    d = encoder_dir(cfg)
    ckpt = load_checkpoint(d / "best.pt") or load_checkpoint(d / "last.pt")
    if ckpt is None:
        raise FileNotFoundError(f"No encoder checkpoint in {d}. Run src.train_encoder first.")
    enc = build_encoder(cfg["encoder"], pretrained=False)
    enc.load_state_dict(ckpt["encoder"])
    return enc.to(device).eval()


@torch.no_grad()
def validation_metrics(encoder: BaseEncoder, ds: FingerprintSet, device, cfg) -> Dict[str, float]:
    """Raw-embedding verification metrics on a held-out split."""
    enroll_idx, probe_idx = enrollment_protocol(ds)
    emb = embed_images(encoder, ds.images, device, cfg["encoder"]["batch_size"],
                       amp=cfg["encoder"]["amp"])
    pairs = make_pairs(ds.labels[probe_idx], ds.num_classes,
                       cfg["encoder"]["max_val_impostors"], seed=cfg["seed"])
    gen, imp = split_scores(cosine_scores(emb[probe_idx], emb[enroll_idx], pairs), pairs)
    return summarize(gen, imp)


def lr_at(step: int, total: int, warmup: int, base_lr: float) -> float:
    """Linear warm-up then cosine decay (stateless -> trivially resumable)."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(cfg: dict, force: bool = False) -> Dict:
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device"))
    ecfg = cfg["encoder"]
    out = encoder_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    done = read_json(out / "done.json")
    if done and not force:
        print(f"[encoder] already trained (best val EER {done['best_val_eer']:.4f}); skipping. "
              "Use --force to retrain.")
        return done

    splits = build_splits(cfg)
    train_ds, val_ds = splits["train"], splits["val"]
    resume = None if force else load_checkpoint(out / "last.pt")

    encoder = build_encoder(ecfg, pretrained=ecfg["pretrained"] and resume is None).to(device)
    use_arc = ecfg["loss"] == "arcface"
    head = ArcFaceHead(encoder.embedding_dim, train_ds.num_classes,
                       ecfg["arcface"]["scale"], ecfg["arcface"]["margin"]).to(device) if use_arc else None
    groups = [{"params": encoder.parameters(), "lr_mult": 1.0}]
    if head is not None:
        groups.append({"params": head.parameters(), "lr_mult": ecfg["head_lr_mult"]})
    opt = torch.optim.AdamW(groups, lr=ecfg["lr"], weight_decay=ecfg["weight_decay"])
    use_amp = ecfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if use_arc:
        steps_per_epoch = max(1, len(train_ds) // ecfg["batch_size"])
    else:
        t = ecfg["triplet"]
        sampler = PKSampler(train_ds.labels, t["classes_per_batch"], t["samples_per_class"], cfg["seed"])
        steps_per_epoch = max(1, len(train_ds) // (t["classes_per_batch"] * t["samples_per_class"]))
    total_steps = steps_per_epoch * ecfg["epochs"]
    warmup = steps_per_epoch * ecfg["warmup_epochs"]

    start_epoch, best_eer, history = 0, float("inf"), []
    if resume is not None:
        encoder.load_state_dict(resume["encoder"])
        if head is not None and resume.get("head") is not None:
            head.load_state_dict(resume["head"])
        opt.load_state_dict(resume["optimizer"])
        scaler.load_state_dict(resume["scaler"])
        start_epoch, best_eer, history = resume["epoch"] + 1, resume["best_eer"], resume["history"]
        print(f"[encoder] resumed from epoch {resume['epoch'] + 1}/{ecfg['epochs']}")

    gen = torch.Generator().manual_seed(cfg["seed"] + start_epoch)
    images, labels = train_ds.images, train_ds.labels
    print(f"[encoder] device={device} amp={use_amp} loss={ecfg['loss']} "
          f"classes={train_ds.num_classes} steps/epoch={steps_per_epoch}")

    for epoch in range(start_epoch, ecfg["epochs"]):
        encoder.train()
        t0, run_loss = time.time(), 0.0
        batches = (random_batches(len(train_ds), ecfg["batch_size"], gen) if use_arc
                   else (sampler.sample() for _ in range(steps_per_epoch)))
        for i, idx in enumerate(batches):
            step = epoch * steps_per_epoch + i
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, warmup, ecfg["lr"]) * g["lr_mult"]
            x = to_float(images[idx]).to(device, non_blocking=True)
            y = labels[idx].to(device)
            x = normalize(random_augment(x, cfg["augment"]))
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                feats = encoder.features(x)
            loss = head(feats, y) if use_arc else batch_hard_triplet_loss(
                feats, y, ecfg["triplet"]["margin"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item()
            if (i + 1) % 50 == 0:
                print(f"  epoch {epoch + 1} step {i + 1}/{steps_per_epoch} loss {run_loss / (i + 1):.4f}",
                      flush=True)

        entry = {"epoch": epoch + 1, "loss": run_loss / steps_per_epoch, "time_s": time.time() - t0}
        if (epoch + 1) % ecfg["eval_every"] == 0 or epoch + 1 == ecfg["epochs"]:
            entry.update({f"val_{k}": v for k, v in validation_metrics(encoder, val_ds, device, cfg).items()})
            if entry["val_eer"] < best_eer:
                best_eer = entry["val_eer"]
                atomic_torch_save({"encoder": encoder.state_dict(), "epoch": epoch + 1,
                                   "val_eer": best_eer, "encoder_cfg": ecfg,
                                   "img_size": cfg["data"]["img_size"]}, out / "best.pt")
        history.append(entry)
        print(f"[encoder] epoch {epoch + 1}/{ecfg['epochs']} loss {entry['loss']:.4f} "
              f"val EER {entry.get('val_eer', float('nan')):.4f} ({entry['time_s']:.0f}s)", flush=True)
        atomic_torch_save({"encoder": encoder.state_dict(),
                           "head": head.state_dict() if head is not None else None,
                           "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                           "epoch": epoch, "best_eer": best_eer, "history": history}, out / "last.pt")

    if not (out / "best.pt").exists():  # e.g. eval_every > epochs
        atomic_torch_save({"encoder": encoder.state_dict(), "epoch": ecfg["epochs"],
                           "val_eer": best_eer, "encoder_cfg": ecfg,
                           "img_size": cfg["data"]["img_size"]}, out / "best.pt")
    summary = {"best_val_eer": best_eer, "epochs": ecfg["epochs"], "history": history}
    write_json(summary, out / "done.json")
    return summary


def main() -> None:
    p = base_arg_parser(__doc__)
    p.add_argument("--force", action="store_true", help="retrain even if done.json exists")
    args = p.parse_args()
    cfg = config_from_args(args)
    with Timer("encoder training"):
        train(cfg, force=args.force)


if __name__ == "__main__":
    main()
