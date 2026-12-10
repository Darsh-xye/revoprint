"""Export small, CPU-friendly checkpoints for the Streamlit demo.

Writes to ``checkpoints/demo/`` (or ``--demo-dir``):
  encoder_fp16.pt  ResNet-18 encoder weights in float16 (~22 MB, under the
                   25 MB limit of GitHub's web upload)
  protector.pt     protection network weights + constructor config
  meta.json        image size, decision thresholds and headline metrics

Usage:
    python -m src.export_demo --out-dir /content/drive/MyDrive/revoprint_runs
"""
from __future__ import annotations

from pathlib import Path

import torch

from .train_encoder import encoder_dir
from .train_protection import protection_dir
from .utils import (REPO_ROOT, atomic_torch_save, base_arg_parser, config_from_args, load_checkpoint,
                    read_json, write_json)


def export(cfg: dict, demo_dir: Path) -> Path:
    enc = load_checkpoint(encoder_dir(cfg) / "best.pt")
    prot = load_checkpoint(protection_dir(cfg) / "final.pt")
    if enc is None or prot is None:
        raise SystemExit("Train the encoder and the protection network first "
                         f"(looked in {cfg['paths']['out_dir']}).")
    demo_dir.mkdir(parents=True, exist_ok=True)
    half = {k: (v.half() if v.is_floating_point() else v) for k, v in enc["encoder"].items()}
    atomic_torch_save({"encoder": half, "encoder_cfg": cfg["encoder"],
                       "img_size": cfg["data"]["img_size"]}, demo_dir / "encoder_fp16.pt")
    atomic_torch_save({"protector": prot["protector"], "protector_cfg": prot["protector_cfg"]},
                      demo_dir / "protector.pt")

    res = Path(cfg["paths"]["results_dir"]) / "metrics"
    raw, neural = read_json(res / "raw.json"), read_json(res / "neural.json")
    meta = {
        "img_size": cfg["data"]["img_size"],
        "smoke_test": bool(cfg.get("smoke_test")),
        # decision threshold = EER operating point of the stolen-key evaluation
        "neural_threshold": (neural or {}).get("neural_stolen", {}).get("threshold", 0.5),
        "raw_threshold": (raw or {}).get("raw", {}).get("threshold", 0.5),
        "neural_eer": (neural or {}).get("neural_stolen", {}).get("eer"),
        "raw_eer": (raw or {}).get("raw", {}).get("eer"),
    }
    write_json(meta, demo_dir / "meta.json")
    for f in sorted(demo_dir.iterdir()):
        print(f"[export] {f} ({f.stat().st_size / 1e6:.1f} MB)")
    return demo_dir


def main() -> None:
    ap = base_arg_parser(__doc__)
    ap.add_argument("--demo-dir", default=str(REPO_ROOT / "checkpoints" / "demo"))
    args = ap.parse_args()
    export(config_from_args(args), Path(args.demo_dir))


if __name__ == "__main__":
    main()
