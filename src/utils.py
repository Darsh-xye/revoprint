"""Shared helpers: config loading, seeding, device selection, safe checkpointing.

Everything that more than one script needs lives here so that the training /
evaluation scripts stay short and readable.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | os.PathLike = REPO_ROOT / "config.yaml",
                smoke_test: bool = False,
                overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load ``config.yaml``; with ``smoke_test`` merge its ``smoke_test`` section."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    smoke = cfg.pop("smoke_test", {}) or {}
    if smoke_test:
        cfg = deep_merge(cfg, smoke)
    cfg["smoke_test"] = bool(smoke_test)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def base_arg_parser(description: str) -> argparse.ArgumentParser:
    """Arguments shared by every entry-point script."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    p.add_argument("--smoke-test", action="store_true",
                   help="tiny CPU run on synthetic data (about a minute)")
    p.add_argument("--data-root", default=None, help="overrides paths.data_root")
    p.add_argument("--out-dir", default=None, help="overrides paths.out_dir")
    p.add_argument("--results-dir", default=None, help="overrides paths.results_dir")
    p.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    return p


def config_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    """Build the config dict from CLI args (CLI paths win over the YAML)."""
    paths = {}
    if args.data_root:
        paths["data_root"] = args.data_root
    if args.out_dir:
        paths["out_dir"] = args.out_dir
    if args.results_dir:
        paths["results_dir"] = args.results_dir
    cfg = load_config(args.config, smoke_test=args.smoke_test,
                      overrides={"paths": paths} if paths else None)
    cfg["device"] = args.device
    return cfg


# --------------------------------------------------------------------------- #
# Reproducibility / device
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Checkpointing (atomic, so a Colab disconnect never leaves a broken file)
# --------------------------------------------------------------------------- #
def atomic_torch_save(obj: Any, path: str | os.PathLike) -> None:
    """Save to ``path.tmp`` and rename: the old checkpoint survives a crash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | os.PathLike, map_location="cpu") -> Optional[Dict[str, Any]]:
    """Return the checkpoint dict, or ``None`` if missing / unreadable."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:  # corrupted file (e.g. Drive sync issue)
        print(f"[warn] could not read checkpoint {path}: {exc}")
        return None


def write_json(obj: Any, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def read_json(path: str | os.PathLike) -> Optional[Any]:
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


class Timer:
    """Tiny context manager that prints how long a block took."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        print(f"[time] {self.name}: {time.time() - self.t0:.1f}s", flush=True)
