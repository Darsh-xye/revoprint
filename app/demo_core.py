"""UI-free logic of the RevoPrint demo (unit-tested in tests/test_demo_core.py).

Roles in the demo:
* **Server database** - stores ONLY protected templates (what can leak).
* **User token** - holds the user's secret key seed (e.g. a smart card/app).
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import normalize, preprocess_gray, to_float  # noqa: E402
from src.encoders import build_encoder  # noqa: E402
from src.protection import NeuralProtector, key_from_seed, new_key_seed  # noqa: E402

DEFAULT_CKPT_DIR = ROOT / "checkpoints" / "demo"
REQUIRED_FILES = ("encoder_fp16.pt", "protector.pt", "meta.json")


class MissingCheckpoints(FileNotFoundError):
    """Raised when the exported demo checkpoints are not present."""


def missing_files(ckpt_dir: Path = DEFAULT_CKPT_DIR):
    return [f for f in REQUIRED_FILES if not (Path(ckpt_dir) / f).exists()]


@dataclass
class DemoModels:
    encoder: torch.nn.Module
    protector: NeuralProtector
    img_size: int
    threshold: float
    meta: dict

    @torch.no_grad()
    def embed(self, gray: np.ndarray) -> torch.Tensor:
        img = torch.from_numpy(preprocess_gray(gray, self.img_size))[None]
        return self.encoder(normalize(to_float(img)))[0]

    @torch.no_grad()
    def protect(self, emb: torch.Tensor, key_seed: int) -> torch.Tensor:
        key = key_from_seed(key_seed, self.protector.key_dim)
        return self.protector(emb[None], key)[0]


def load_models(ckpt_dir: Path = DEFAULT_CKPT_DIR) -> DemoModels:
    import json
    ckpt_dir = Path(ckpt_dir)
    missing = missing_files(ckpt_dir)
    if missing:
        raise MissingCheckpoints(f"missing in {ckpt_dir}: {', '.join(missing)}")
    meta = json.loads((ckpt_dir / "meta.json").read_text())
    enc_ck = torch.load(ckpt_dir / "encoder_fp16.pt", map_location="cpu", weights_only=False)
    encoder = build_encoder(enc_ck["encoder_cfg"], pretrained=False)
    encoder.load_state_dict({k: v.float() if v.is_floating_point() else v
                             for k, v in enc_ck["encoder"].items()})
    encoder.eval()
    pr_ck = torch.load(ckpt_dir / "protector.pt", map_location="cpu", weights_only=False)
    protector = NeuralProtector(**pr_ck["protector_cfg"])
    protector.load_state_dict(pr_ck["protector"])
    protector.eval()
    return DemoModels(encoder, protector, int(meta["img_size"]), float(meta["neural_threshold"]), meta)


@dataclass
class DemoState:
    """In-memory 'world' of the demo: the server DB and the users' tokens."""
    database: Dict[str, torch.Tensor] = field(default_factory=dict)   # name -> template
    tokens: Dict[str, int] = field(default_factory=dict)              # name -> key seed
    leaked: Dict[str, torch.Tensor] = field(default_factory=dict)     # stolen copy of the DB
    log: list = field(default_factory=list)

    def _log(self, msg: str):
        self.log.append(f"{time.strftime('%H:%M:%S')}  {msg}")

    # ---- actions ----
    def enroll(self, models: DemoModels, name: str, gray: np.ndarray) -> torch.Tensor:
        seed = self.tokens.get(name) or new_key_seed()
        self.tokens[name] = seed
        tpl = models.protect(models.embed(gray), seed)
        self.database[name] = tpl
        self._log(f"enrolled '{name}' (template stored, key kept on the user's token)")
        return tpl

    def verify(self, models: DemoModels, name: str, gray: np.ndarray) -> tuple[float, bool]:
        if name not in self.database:
            raise KeyError(f"'{name}' is not enrolled")
        probe = models.protect(models.embed(gray), self.tokens[name])
        score = float((probe * self.database[name]).sum())
        ok = score >= models.threshold
        self._log(f"verify '{name}': score {score:.3f} -> {'ACCEPT' if ok else 'REJECT'}")
        return score, ok

    def breach(self) -> Dict[str, torch.Tensor]:
        self.leaked = {k: v.clone() for k, v in self.database.items()}
        self._log(f"BREACH: attacker copied {len(self.leaked)} template(s) (no keys)")
        return self.leaked

    def replay_leaked(self, models: DemoModels, name: str) -> Optional[tuple[float, bool]]:
        """Attacker presents the stolen template directly to the matcher."""
        if name not in self.leaked or name not in self.database:
            return None
        score = float((self.leaked[name] * self.database[name]).sum())
        ok = score >= models.threshold
        self._log(f"attacker replays leaked template of '{name}': {score:.3f} -> "
                  f"{'ACCEPT' if ok else 'REJECT'}")
        return score, ok

    def revoke(self, name: str) -> int:
        """Issue a new key and delete the old template; the user must re-enroll."""
        self.tokens[name] = new_key_seed()
        self.database.pop(name, None)
        self._log(f"revoked '{name}': new key issued, old template deleted")
        return self.tokens[name]

    def cross_key_similarity(self, name: str) -> Optional[float]:
        """Similarity between the leaked (old-key) and the current (new-key) template."""
        if name in self.leaked and name in self.database:
            return float((self.leaked[name] * self.database[name]).sum())
        return None
