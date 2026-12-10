"""SOCOFing loading, identity-level splitting, batching and GPU augmentations.

Design (see DECISIONS.md):
* An *identity* is one finger: subject id + hand + finger name (600 subjects
  x 10 fingers = 6000 identities in SOCOFing).
* The split is done on SUBJECTS, so every finger of a test person is unseen.
* All images (~55k tiny BMPs) are decoded once into a uint8 array and cached
  as ``.npy``; augmentations then run batch-wise on the GPU with
  ``affine_grid`` which avoids the Colab 2-CPU data-loading bottleneck.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# e.g. "100__M_Left_index_finger.BMP" or "100__M_Left_index_finger_CR.BMP"
FILENAME_RE = re.compile(
    r"^(?P<sid>\d+)__(?P<gender>[MF])_(?P<hand>Left|Right)_(?P<finger>[A-Za-z]+)_finger"
    r"(?:_(?P<alt>[A-Za-z]+))?\.bmp$", re.IGNORECASE)


@dataclass(frozen=True)
class Record:
    path: str
    subject: int
    identity: str      # "<subject>_<hand>_<finger>"
    alteration: str    # "Real", "CR", "Obl", "Zcut"
    level: str         # "Real", "Altered-Easy", ...

    @property
    def is_real(self) -> bool:
        return self.alteration == "Real"


# --------------------------------------------------------------------------- #
# Scanning & splitting
# --------------------------------------------------------------------------- #
def find_socofing_root(root: str | Path) -> Path:
    """Find the folder that contains ``Real/`` (searches up to 3 levels deep)."""
    root = Path(root)
    if (root / "Real").is_dir():
        return root
    for depth in range(1, 4):
        for cand in sorted(root.glob("/".join(["*"] * depth))):
            if cand.is_dir() and (cand / "Real").is_dir():
                return cand
    raise FileNotFoundError(
        f"Could not find a SOCOFing folder with a 'Real/' sub-folder under '{root}'. "
        "In Colab, run the dataset download cell first; locally, use --smoke-test.")


def parse_filename(name: str) -> Optional[Dict[str, str]]:
    m = FILENAME_RE.match(name)
    return m.groupdict() if m else None


def scan_socofing(root: str | Path, altered_levels: Sequence[str] = ()) -> List[Record]:
    """List every usable image under a SOCOFing root."""
    base = find_socofing_root(root)
    folders = [("Real", base / "Real")]
    folders += [(lvl, base / "Altered" / lvl) for lvl in altered_levels]
    records, skipped = [], 0
    for level, folder in folders:
        if not folder.is_dir():
            print(f"[warn] missing folder {folder} (skipped)")
            continue
        for p in sorted(folder.iterdir()):
            info = parse_filename(p.name)
            if info is None:
                skipped += 1
                continue
            sid = int(info["sid"])
            ident = f"{sid}_{info['hand'].capitalize()}_{info['finger'].lower()}"
            alt = info["alt"] or "Real"
            records.append(Record(str(p), sid, ident, alt, level))
    if skipped:
        print(f"[info] skipped {skipped} files with unexpected names")
    if not records:
        raise RuntimeError(f"No SOCOFing images found under {base}")
    return records


def split_by_subject(records: Sequence[Record], fractions: Dict[str, float],
                     seed: int) -> Dict[str, List[Record]]:
    """Split records into train/val/test by SUBJECT id (no identity leakage)."""
    subjects = np.array(sorted({r.subject for r in records}))
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    n = len(subjects)
    n_train = int(round(fractions["train"] * n))
    n_val = int(round(fractions["val"] * n))
    if n >= 3:  # keep every split non-empty for tiny datasets
        n_train = min(max(n_train, 1), n - 2)
        n_val = min(max(n_val, 1), n - n_train - 1)
    groups = {"train": set(subjects[:n_train]),
              "val": set(subjects[n_train:n_train + n_val]),
              "test": set(subjects[n_train + n_val:])}
    return {k: [r for r in records if r.subject in s] for k, s in groups.items()}


# --------------------------------------------------------------------------- #
# Image decoding + caching
# --------------------------------------------------------------------------- #
def load_image(path: str, img_size: int) -> np.ndarray:
    """Read a grayscale fingerprint, pad it to a square (white) and resize."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"cannot read image {path}")
    return preprocess_gray(img, img_size)


def preprocess_gray(img: np.ndarray, img_size: int) -> np.ndarray:
    """Pad to square with white (background) and resize to ``img_size``."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    img = cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left,
                             cv2.BORDER_CONSTANT, value=255)
    return cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)


class FingerprintSet:
    """In-memory images (uint8 ``[N, S, S]``) + integer labels for one split."""

    def __init__(self, records: Sequence[Record], img_size: int,
                 cache_dir: Optional[str | Path] = None, name: str = "split"):
        self.records = list(records)
        self.identities = sorted({r.identity for r in self.records})
        self.id_to_label = {ident: i for i, ident in enumerate(self.identities)}
        self.labels = torch.tensor([self.id_to_label[r.identity] for r in self.records])
        self.is_real = torch.tensor([r.is_real for r in self.records])
        self.images = self._load(img_size, cache_dir, name)

    def _load(self, img_size: int, cache_dir, name: str) -> torch.Tensor:
        key = hashlib.md5(("|".join(r.path for r in self.records) + str(img_size))
                          .encode()).hexdigest()[:12]
        cache = Path(cache_dir) / f"{name}_{img_size}_{key}.npy" if cache_dir else None
        if cache is not None and cache.exists():
            arr = np.load(cache)
        else:
            arr = np.stack([load_image(r.path, img_size) for r in self.records])
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, arr)
        return torch.from_numpy(arr)

    @property
    def num_classes(self) -> int:
        return len(self.identities)

    def __len__(self) -> int:
        return len(self.records)


def build_splits(cfg: dict) -> Dict[str, FingerprintSet]:
    """Scan, split and load SOCOFing (or the synthetic stand-in) per config."""
    root = cfg["paths"]["data_root"]
    if cfg.get("smoke_test"):
        from .synthetic import generate_synthetic_socofing
        s = cfg.get("synthetic", {})
        generate_synthetic_socofing(root, s.get("n_subjects", 20),
                                    s.get("fingers_per_subject", 2), s.get("seed", 0))
    records = scan_socofing(root, cfg["data"].get("altered_levels", []))
    max_ids = cfg["data"].get("max_identities")
    if max_ids:
        keep = sorted({r.identity for r in records})[:max_ids]
        records = [r for r in records if r.identity in set(keep)]
    splits = split_by_subject(records, cfg["data"]["split"], cfg["seed"])
    out = {}
    for name, recs in splits.items():
        out[name] = FingerprintSet(recs, cfg["data"]["img_size"], cfg["paths"].get("cache_dir"), name)
        print(f"[data] {name}: {len(out[name])} images, {out[name].num_classes} identities")
    return out


# --------------------------------------------------------------------------- #
# Batching
# --------------------------------------------------------------------------- #
def to_float(images_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [B,H,W] -> float [B,1,H,W] in [0,1] (1 = white background)."""
    return images_u8.unsqueeze(1).float().div_(255.0)


def normalize(x: torch.Tensor) -> torch.Tensor:
    """Map [0,1] images to roughly zero-mean inputs for the CNN."""
    return (x - 0.5) / 0.5


def random_batches(n: int, batch_size: int, generator: torch.Generator,
                   drop_last: bool = True) -> Iterator[torch.Tensor]:
    perm = torch.randperm(n, generator=generator)
    stop = n - batch_size + 1 if drop_last else n
    for i in range(0, max(stop, 1 if not drop_last else 0), batch_size):
        idx = perm[i:i + batch_size]
        if len(idx):
            yield idx


def pk_batch(labels: torch.Tensor, p: int, k: int, generator: torch.Generator) -> torch.Tensor:
    """Sample P identities x K samples each (with replacement if a class is small)."""
    classes = torch.unique(labels)
    chosen = classes[torch.randperm(len(classes), generator=generator)[:p]]
    out = []
    for c in chosen.tolist():
        members = torch.nonzero(labels == c, as_tuple=False).flatten()
        pick = torch.randint(len(members), (k,), generator=generator)
        out.append(members[pick])
    return torch.cat(out)


class PKSampler:
    """Fast repeated P x K sampling (pre-computes class member lists)."""

    def __init__(self, labels: torch.Tensor, p: int, k: int, seed: int = 0):
        self.p, self.k = p, k
        order = torch.argsort(labels)
        sorted_labels = labels[order]
        classes, counts = torch.unique_consecutive(sorted_labels, return_counts=True)
        self.classes = classes
        self.starts = torch.cumsum(counts, 0) - counts
        self.counts = counts
        self.order = order
        self.gen = torch.Generator().manual_seed(seed)

    def sample(self) -> torch.Tensor:
        n_cls = len(self.classes)
        ci = torch.randperm(n_cls, generator=self.gen)[:min(self.p, n_cls)]
        offs = (torch.rand(len(ci), self.k, generator=self.gen) * self.counts[ci, None]).long()
        return self.order[(self.starts[ci, None] + offs).flatten()]


# --------------------------------------------------------------------------- #
# GPU augmentations (batch-wise, differentiable-free)
# --------------------------------------------------------------------------- #
def affine(x: torch.Tensor, angle_deg: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Rotate each image by ``angle_deg`` and shift by ``shift`` (fraction of size).

    ``x`` is [B,1,H,W] in [0,1]; empty areas are filled with white (1.0).
    """
    a = angle_deg * math.pi / 180.0
    cos, sin = torch.cos(a), torch.sin(a)
    theta = torch.zeros(x.shape[0], 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cos, -sin, shift[:, 0] * 2
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sin, cos, shift[:, 1] * 2
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    # sample (1 - x) with zero padding so the border becomes white again
    return 1.0 - F.grid_sample(1.0 - x, grid, align_corners=False, padding_mode="zeros")


def rotate(x: torch.Tensor, degrees: float) -> torch.Tensor:
    """Deterministic rotation of a whole batch (robustness evaluation)."""
    ang = torch.full((x.shape[0],), float(degrees), device=x.device)
    return affine(x, ang, torch.zeros(x.shape[0], 2, device=x.device))


def partial_print(x: torch.Tensor, keep_frac: float, generator: Optional[torch.Generator] = None
                  ) -> torch.Tensor:
    """Keep only ``keep_frac`` of the image area (a random side is cut off).

    ``keep_frac=0.5`` -> 50% of the print is missing (a "partial print").
    """
    if keep_frac >= 1.0:
        return x
    b, _, h, w = x.shape
    out = x.clone()
    sides = torch.randint(4, (b,), generator=generator).tolist()
    ch, cw = int(round(h * (1 - keep_frac))), int(round(w * (1 - keep_frac)))
    for i, side in enumerate(sides):
        if side == 0:
            out[i, :, :ch, :] = 1.0          # top missing
        elif side == 1:
            out[i, :, h - ch:, :] = 1.0      # bottom missing
        elif side == 2:
            out[i, :, :, :cw] = 1.0          # left missing
        else:
            out[i, :, :, w - cw:] = 1.0      # right missing
    return out


def random_augment(x: torch.Tensor, aug: dict) -> torch.Tensor:
    """Training augmentations: rotation, translation, partial crop/occlusion,
    contrast/brightness, blur and noise. ``x`` is [B,1,H,W] in [0,1]."""
    b, _, h, w = x.shape
    dev = x.device
    ang = (torch.rand(b, device=dev) * 2 - 1) * aug.get("rotation_deg", 0)
    shift = (torch.rand(b, 2, device=dev) * 2 - 1) * aug.get("translate_frac", 0)
    x = affine(x, ang, shift)

    # partial crop / occlusion: blank a random rectangle covering up to max_frac
    p_occ, max_frac = aug.get("occlusion_prob", 0), aug.get("occlusion_max_frac", 0)
    if p_occ > 0 and max_frac > 0:
        apply = torch.rand(b, device=dev) < p_occ
        frac = torch.rand(b, device=dev) * max_frac
        side = frac.sqrt()                    # square-ish box of area `frac`
        rh = (side * h).long().clamp(min=1)
        rw = (side * w).long().clamp(min=1)
        y0 = (torch.rand(b, device=dev) * (h - rh + 1).float()).long()
        x0 = (torch.rand(b, device=dev) * (w - rw + 1).float()).long()
        ys = torch.arange(h, device=dev)[None, :, None]
        xs = torch.arange(w, device=dev)[None, None, :]
        box = ((ys >= y0[:, None, None]) & (ys < (y0 + rh)[:, None, None]) &
               (xs >= x0[:, None, None]) & (xs < (x0 + rw)[:, None, None]))
        box = box & apply[:, None, None]
        x = torch.where(box[:, None], torch.ones_like(x), x)

    # contrast / brightness around the mean
    lo, hi = aug.get("contrast_range", [1.0, 1.0])
    c = torch.empty(b, 1, 1, 1, device=dev).uniform_(lo, hi)
    br = (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * aug.get("brightness", 0)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * c + mean + br

    # blur (3x3 box blur on a random subset)
    if aug.get("blur_prob", 0) > 0:
        blurred = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        sel = (torch.rand(b, 1, 1, 1, device=dev) < aug["blur_prob"]).to(x.dtype)
        x = sel * blurred + (1 - sel) * x

    if aug.get("noise_std", 0) > 0:
        x = x + torch.randn_like(x) * aug["noise_std"]
    return x.clamp_(0.0, 1.0)


def enrollment_protocol(ds: FingerprintSet) -> Tuple[torch.Tensor, torch.Tensor]:
    """Verification protocol used everywhere in evaluation.

    For every identity, the *Real* image (or the first one) is the enrollment
    sample; every other image of that identity is a genuine probe.
    Returns (enroll_idx [n_ids], probe_idx [n_probes]).
    """
    enroll = {}
    for i, (lab, real) in enumerate(zip(ds.labels.tolist(), ds.is_real.tolist())):
        if lab not in enroll or (real and not ds.is_real[enroll[lab]]):
            enroll[lab] = i
    enroll_idx = torch.tensor([enroll[c] for c in range(ds.num_classes)])
    mask = torch.ones(len(ds), dtype=torch.bool)
    mask[enroll_idx] = False
    probe_idx = torch.nonzero(mask, as_tuple=False).flatten()
    return enroll_idx, probe_idx
