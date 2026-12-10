"""Synthetic, fingerprint-like images for CPU smoke tests.

The images are written in the exact SOCOFing folder / file-name layout
(``SOCOFing/Real/7__M_Left_index_finger.BMP`` and
``SOCOFing/Altered/Altered-Easy/7__M_Left_index_finger_CR.BMP``) so the smoke
test exercises the *same* loading code that the real dataset uses.

Each identity gets its own smooth ridge-orientation field and ridge frequency,
which makes the patterns distinctive per finger; "altered" copies add the
kinds of damage SOCOFing contains (central rotation, obliteration, z-cut).
These are NOT real fingerprints - they only exist to test the plumbing.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

FINGERS = ["thumb", "index", "middle", "ring", "little"]
HANDS = ["Left", "Right"]
ALTERATIONS = ["CR", "Obl", "Zcut"]
LEVELS = ["Altered-Easy", "Altered-Medium", "Altered-Hard"]
H, W = 103, 96  # SOCOFing image size


def ridge_pattern(rng: np.random.Generator, h: int = H, w: int = W) -> np.ndarray:
    """Return a float image in [0, 1] with fingerprint-like ridges."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy, xx = yy / h - 0.5, xx / w - 0.5
    # smooth orientation field = random low-frequency sinusoids + a "core"
    theta = np.zeros_like(xx)
    for _ in range(4):
        fx, fy = rng.uniform(0.5, 2.5, size=2)
        ph = rng.uniform(0, 2 * np.pi)
        theta += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * (fx * xx + fy * yy) + ph)
    cx, cy = rng.uniform(-0.15, 0.15, size=2)
    theta += 0.5 * np.arctan2(yy - cy, xx - cx) * rng.choice([-1, 1])
    freq = rng.uniform(9, 14)
    phase = np.cumsum(np.cos(theta), axis=1) / w + np.cumsum(np.sin(theta), axis=0) / h
    img = 0.5 + 0.5 * np.cos(2 * np.pi * freq * (xx * np.cos(theta) + yy * np.sin(theta)) + 6 * phase)
    # elliptical finger mask with a soft border
    mask = ((xx / 0.48) ** 2 + (yy / 0.55) ** 2) < 1.0
    img = np.where(mask, img, 1.0)
    return img.astype(np.float32)


def _jitter(img: np.ndarray, rng: np.random.Generator, max_rot: float = 6) -> np.ndarray:
    m = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-max_rot, max_rot), 1.0)
    m[:, 2] += rng.uniform(-3, 3, size=2)
    out = cv2.warpAffine(img, m, (W, H), borderValue=1.0)
    return np.clip(out + rng.normal(0, 0.05, out.shape), 0, 1).astype(np.float32)


def alter(img: np.ndarray, kind: str, level: int, rng: np.random.Generator) -> np.ndarray:
    """Imitate SOCOFing alterations; ``level`` 0/1/2 = easy/medium/hard."""
    out = img.copy()
    size = int(18 + 8 * level)
    y0 = int(rng.integers(10, H - size - 10))
    x0 = int(rng.integers(10, W - size - 10))
    if kind == "CR":  # rotate a central patch
        patch = out[y0:y0 + size, x0:x0 + size]
        out[y0:y0 + size, x0:x0 + size] = np.rot90(patch, k=int(rng.integers(1, 4)))
    elif kind == "Obl":  # obliterate (smear) a region
        out[y0:y0 + size, x0:x0 + size] = cv2.GaussianBlur(
            out[y0:y0 + size, x0:x0 + size], (0, 0), 4)
    else:  # Zcut: cut a band and shift the lower half
        band = 3 + 2 * level
        out[y0:y0 + band, :] = 1.0
        out[y0 + band:, :] = np.roll(out[y0 + band:, :], int(rng.integers(2, 6)), axis=1)
    return _jitter(out, rng)


def generate_synthetic_socofing(root: str | Path, n_subjects: int = 20,
                                fingers_per_subject: int = 2, seed: int = 0) -> Path:
    """Write a small SOCOFing-shaped dataset under ``root/SOCOFing``.

    Idempotent: if the expected number of real images already exists the
    function returns immediately.
    """
    base = Path(root) / "SOCOFing"
    real_dir = base / "Real"
    expected = n_subjects * fingers_per_subject
    if real_dir.exists() and len(list(real_dir.glob("*.BMP"))) >= expected:
        return base
    rng = np.random.default_rng(seed)
    real_dir.mkdir(parents=True, exist_ok=True)
    for lvl in LEVELS:
        (base / "Altered" / lvl).mkdir(parents=True, exist_ok=True)
    for sid in range(1, n_subjects + 1):
        gender = "M" if sid % 2 else "F"
        for f in range(fingers_per_subject):
            hand, finger = HANDS[f % 2], FINGERS[(f // 2) % 5]
            stem = f"{sid}__{gender}_{hand}_{finger}_finger"
            clean = ridge_pattern(rng)
            cv2.imwrite(str(real_dir / f"{stem}.BMP"), (_jitter(clean, rng) * 255).astype(np.uint8))
            for li, lvl in enumerate(LEVELS):
                for kind in ALTERATIONS:
                    out = alter(clean, kind, li, rng)
                    cv2.imwrite(str(base / "Altered" / lvl / f"{stem}_{kind}.BMP"),
                                (out * 255).astype(np.uint8))
    return base


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate synthetic SOCOFing-like data")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--subjects", type=int, default=20)
    ap.add_argument("--fingers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print("written to", generate_synthetic_socofing(a.out, a.subjects, a.fingers, a.seed))
