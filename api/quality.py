"""Cheap checks that an upload looks like a fingerprint at all.

This is not a liveness or spoof check (that needs the sensor). It catches the common
mistakes: blank or nearly uniform images, tiny crops, wildly wrong shapes. The
thresholds are loose; real SOCOFing prints and the bundled samples clear them easily
(contrast ~60-90, ridge strength ~200-300)."""
from __future__ import annotations

import cv2
import numpy as np

MIN_SIDE = 64
MAX_ASPECT = 3.0
MIN_CONTRAST = 15.0      # grey-level standard deviation
MIN_RIDGE = 40.0         # mean Sobel gradient magnitude


def assess(gray: np.ndarray) -> tuple[bool, str, dict]:
    h, w = gray.shape[:2]
    g = gray.astype(np.float32)
    contrast = float(g.std())
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    ridge = float(np.hypot(gx, gy).mean())
    info = {"width": w, "height": h, "contrast": round(contrast, 1), "ridge": round(ridge, 1)}
    if min(h, w) < MIN_SIDE:
        return False, f"image too small (need at least {MIN_SIDE}x{MIN_SIDE} pixels)", info
    if max(h, w) / min(h, w) > MAX_ASPECT:
        return False, "image shape doesn't look like a fingerprint", info
    if contrast < MIN_CONTRAST:
        return False, "image is almost blank; press the finger firmly and try again", info
    if ridge < MIN_RIDGE:
        return False, "no clear ridges found; the print may be smudged or out of focus", info
    return True, "ok", info
