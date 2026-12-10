"""Matplotlib plotting helpers with one consistent, colour-blind-safe style.

Palette: the first three slots of a validated categorical palette (blue,
orange, aqua). They pass all-pairs CVD checks, so every plot uses at most
three series; colour follows the *scheme* (raw / BioHash / neural) everywhere.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
SCHEME_COLOR = {"raw": SERIES[0], "biohash": SERIES[1], "neural": SERIES[2]}


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.tick_params(colors=TEXT2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(curves: Dict[str, tuple], path, title="ROC curves (test identities)") -> None:
    """``curves``: label -> (far, tar, color, eer)."""
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for label, (far, tar, color, e) in curves.items():
        ax.plot(np.clip(far, 1e-5, 1), tar, color=color, linewidth=2, label=f"{label} (EER {e:.2%})")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1.01)
    _style(ax, title, "False accept rate (log)", "True accept rate")
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=TEXT)
    _save(fig, path)


def plot_distributions(dists: Dict[str, np.ndarray], path, title: str, xlabel="Similarity score",
                       threshold: float | None = None) -> None:
    """Overlaid density histograms (max 3 series), optional threshold line."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    allv = np.concatenate([np.asarray(v).ravel() for v in dists.values()])
    bins = np.linspace(allv.min(), allv.max(), 60)
    for (label, vals), color in zip(dists.items(), SERIES):
        ax.hist(np.asarray(vals).ravel(), bins=bins, density=True, histtype="stepfilled",
                alpha=0.25, color=color)
        ax.hist(np.asarray(vals).ravel(), bins=bins, density=True, histtype="step",
                linewidth=2, color=color, label=label)
    if threshold is not None:
        ax.axvline(threshold, color=TEXT2, linestyle="--", linewidth=1)
        ax.text(threshold, ax.get_ylim()[1] * 0.95, " EER threshold", color=TEXT2, fontsize=7,
                va="top")
    _style(ax, title, xlabel, "Density")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _save(fig, path)


def plot_lines(x: Sequence[float], series: Dict[str, tuple], path, title: str, xlabel: str,
               ylabel: str = "EER") -> None:
    """``series``: label -> (y values, color). Line + markers, percentage y-axis."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for label, (y, color) in series.items():
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=6, label=label)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _style(ax, title, xlabel, ylabel)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _save(fig, path)


def plot_bars(labels: Sequence[str], values: Sequence[float], colors: Sequence[str], path,
              title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.bar(labels, values, color=colors, width=0.55)
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    _style(ax, title, "", ylabel)
    ax.tick_params(axis="x", labelsize=7)
    _save(fig, path)
