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


def plot_det(curves: Dict[str, tuple], path, title="DET curve (lower left is better)") -> None:
    """Detection error trade-off: FRR vs FAR on log axes. ``curves``: label -> (far, frr, color)."""
    fig, ax = plt.subplots(figsize=(5.2, 4))
    for label, (far, frr, color) in curves.items():
        ax.plot(np.clip(far, 1e-6, 1), np.clip(frr, 1e-5, 1), color=color, linewidth=2, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-5, 1)
    ax.set_ylim(1e-4, 1)
    _style(ax, title, "False accept rate", "False reject rate")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _save(fig, path)


def plot_cost(thr, cost, chosen: Dict[str, float], path, title: str, ylabel: str) -> None:
    """Expected daily cost vs threshold, with chosen operating points marked."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(thr, cost, color=SERIES[2], linewidth=2)
    ax.set_yscale("symlog", linthresh=max(float(np.min(cost[cost > 0])) if (cost > 0).any() else 1, 1))
    for name, t in chosen.items():
        ax.axvline(t, color=TEXT2, linestyle="--", linewidth=1)
        ax.text(t, ax.get_ylim()[1], f" {name}", color=TEXT2, fontsize=7, va="top", rotation=90)
    _style(ax, title, "Decision threshold", ylabel)
    _save(fig, path)


def plot_lines_ci(x: Sequence[float], series: Dict[str, tuple], path, title: str, xlabel: str,
                  ylabel: str = "EER") -> None:
    """Lines with 95% CI bands. ``series``: label -> (values, lows, highs, color)."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for label, (y, lo, hi, color) in series.items():
        ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=6, label=label)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _style(ax, title, xlabel, ylabel)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _save(fig, path)


def plot_grouped_bars(groups: Sequence[str], series: Dict[str, tuple], path, title: str,
                      ylabel: str, percent: bool = False) -> None:
    """Grouped bars. ``series``: label -> (values, color)."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    n = len(series)
    width = 0.8 / max(n, 1)
    xs = np.arange(len(groups))
    for k, (label, (vals, color)) in enumerate(series.items()):
        ax.bar(xs + (k - (n - 1) / 2) * width, vals, width * 0.9, color=color, label=label)
    ax.set_xticks(xs, groups)
    if percent:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _style(ax, title, "", ylabel)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _save(fig, path)


def plot_group_ci(groups: Sequence[str], series: Dict[str, tuple], path, title: str,
                  xlabel: str, percent: bool = False) -> None:
    """Horizontal dot + 95% CI per group. ``series``: label -> (values, lows, highs, color)."""
    fig, ax = plt.subplots(figsize=(5.6, 0.45 * len(groups) + 1.4))
    n = len(series)
    ys = np.arange(len(groups))
    for k, (label, (v, lo, hi, color)) in enumerate(series.items()):
        off = (k - (n - 1) / 2) * 0.25
        v, lo, hi = map(np.asarray, (v, lo, hi))
        ax.errorbar(v, ys + off, xerr=[v - lo, hi - v], fmt="o", color=color, ms=6,
                    capsize=3, linewidth=1.5, label=label)
    ax.set_yticks(ys, groups)
    ax.invert_yaxis()
    if percent:
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _style(ax, title, xlabel, "")
    if n > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _save(fig, path)


def plot_reliability(curves: Dict[str, tuple], path, title: str) -> None:
    """Reliability diagram. ``curves``: label -> (mean_predicted, observed_rate, color)."""
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=1, linestyle="--", label="perfect calibration")
    for label, (x, y, color) in curves.items():
        ax.plot(x, y, color=color, marker="o", markersize=5, linewidth=2, label=label)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, title, "Predicted probability of a genuine match", "Observed share of genuine matches")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _save(fig, path)


def plot_daily(days: Sequence[int], series: Dict[str, tuple], path, title: str, ylabel: str,
               marker_day: float | None = None, marker_label: str = "", percent: bool = True) -> None:
    """Daily metric lines with an optional vertical marker. ``series``: label -> (values, color)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for label, (vals, color) in series.items():
        ax.plot(days, vals, color=color, linewidth=2, label=label)
    if marker_day is not None:
        ax.axvline(marker_day, color=TEXT2, linestyle="--", linewidth=1)
        ax.text(marker_day, ax.get_ylim()[1], f" {marker_label}", color=TEXT2, fontsize=8, va="top")
    if percent:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _style(ax, title, "Day", ylabel)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _save(fig, path)
