"""Matplotlib visualization utilities for mel-spectrograms, F0 overlays, and ref-length curves."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def plot_mel_and_f0(
    mel_src: np.ndarray | None,
    mel_out: np.ndarray | None,
    f0_src: np.ndarray | None = None,
    f0_expected: np.ndarray | None = None,
    f0_out: np.ndarray | None = None,
    sr: int = 22050,
    hop: int = 256,
    title: str = "Voice Conversion Inspection",
):
    """Return a matplotlib Figure showing side-by-side mels and overlaid F0 contours."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title)

    if mel_src is not None:
        axes[0].imshow(mel_src, origin="lower", aspect="auto", cmap="magma")
        axes[0].set_title("Source Mel")
        axes[0].set_xlabel("Frame")
        axes[0].set_ylabel("Mel bin")
    else:
        axes[0].axis("off")

    if mel_out is not None:
        axes[1].imshow(mel_out, origin="lower", aspect="auto", cmap="magma")
        axes[1].set_title("Converted Mel")
        axes[1].set_xlabel("Frame")
    else:
        axes[1].axis("off")

    ax = axes[2]
    ax.set_title("F0 Contour Overlay")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("F0 (Hz)")
    for label, arr, style in (
        ("Source F0", f0_src, {"alpha": 0.85, "linewidth": 1.6}),
        ("Expected F0", f0_expected, {"linestyle": "--", "linewidth": 1.5}),
        ("Output F0", f0_out, {"alpha": 0.85, "linewidth": 1.4}),
    ):
        if arr is None or np.size(arr) == 0:
            continue
        vals = np.asarray(arr, dtype=np.float32).copy()
        vals[vals <= 0.0] = np.nan
        t = np.arange(vals.size) * (hop / float(sr))
        ax.plot(t, vals, label=label, **style)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_ref_length_curve(
    summary_by_method: dict[str, list[tuple[float, float, float]]],
    metric_name: str,
    out_path: Path | None = None,
):
    """Plot ``metric`` mean ± CI vs target reference duration (seconds)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, points in sorted(summary_by_method.items()):
        pts = sorted(points, key=lambda x: x[0])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cis = [p[2] for p in pts]
        ax.errorbar(xs, ys, yerr=cis, marker="o", capsize=4, label=method)
    ax.set_xlabel("Target reference duration (s)")
    ax.set_ylabel(metric_name)
    ax.set_title(f"{metric_name} vs Target Reference Length")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
    return fig


def _unused_type_check(_: Any) -> None:
    return None
