"""Frame-level log-RMS energy aligned with the mel-spectrogram grid (numpy-only)."""

from __future__ import annotations

import numpy as np


def frame_log_energy(
    wav: np.ndarray,
    n_fft: int = 1024,
    hop: int = 256,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute per-frame log-RMS energy using the exact reflect padding of BigVGAN mel."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    pad = (int(n_fft) - int(hop)) // 2
    if x.size == 0:
        return np.zeros(0, dtype=np.float32)
    mode = "reflect" if x.size > pad else "constant"
    x_pad = np.pad(x, (pad, pad), mode=mode)
    if x_pad.size < n_fft:
        x_pad = np.pad(x_pad, (0, n_fft - x_pad.size), mode="constant")
    n_frames = 1 + (x_pad.size - n_fft) // hop
    frames = np.lib.stride_tricks.sliding_window_view(x_pad, n_fft)[::hop][:n_frames]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return np.log(np.maximum(rms, eps)).astype(np.float32)


def energy_stats(
    energies: np.ndarray | list[np.ndarray],
    sigma_floor: float = 0.05,
) -> dict[str, float]:
    """Compute mean and std of log-energy values across one or more utterances."""
    if isinstance(energies, list):
        vals = np.concatenate([np.asarray(e, dtype=np.float64).reshape(-1) for e in energies if np.size(e) > 0])
    else:
        vals = np.asarray(energies, dtype=np.float64).reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"mean": -5.0, "std": 1.0}
    mu = float(np.mean(vals))
    sigma = max(float(np.std(vals)), float(sigma_floor))
    return {"mean": mu, "std": sigma}


def normalize_energy(
    energy: np.ndarray,
    stats: dict[str, float] | None,
    sigma_floor: float = 0.05,
) -> np.ndarray:
    """Z-score normalize frame log-energy using speaker stats (preserves relative loudness)."""
    e = np.asarray(energy, dtype=np.float32)
    if stats is None:
        stats = energy_stats(e, sigma_floor=sigma_floor)
    mu = float(stats["mean"])
    sigma = max(float(stats["std"]), float(sigma_floor))
    return ((e - mu) / sigma).astype(np.float32)
