"""Information perturbation (Praat formant/pitch shifting with random EQ fallback)."""

from __future__ import annotations

import logging
import math

import numpy as np
from scipy.signal import lfilter

logger = logging.getLogger(__name__)


def _peaking_eq(
    wav: np.ndarray,
    sr: int,
    freq: float,
    gain_db: float,
    q: float = 1.5,
) -> np.ndarray:
    """Apply a single biquad peaking EQ filter (scipy/numpy only)."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq / float(sr)
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)

    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a

    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a_coef = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return lfilter(b, a_coef, wav.astype(np.float64)).astype(np.float32)


def random_eq(wav: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Apply 2–3 random peaking EQ bands to lightly alter spectral envelope (whisper-safe)."""
    y = np.asarray(wav, dtype=np.float32)
    nyq = 0.5 * float(sr)
    for _ in range(int(rng.integers(2, 4))):
        freq = float(np.exp(rng.uniform(math.log(200.0), math.log(min(6000.0, 0.85 * nyq)))))
        gain_db = float(rng.uniform(-6.0, 6.0))
        q = float(rng.uniform(0.8, 3.0))
        y = _peaking_eq(y, sr, freq, gain_db, q)
    peak = float(np.max(np.abs(y)))
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def perturb_waveform(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Perturb speaker timbre via Praat 'Change gender' while preserving linguistic content.

    Falls back to random EQ if parselmouth is unavailable or fails (e.g. unvoiced whisper).
    """
    gen = rng if rng is not None else np.random.default_rng()
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return x

    try:
        import parselmouth
        from parselmouth.praat import call

        snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=float(sr))
        pitch = call(snd, "To Pitch", 0.0, 75, 600)
        median_f0 = float(call(pitch, "Get quantile", 0.0, 0.0, 0.5, "Hertz"))
        if not np.isfinite(median_f0) or median_f0 <= 0.0:
            return random_eq(x, sr, gen)

        formant_ratio = float(gen.uniform(1.0, 1.4))
        if gen.random() < 0.5:
            formant_ratio = 1.0 / formant_ratio
        new_pitch_median = float(np.clip(median_f0 * gen.uniform(0.7, 1.5), 55.0, 550.0))
        pitch_range_factor = float(gen.uniform(0.8, 1.2))

        perturbed = call(
            snd,
            "Change gender",
            75,
            600,
            formant_ratio,
            new_pitch_median,
            pitch_range_factor,
            1.0,
        )
        y = np.asarray(perturbed.values[0], dtype=np.float32)
        if y.size == 0 or not np.all(np.isfinite(y)):
            return random_eq(x, sr, gen)
        peak = float(np.max(np.abs(y)))
        if peak > 0.99:
            y = y * (0.99 / peak)
        return y.astype(np.float32)
    except Exception:
        return random_eq(x, sr, gen)
