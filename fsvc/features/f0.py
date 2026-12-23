"""F0 extraction backends and numpy log-F0 normalization / quantization utilities."""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from fsvc.features.align import interp_f0_to_length

logger = logging.getLogger(__name__)


def logf0_stats(
    f0_hz: np.ndarray,
    uv: np.ndarray,
    min_voiced_ratio: float = 0.05,
    sigma_floor: float = 0.05,
    pct_low: float = 2.5,
    pct_high: float = 97.5,
) -> dict[str, float] | None:
    """Compute robust log-F0 mean and std on voiced frames after percentile trimming.

    Returns ``None`` if the voiced ratio is below ``min_voiced_ratio`` (e.g. whispered speech).
    """
    f0 = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
    uv_b = np.asarray(uv, dtype=bool).reshape(-1)
    if f0.size == 0 or uv_b.size != f0.size:
        return None
    voiced = uv_b & (f0 > 0.0) & np.isfinite(f0)
    voiced_ratio = float(np.mean(voiced))
    if voiced_ratio < float(min_voiced_ratio):
        return None

    log_f0 = np.log(f0[voiced])
    if log_f0.size >= 4:
        lo, hi = np.percentile(log_f0, [pct_low, pct_high])
        trimmed = log_f0[(log_f0 >= lo) & (log_f0 <= hi)]
        if trimmed.size > 0:
            log_f0 = trimmed

    mu = float(np.mean(log_f0))
    sigma = max(float(np.std(log_f0)), float(sigma_floor))
    return {"mean": mu, "std": sigma, "voiced_ratio": voiced_ratio}


def convert_f0(
    f0_hz: np.ndarray,
    uv: np.ndarray,
    src_stats: dict[str, float] | None,
    tgt_stats: dict[str, float] | None,
    semitone_shift: float = 0.0,
    sigma_floor: float = 0.05,
) -> np.ndarray:
    """Convert F0 contour from source speaker statistics to target speaker statistics in log domain.

    Preserves the normalized intonation contour (expression/tone).
    If ``src_stats`` or ``tgt_stats`` is ``None`` (e.g. whisper), returns input F0 unchanged.
    """
    f0 = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
    uv_b = np.asarray(uv, dtype=bool).reshape(-1)
    out = np.zeros_like(f0, dtype=np.float64)
    voiced = uv_b & (f0 > 0.0) & np.isfinite(f0)
    if not np.any(voiced):
        return out.astype(np.float32)

    if src_stats is None or tgt_stats is None:
        shift_factor = math.exp(float(semitone_shift) * math.log(2.0) / 12.0)
        out[voiced] = f0[voiced] * shift_factor
        return out.astype(np.float32)

    mu_a = float(src_stats["mean"])
    sig_a = max(float(src_stats["std"]), float(sigma_floor))
    mu_b = float(tgt_stats["mean"])
    sig_b = max(float(tgt_stats["std"]), float(sigma_floor))
    shift = float(semitone_shift) * math.log(2.0) / 12.0

    log_src = np.log(f0[voiced])
    log_out = ((log_src - mu_a) / sig_a) * sig_b + mu_b + shift
    out[voiced] = np.exp(log_out)
    return out.astype(np.float32)


def f0_to_coarse(
    f0_hz: np.ndarray,
    n_bins: int = 256,
    fmin: float = 50.0,
    fmax: float = 1100.0,
) -> np.ndarray:
    """Quantize F0 into ``n_bins`` log-spaced bins. Bin 0 is reserved for unvoiced frames."""
    f0 = np.asarray(f0_hz, dtype=np.float64)
    bins = np.zeros(f0.shape, dtype=np.int64)
    voiced = (f0 > 0.0) & np.isfinite(f0)
    if not np.any(voiced):
        return bins
    log_min = math.log(float(fmin))
    log_max = math.log(float(fmax))
    norm = (np.log(np.clip(f0[voiced], fmin, fmax)) - log_min) / max(log_max - log_min, 1e-8)
    # Map [0, 1] -> [1, n_bins] (bin 0 is unvoiced)
    q = np.rint(norm * (n_bins - 1)).astype(np.int64) + 1
    bins[voiced] = np.clip(q, 1, n_bins)
    return bins


def _extract_crepe(
    wav16k: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    periodicity_threshold: float,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    import torchcrepe

    hop = max(1, int(round(sr * 0.01)))  # 10 ms native step
    model = "full" if str(device).startswith("cuda") else "tiny"
    audio = torch.from_numpy(np.asarray(wav16k, dtype=np.float32)).unsqueeze(0).to(device)
    with torch.inference_mode():
        f0, periodicity = torchcrepe.predict(
            audio,
            sr,
            hop_length=hop,
            fmin=fmin,
            fmax=fmax,
            model=model,
            batch_size=512 if model == "full" else 256,
            device=device,
            return_periodicity=True,
        )
    periodicity = torchcrepe.filter.median(periodicity, 3)
    f0 = torchcrepe.filter.mean(f0, 3)
    f0_np = f0.squeeze(0).cpu().numpy().astype(np.float32)
    per_np = periodicity.squeeze(0).cpu().numpy().astype(np.float32)
    uv = (per_np > float(periodicity_threshold)) & np.isfinite(f0_np) & (f0_np > 0.0)
    f0_np = np.where(uv, f0_np, 0.0).astype(np.float32)
    times = np.arange(f0_np.size, dtype=np.float32) * (hop / float(sr))
    return f0_np, uv, times


def _extract_fcpe(
    wav16k: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    periodicity_threshold: float,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        import inspect

        import torch
        import torchfcpe

        model = torchfcpe.spawn_bundled_infer_model(device=device)
        wav_t = torch.from_numpy(np.asarray(wav16k, dtype=np.float32)).unsqueeze(0).unsqueeze(-1).to(device)
        sig = inspect.signature(model.infer)
        kwargs: dict[str, Any] = {"sr": sr}
        if "f0_min" in sig.parameters:
            kwargs["f0_min"] = fmin
        if "f0_max" in sig.parameters:
            kwargs["f0_max"] = fmax
        if "threshold" in sig.parameters:
            kwargs["threshold"] = 0.006
        with torch.inference_mode():
            f0 = model.infer(wav_t, **kwargs)
        f0_np = f0.squeeze().cpu().numpy().astype(np.float32)
        uv = np.isfinite(f0_np) & (f0_np > 0.0)
        f0_np = np.where(uv, f0_np, 0.0).astype(np.float32)
        times = np.arange(f0_np.size, dtype=np.float32) * 0.01
        return f0_np, uv, times
    except Exception as exc:
        logger.warning("torchfcpe unavailable or failed (%s); falling back to crepe.", exc)
        return _extract_crepe(wav16k, sr, fmin, fmax, periodicity_threshold, device)


def _extract_harvest(
    wav: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    frame_period_ms: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyworld as pw

    x = np.asarray(wav, dtype=np.float64)
    f0, t = pw.harvest(x, int(sr), f0_floor=float(fmin), f0_ceil=float(fmax), frame_period=float(frame_period_ms))
    f0 = pw.stonemask(x, f0, t, int(sr))
    uv = np.isfinite(f0) & (f0 > 0.0)
    f0_np = np.where(uv, f0, 0.0).astype(np.float32)
    return f0_np, uv, np.asarray(t, dtype=np.float32)


def _extract_pyin(
    wav: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    hop_length: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import librosa

    f0, voiced_flag, _ = librosa.pyin(
        np.asarray(wav, dtype=np.float32),
        fmin=float(fmin),
        fmax=float(fmax),
        sr=int(sr),
        hop_length=int(hop_length),
    )
    uv = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0) & (f0 > 0.0)
    f0_np = np.where(uv, np.nan_to_num(f0, nan=0.0), 0.0).astype(np.float32)
    times = librosa.times_like(f0_np, sr=sr, hop_length=hop_length).astype(np.float32)
    return f0_np, uv, times


def extract_f0_raw(
    wav: np.ndarray,
    sr: int,
    f0_cfg: dict[str, Any] | None = None,
    backend: str | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run an F0 backend at its native frame rate, returning ``(f0_hz, uv, times)``."""
    cfg = f0_cfg or {}
    name = (backend or cfg.get("backend", "crepe")).lower()
    fmin = float(cfg.get("fmin", 50.0))
    fmax = float(cfg.get("fmax", 1100.0))
    thr = float(cfg.get("crepe_periodicity_threshold", 0.4))

    if name == "crepe":
        return _extract_crepe(wav, sr, fmin, fmax, thr, device)
    if name == "fcpe":
        return _extract_fcpe(wav, sr, fmin, fmax, thr, device)
    if name == "harvest":
        return _extract_harvest(wav, sr, fmin, fmax)
    if name == "pyin":
        return _extract_pyin(wav, sr, fmin, fmax)
    raise ValueError(f"Unknown F0 backend: {name!r}")


def extract_f0(
    wav: np.ndarray,
    sr: int,
    target_len: int,
    f0_cfg: dict[str, Any] | None = None,
    backend: str | None = None,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract F0 and interpolate it onto the mel time grid ``target_len``."""
    f0_raw, uv_raw, _ = extract_f0_raw(wav, sr, f0_cfg=f0_cfg, backend=backend, device=device)
    return interp_f0_to_length(f0_raw, uv_raw, target_len)
