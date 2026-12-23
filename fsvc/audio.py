"""Audio loading, preprocessing, and BigVGAN-exact mel-spectrogram extraction."""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1-D float32 audio using torchaudio if available, else scipy resample_poly."""
    wav = np.asarray(wav, dtype=np.float32)
    if orig_sr == target_sr or wav.size == 0:
        return wav
    try:
        import torch
        import torchaudio

        t = torch.from_numpy(wav).unsqueeze(0)
        res = torchaudio.functional.resample(t, orig_sr, target_sr)
        return res.squeeze(0).numpy().astype(np.float32, copy=False)
    except Exception:
        g = gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        return resample_poly(wav, up, down).astype(np.float32, copy=False)


def load_wav(path: str | Path, sr: int = 22050) -> np.ndarray:
    """Read an audio file as mono float32 resampled to ``sr``."""
    wav, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)
    if orig_sr != sr:
        wav = resample_audio(wav, int(orig_sr), int(sr))
    return wav


def save_wav(path: str | Path, wav: np.ndarray, sr: int) -> Path:
    """Save 1-D float32 audio to ``path`` (creates parent directories)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    wav_np = np.asarray(wav, dtype=np.float32).squeeze()
    wav_np = np.clip(wav_np, -1.0, 1.0)
    sf.write(str(p), wav_np, int(sr), subtype="FLOAT")
    return p


def normalize_loudness(
    wav: np.ndarray,
    target_dbfs: float = -23.0,
    peak_limit: float = 0.99,
    eps: float = 1e-8,
) -> np.ndarray:
    """Normalize RMS loudness to ``target_dbfs`` with peak limiting."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return x
    rms = float(np.sqrt(np.mean(x * x) + eps))
    if rms < 1e-7:
        return x
    target_rms = 10.0 ** (target_dbfs / 20.0)
    y = x * (target_rms / rms)
    peak = float(np.max(np.abs(y)))
    if peak > peak_limit:
        y = y * (peak_limit / peak)
    return y.astype(np.float32, copy=False)


def trim_silence(
    wav: np.ndarray,
    sr: int,
    top_db: float = 40.0,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    pad_ms: float = 40.0,
) -> np.ndarray:
    """Trim leading and trailing silence using frame RMS energy (numpy-only)."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return x
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop_len = max(1, int(sr * hop_ms / 1000.0))
    if x.size < frame_len:
        return x
    n_frames = 1 + (x.size - frame_len) // hop_len
    frames = np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop_len][:n_frames]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    max_rms = float(np.max(rms))
    if max_rms < 1e-7:
        return x
    db = 20.0 * np.log10(rms / max_rms + 1e-12)
    active = np.flatnonzero(db > -abs(top_db))
    if active.size == 0:
        return x
    pad = int(sr * pad_ms / 1000.0)
    start = max(0, int(active[0]) * hop_len - pad)
    end = min(x.size, int(active[-1]) * hop_len + frame_len + pad)
    return x[start:end].astype(np.float32, copy=False)


def preprocess_wav(wav: np.ndarray, sr: int, audio_cfg: dict[str, Any] | None = None) -> np.ndarray:
    """Apply trimming and loudness normalization according to ``audio_cfg``."""
    cfg = audio_cfg or {}
    y = trim_silence(wav, sr, top_db=float(cfg.get("trim_top_db", 40.0)))
    y = normalize_loudness(y, target_dbfs=float(cfg.get("target_dbfs", -23.0)))
    return y


_MEL_BASIS_CACHE: dict[tuple[Any, ...], Any] = {}
_HANN_WINDOW_CACHE: dict[tuple[Any, ...], Any] = {}


def mel_spectrogram(wav_tensor: Any, audio_cfg: dict[str, Any]):
    """Compute log-mel spectrogram matching BigVGAN's ``meldataset.mel_spectrogram``.

    Expected input shape: ``[T]`` or ``[B, T]`` torch.Tensor in ``[-1, 1]``.
    Output shape: ``[n_mels, T_mel]`` if 1-D input else ``[B, n_mels, T_mel]``.
    """
    import librosa
    import torch
    import torch.nn.functional as F

    sr = int(audio_cfg["sr"])
    n_fft = int(audio_cfg["n_fft"])
    win_size = int(audio_cfg.get("win", audio_cfg.get("win_size", n_fft)))
    hop_size = int(audio_cfg["hop"])
    n_mels = int(audio_cfg["n_mels"])
    fmin = float(audio_cfg.get("fmin", 0.0))
    fmax = audio_cfg.get("fmax", None)

    squeeze = False
    if wav_tensor.ndim == 1:
        y = wav_tensor.unsqueeze(0)
        squeeze = True
    elif wav_tensor.ndim == 2:
        y = wav_tensor
    else:
        raise ValueError(f"Expected 1-D or 2-D waveform tensor, got {tuple(wav_tensor.shape)}")

    device = y.device
    dtype_key = str(y.dtype)
    basis_key = (sr, n_fft, n_mels, fmin, fmax, str(device), dtype_key)
    if basis_key not in _MEL_BASIS_CACHE:
        mel_np = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
        _MEL_BASIS_CACHE[basis_key] = torch.from_numpy(mel_np).to(device=device, dtype=torch.float32)

    win_key = (win_size, str(device))
    if win_key not in _HANN_WINDOW_CACHE:
        _HANN_WINDOW_CACHE[win_key] = torch.hann_window(win_size, device=device, dtype=torch.float32)

    pad = (n_fft - hop_size) // 2
    y_fp32 = y.to(torch.float32)
    y_pad = F.pad(y_fp32.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)

    spec = torch.stft(
        y_pad,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=_HANN_WINDOW_CACHE[win_key],
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
    mel = torch.matmul(_MEL_BASIS_CACHE[basis_key], mag)
    log_mel = torch.log(torch.clamp(mel, min=1e-5))
    return log_mel.squeeze(0) if squeeze else log_mel
