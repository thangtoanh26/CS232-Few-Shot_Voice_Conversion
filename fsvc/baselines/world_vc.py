"""Signal-processing baseline: WORLD vocoder + log-F0 conversion + spectral frequency warping."""

from __future__ import annotations

from typing import Any

import numpy as np

from fsvc.features.f0 import convert_f0, extract_f0, logf0_stats


def _warp_envelope(sp: np.ndarray, alpha: float) -> np.ndarray:
    """Warp spectral envelope along the frequency axis by factor ``alpha``."""
    t_len, n_freq = sp.shape
    freqs = np.arange(n_freq, dtype=np.float64)
    src_freqs = np.clip(freqs / float(alpha), 0.0, n_freq - 1.0)
    out = np.empty_like(sp, dtype=np.float64)
    for i in range(t_len):
        out[i] = np.interp(src_freqs, freqs, sp[i])
    return out


def _fit_warp_alpha(
    sp_src: np.ndarray,
    uv_src: np.ndarray,
    sp_tgt_list: list[np.ndarray],
    uv_tgt_list: list[np.ndarray],
    alpha_min: float = 0.80,
    alpha_max: float = 1.25,
    alpha_step: float = 0.01,
) -> float:
    """Select alpha minimizing L2 distance between mean voiced log-envelopes."""
    src_frames = sp_src[uv_src] if np.any(uv_src) else sp_src
    tgt_chunks = [sp[uv] if np.any(uv) else sp for sp, uv in zip(sp_tgt_list, uv_tgt_list)]
    tgt_all = np.concatenate(tgt_chunks, axis=0)
    src_mean_log = np.mean(np.log(np.maximum(src_frames, 1e-12)), axis=0)
    tgt_mean_log = np.mean(np.log(np.maximum(tgt_all, 1e-12)), axis=0)

    freqs = np.arange(src_mean_log.size, dtype=np.float64)
    best_alpha = 1.0
    best_dist = float("inf")
    alphas = np.arange(alpha_min, alpha_max + 1e-9, alpha_step)
    for a in alphas:
        warped = np.interp(np.clip(freqs / a, 0.0, freqs[-1]), freqs, src_mean_log)
        dist = float(np.linalg.norm(warped - tgt_mean_log))
        if dist < best_dist:
            best_dist = dist
            best_alpha = float(a)
    return best_alpha


def world_convert(
    src_wav: np.ndarray,
    ref_wavs: list[np.ndarray],
    sr: int = 22050,
    hop: int = 256,
    f0_cfg: dict[str, Any] | None = None,
    src_ref_wavs: list[np.ndarray] | None = None,
    semitone_shift: float = 0.0,
    device: str = "cpu",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert ``src_wav`` timbre toward ``ref_wavs`` using WORLD analysis/synthesis."""
    import pyworld as pw

    cfg = f0_cfg or {"backend": "harvest", "fmin": 50.0, "fmax": 1100.0, "min_voiced_ratio": 0.05, "sigma_floor": 0.05}
    frame_period = float(hop) / float(sr) * 1000.0

    src_f64 = np.asarray(src_wav, dtype=np.float64)
    f0_pw, t_pw = pw.harvest(
        src_f64,
        int(sr),
        f0_floor=float(cfg.get("fmin", 50.0)),
        f0_ceil=float(cfg.get("fmax", 1100.0)),
        frame_period=frame_period,
    )
    f0_pw = pw.stonemask(src_f64, f0_pw, t_pw, int(sr))
    sp_src = pw.cheaptrick(src_f64, f0_pw, t_pw, int(sr))
    ap_src = pw.d4c(src_f64, f0_pw, t_pw, int(sr))

    # Extract F0 with configured backend for better robustness on expressive speech
    f0_src, uv_src = extract_f0(
        src_wav, sr, target_len=len(f0_pw), f0_cfg=cfg, backend=cfg.get("backend", "harvest"), device=device
    )

    if src_ref_wavs:
        s_f0s, s_uvs = zip(*(extract_f0(w, sr, max(8, len(w) // hop), f0_cfg=cfg, device=device) for w in src_ref_wavs))
        src_stats = logf0_stats(
            np.concatenate(s_f0s), np.concatenate(s_uvs),
            min_voiced_ratio=float(cfg.get("min_voiced_ratio", 0.05)),
            sigma_floor=float(cfg.get("sigma_floor", 0.05)),
        )
    else:
        src_stats = logf0_stats(
            f0_src, uv_src,
            min_voiced_ratio=float(cfg.get("min_voiced_ratio", 0.05)),
            sigma_floor=float(cfg.get("sigma_floor", 0.05)),
        )

    sp_tgts: list[np.ndarray] = []
    uv_tgts: list[np.ndarray] = []
    t_f0s: list[np.ndarray] = []
    for rw in ref_wavs:
        rw64 = np.asarray(rw, dtype=np.float64)
        rf0, rt = pw.harvest(
            rw64, int(sr), f0_floor=float(cfg.get("fmin", 50.0)), f0_ceil=float(cfg.get("fmax", 1100.0)), frame_period=frame_period
        )
        rf0 = pw.stonemask(rw64, rf0, rt, int(sr))
        sp_tgts.append(pw.cheaptrick(rw64, rf0, rt, int(sr)))
        t_f0s.append(rf0)
        uv_tgts.append(rf0 > 0.0)

    tgt_stats = logf0_stats(
        np.concatenate(t_f0s), np.concatenate(uv_tgts),
        min_voiced_ratio=float(cfg.get("min_voiced_ratio", 0.05)),
        sigma_floor=float(cfg.get("sigma_floor", 0.05)),
    )

    f0_conv = convert_f0(
        f0_src, uv_src, src_stats, tgt_stats,
        semitone_shift=semitone_shift, sigma_floor=float(cfg.get("sigma_floor", 0.05)),
    ).astype(np.float64)

    alpha = _fit_warp_alpha(sp_src, uv_src, sp_tgts, uv_tgts)
    sp_conv = _warp_envelope(sp_src, alpha)
    out = pw.synthesize(f0_conv, sp_conv, ap_src, int(sr), frame_period=frame_period)
    out = np.asarray(out, dtype=np.float32)
    peak = float(np.max(np.abs(out))) if out.size > 0 else 0.0
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out, {"f0_src": f0_src, "f0_expected": f0_conv.astype(np.float32), "warp_alpha": alpha}
