"""Frame-rate alignment utilities (pure numpy)."""

from __future__ import annotations

import numpy as np


def interp_to_length(x: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly interpolate a ``[T_src, ...]`` array along axis 0 to ``target_len``."""
    arr = np.asarray(x, dtype=np.float32)
    t_dst = int(target_len)
    if t_dst <= 0:
        raise ValueError(f"target_len must be positive, got {target_len}")
    if arr.ndim == 0:
        raise ValueError("Input array must have at least 1 dimension.")
    t_src = arr.shape[0]
    if t_src == 0:
        raise ValueError("Cannot interpolate an empty array.")
    if t_src == t_dst:
        return arr.copy()
    if t_src == 1:
        return np.repeat(arr, t_dst, axis=0)

    src_pos = np.linspace(0.0, t_src - 1.0, num=t_src, dtype=np.float64)
    dst_pos = np.linspace(0.0, t_src - 1.0, num=t_dst, dtype=np.float64)

    flat = arr.reshape(t_src, -1)
    out = np.empty((t_dst, flat.shape[1]), dtype=np.float32)
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(dst_pos, src_pos, flat[:, j]).astype(np.float32)
    return out.reshape((t_dst,) + arr.shape[1:])


def interp_f0_to_length(
    f0_hz: np.ndarray,
    uv: np.ndarray,
    target_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate F0 in the log domain across voiced frames and resample uv via nearest neighbor.

    Returns ``(f0_out_hz[T_dst], uv_out[T_dst])`` where unvoiced frames have ``f0_out_hz == 0.0``.
    """
    f0 = np.asarray(f0_hz, dtype=np.float32).reshape(-1)
    uv_b = np.asarray(uv, dtype=bool).reshape(-1)
    if f0.shape[0] != uv_b.shape[0]:
        raise ValueError(f"f0 length ({f0.shape[0]}) != uv length ({uv_b.shape[0]})")
    t_src = f0.shape[0]
    t_dst = int(target_len)
    if t_dst <= 0:
        raise ValueError(f"target_len must be positive, got {target_len}")
    if t_src == 0:
        raise ValueError("Cannot interpolate empty F0 array.")

    voiced = uv_b & (f0 > 0.0) & np.isfinite(f0)
    if t_src == 1:
        uv_out = np.repeat(voiced, t_dst)
        f0_out = np.where(uv_out, float(f0[0]) if voiced[0] else 0.0, 0.0).astype(np.float32)
        return f0_out, uv_out

    dst_pos = np.linspace(0.0, t_src - 1.0, num=t_dst, dtype=np.float64)
    nearest_idx = np.clip(np.rint(dst_pos).astype(np.int64), 0, t_src - 1)
    uv_out = voiced[nearest_idx].astype(bool)

    if not np.any(voiced):
        return np.zeros(t_dst, dtype=np.float32), np.zeros(t_dst, dtype=bool)

    voiced_idx = np.flatnonzero(voiced).astype(np.float64)
    voiced_log = np.log(f0[voiced].astype(np.float64))
    log_interp = np.interp(dst_pos, voiced_idx, voiced_log)
    f0_interp = np.exp(log_interp).astype(np.float32)
    f0_out = np.where(uv_out, f0_interp, 0.0).astype(np.float32)
    return f0_out, uv_out
