"""Unit tests for pure-numpy log-F0 statistics, conversion, and quantization."""

import numpy as np

from fsvc.features.f0 import convert_f0, f0_to_coarse, logf0_stats


def test_logf0_stats_none_for_whisper():
    f0 = np.zeros(100, dtype=np.float32)
    uv = np.zeros(100, dtype=bool)
    f0[:4] = 180.0
    uv[:4] = True  # 4% < 5% threshold
    assert logf0_stats(f0, uv, min_voiced_ratio=0.05) is None


def test_convert_f0_matches_target_stats_and_contour():
    rng = np.random.default_rng(42)
    base = np.exp(np.log(130.0) + 0.18 * rng.standard_normal(200)).astype(np.float32)
    uv = np.ones(200, dtype=bool)
    uv[80:95] = False
    f0_src = np.where(uv, base, 0.0)

    # Use pct_low=0, pct_high=100 so raw mean/std match exact log-F0 stats
    src_st = logf0_stats(f0_src, uv, pct_low=0.0, pct_high=100.0)
    assert src_st is not None
    tgt_st = {"mean": float(np.log(240.0)), "std": 0.27}

    out = convert_f0(f0_src, uv, src_st, tgt_st)
    assert np.all(out[~uv] == 0.0)

    log_src = np.log(f0_src[uv])
    log_out = np.log(out[uv])
    assert abs(float(np.mean(log_out)) - tgt_st["mean"]) < 1e-6
    assert abs(float(np.std(log_out)) - tgt_st["std"]) < 1e-6

    corr = float(np.corrcoef(log_src, log_out)[0, 1])
    assert abs(corr - 1.0) < 1e-6


def test_convert_f0_unvoiced_and_none_stats_passthrough():
    f0_uv = np.zeros(50, dtype=np.float32)
    uv_all_false = np.zeros(50, dtype=bool)
    out = convert_f0(f0_uv, uv_all_false, None, {"mean": np.log(220.0), "std": 0.2})
    assert np.array_equal(out, f0_uv)

    f0_v = np.array([150.0, 200.0, 0.0], dtype=np.float32)
    uv_v = np.array([True, True, False], dtype=bool)
    out_pass = convert_f0(f0_v, uv_v, None, {"mean": np.log(220.0), "std": 0.2}, semitone_shift=0.0)
    assert np.allclose(out_pass, f0_v)


def test_f0_to_coarse_bounds():
    f0 = np.array([0.0, 50.0, 220.0, 1100.0, 1500.0], dtype=np.float32)
    bins = f0_to_coarse(f0, n_bins=256, fmin=50.0, fmax=1100.0)
    assert bins[0] == 0
    assert bins[1] == 1
    assert 1 <= bins[2] <= 256
    assert bins[3] == 256
    assert bins[4] == 256
