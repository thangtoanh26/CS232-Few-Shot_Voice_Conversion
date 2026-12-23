"""Unit tests for pure-numpy evaluation metrics and mel config assertion."""

import math

import numpy as np
import pytest

from fsvc.eval.metrics import logf0_metrics, mcd_dtw, mean_ci95, pearson_corr
from fsvc.models.vocoder import assert_mel_config_matches


def test_pearson_and_logf0_metrics_handcrafted():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([2.0, 4.0, 6.0, 8.0])
    assert abs(pearson_corr(a, b) - 1.0) < 1e-9

    f0_src = np.array([100.0, 120.0, 150.0, 0.0, 110.0], dtype=np.float32)
    uv_src = np.array([True, True, True, False, True], dtype=bool)
    # Exact octave shift -> z-norm corr = 1, mean-removed RMSE = 0 cents
    f0_out = f0_src * 2.0
    uv_out = np.array([True, True, True, True, True], dtype=bool)  # 1/5 VDE mismatch
    m = logf0_metrics(f0_src, uv_src, f0_out, uv_out)
    assert abs(m["f0_corr"] - 1.0) < 1e-6
    assert abs(m["vde"] - 0.2) < 1e-9
    assert abs(m["f0_rmse_cents"]) < 1e-4


def test_mean_ci95_and_mcd_dtw():
    mu, ci = mean_ci95([10.0, 12.0, 14.0, 16.0, float("nan")])
    assert abs(mu - 13.0) < 1e-9
    expected_se = np.std([10.0, 12.0, 14.0, 16.0], ddof=1) / math.sqrt(4.0)
    assert abs(ci - 1.96 * expected_se) < 1e-9

    mfcc = np.ones((5, 13), dtype=np.float64)
    assert mcd_dtw(mfcc, mfcc) == 0.0


def test_assert_mel_config_matches_bigvgan():
    voc_cfg = {
        "sampling_rate": 22050,
        "n_fft": 1024,
        "win_size": 1024,
        "hop_size": 256,
        "num_mels": 80,
        "fmin": 0,
        "fmax": None,
    }
    audio_cfg = {"sr": 22050, "n_fft": 1024, "win": 1024, "hop": 256, "n_mels": 80, "fmin": 0, "fmax": None}
    assert_mel_config_matches(voc_cfg, audio_cfg)

    bad_audio = dict(audio_cfg, fmax=8000)
    with pytest.raises(ValueError, match="mismatch"):
        assert_mel_config_matches(voc_cfg, bad_audio)
