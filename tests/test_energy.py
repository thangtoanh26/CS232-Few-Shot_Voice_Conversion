"""Unit tests for frame-level log-RMS energy utilities."""

import math

import numpy as np

from fsvc.features.energy import energy_stats, frame_log_energy, normalize_energy


def test_sine_rms_matches_a_over_sqrt2():
    sr = 22050
    amp = 0.6
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    wav = amp * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    log_e = frame_log_energy(wav, n_fft=1024, hop=256)
    # Check interior frames away from padding edges
    rms_est = np.exp(log_e[5:-5])
    expected = amp / math.sqrt(2.0)
    assert np.allclose(rms_est, expected, rtol=0.03)


def test_normalize_energy_zero_mean_unit_std():
    e = np.array([-4.0, -3.0, -2.0, -1.0, 0.0], dtype=np.float32)
    st = energy_stats(e)
    z = normalize_energy(e, st)
    assert abs(float(np.mean(z))) < 1e-5
    assert abs(float(np.std(z)) - 1.0) < 1e-5
