"""F0 backend tests (skipped if librosa or pyworld is unavailable)."""

import numpy as np
import pytest

from fsvc.features.f0 import extract_f0


def _sine(freq_hz=220.0, sr=16000, dur=0.5):
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    return 0.5 * np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32)


def test_pyin_tracks_sine():
    pytest.importorskip("librosa")
    wav = _sine(220.0)
    f0, uv = extract_f0(wav, 16000, target_len=40, backend="pyin")
    assert f0.shape == (40,) and uv.shape == (40,)
    assert uv.mean() > 0.5
    assert abs(float(np.median(f0[uv])) - 220.0) < 15.0


def test_harvest_tracks_sine():
    pytest.importorskip("pyworld")
    wav = _sine(220.0)
    f0, uv = extract_f0(wav, 16000, target_len=40, backend="harvest")
    assert f0.shape == (40,) and uv.shape == (40,)
    assert uv.mean() > 0.5
    assert abs(float(np.median(f0[uv])) - 220.0) < 15.0
