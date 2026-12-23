"""Unit tests for feature and F0 time-axis alignment."""

import numpy as np

from fsvc.features.align import interp_f0_to_length, interp_to_length


def test_interp_to_length_shape_and_endpoints():
    x = np.stack([np.linspace(0.0, 1.0, 10), np.linspace(10.0, 20.0, 10)], axis=1).astype(np.float32)
    y = interp_to_length(x, 25)
    assert y.shape == (25, 2)
    assert np.allclose(y[0], x[0])
    assert np.allclose(y[-1], x[-1])


def test_interp_f0_preserves_uv_and_interpolates_log_domain():
    f0 = np.array([100.0, 0.0, 0.0, 400.0], dtype=np.float32)
    uv = np.array([True, False, False, True], dtype=bool)
    f0_out, uv_out = interp_f0_to_length(f0, uv, 4)
    assert f0_out.shape == (4,)
    assert np.array_equal(uv_out, uv)
    assert f0_out[1] == 0.0 and f0_out[2] == 0.0
    assert abs(float(f0_out[0]) - 100.0) < 1e-4
    assert abs(float(f0_out[3]) - 400.0) < 1e-4

    # Upsample to 7 frames and confirm geometric progression on voiced frames
    f0_all = np.array([100.0, 400.0], dtype=np.float32)
    uv_all = np.array([True, True], dtype=bool)
    f0_mid, uv_mid = interp_f0_to_length(f0_all, uv_all, 3)
    assert np.all(uv_mid)
    # Midpoint in log domain of 100 and 400 is sqrt(100*400) = 200
    assert abs(float(f0_mid[1]) - 200.0) < 1e-3
