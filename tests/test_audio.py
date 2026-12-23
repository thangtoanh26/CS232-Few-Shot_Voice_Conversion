"""Audio mel-spectrogram tests (skipped if torch or librosa is unavailable)."""

import pytest

torch = pytest.importorskip("torch")
librosa = pytest.importorskip("librosa")

from fsvc.audio import mel_spectrogram


def test_mel_spectrogram_shape():
    audio_cfg = {"sr": 22050, "n_fft": 1024, "win": 1024, "hop": 256, "n_mels": 80, "fmin": 0, "fmax": None}
    wav = torch.randn(22050)
    mel = mel_spectrogram(wav, audio_cfg)
    assert mel.shape[0] == 80
    assert mel.shape[1] == 22050 // 256
    assert torch.isfinite(mel).all()
