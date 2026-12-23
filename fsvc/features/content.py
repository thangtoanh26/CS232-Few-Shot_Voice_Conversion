"""Self-supervised content encoders (HuBERT-soft, WavLM layer 6, mHuBERT-147)."""

from __future__ import annotations

from typing import Any

import numpy as np

CONTENT_DIMS = {
    "hubert_soft": 256,
    "wavlm6": 1024,
    "mhubert147": 768,
}


class BaseContentEncoder:
    dim: int

    def extract(self, wav16k: np.ndarray) -> np.ndarray:  # pragma: no cover - GPU/hub model
        raise NotImplementedError


class HubertSoftEncoder(BaseContentEncoder):
    """bshall/hubert soft units (50 Hz, 256-d)."""

    dim = 256

    def __init__(self, device: str = "cuda"):
        import torch

        self.device = device
        self.model = torch.hub.load("bshall/hubert:main", "hubert_soft", trust_repo=True)
        self.model.to(device).eval()

    def extract(self, wav16k: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(np.asarray(wav16k, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            units = self.model.units(x)  # [1, T50, 256]
        return units.squeeze(0).cpu().numpy().astype(np.float32)


class WavLM6Encoder(BaseContentEncoder):
    """microsoft/wavlm-large hidden_states[6] (50 Hz, 1024-d)."""

    dim = 1024

    def __init__(self, device: str = "cuda", layer: int = 6):
        from transformers import WavLMModel

        self.device = device
        self.layer = int(layer)
        self.model = WavLMModel.from_pretrained("microsoft/wavlm-large").to(device).eval()

    def extract(self, wav16k: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(np.asarray(wav16k, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            out = self.model(x, output_hidden_states=True)
            feats = out.hidden_states[self.layer]  # [1, T50, 1024]
        return feats.squeeze(0).cpu().numpy().astype(np.float32)


class MHubert147Encoder(BaseContentEncoder):
    """utter-project/mHuBERT-147 (multilingual, 50 Hz, 768-d) for Vietnamese extension."""

    dim = 768

    def __init__(self, device: str = "cuda", layer: int = 9):
        from transformers import HubertModel

        self.device = device
        self.layer = int(layer)
        self.model = HubertModel.from_pretrained("utter-project/mHuBERT-147").to(device).eval()

    def extract(self, wav16k: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(np.asarray(wav16k, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            out = self.model(x, output_hidden_states=True)
            feats = out.hidden_states[self.layer]  # [1, T50, 768]
        return feats.squeeze(0).cpu().numpy().astype(np.float32)


_CACHE: dict[tuple[str, str, int], BaseContentEncoder] = {}


def get_content_encoder(
    name: str = "hubert_soft",
    device: str = "cuda",
    layer: int = 9,
) -> BaseContentEncoder:
    """Lazily load and cache a content encoder instance."""
    key = (name.lower(), str(device), int(layer))
    if key not in _CACHE:
        n = key[0]
        if n == "hubert_soft":
            _CACHE[key] = HubertSoftEncoder(device=device)
        elif n == "wavlm6":
            _CACHE[key] = WavLM6Encoder(device=device, layer=6)
        elif n == "mhubert147":
            _CACHE[key] = MHubert147Encoder(device=device, layer=layer)
        else:
            raise ValueError(f"Unknown content encoder: {name!r}")
    return _CACHE[key]
