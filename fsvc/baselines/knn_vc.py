"""Strong non-trained baseline wrapper: bshall/knn-vc via torch.hub."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from fsvc.audio import resample_audio

_KNN_VC_CACHE: dict[str, Any] = {}


def _load_knn_vc(device: str = "cuda"):
    import torch

    if device not in _KNN_VC_CACHE:
        _KNN_VC_CACHE[device] = torch.hub.load(
            "bshall/knn-vc",
            "knn_vc",
            prematched=True,
            trust_repo=True,
            pretrained=True,
            device=device,
        )
    return _KNN_VC_CACHE[device]


def knnvc_convert(
    source_path: str | Path,
    ref_paths: list[str | Path],
    target_sr: int = 22050,
    topk: int = 4,
    device: str = "cuda",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run kNN-VC at 16 kHz and resample output to ``target_sr``."""
    model = _load_knn_vc(device=device)
    query_seq = model.get_features(str(source_path))
    matching_set = model.get_matching_set([str(p) for p in ref_paths])
    out_16k = model.match(query_seq, matching_set, topk=int(topk))
    wav_16k = out_16k.squeeze().detach().cpu().numpy().astype(np.float32)
    wav = resample_audio(wav_16k, 16000, int(target_sr))
    return wav, {"topk": topk, "native_sr": 16000}
