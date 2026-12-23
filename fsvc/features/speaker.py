"""Speaker encoders: ECAPA-TDNN (conditioning) and WavLM-SV (independent evaluation)."""

from __future__ import annotations

import numpy as np


def l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """L2-normalize a 1-D vector or the last axis of an array."""
    x = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norm, eps)).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Cosine similarity between two 1-D vectors."""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = max(float(np.linalg.norm(va) * np.linalg.norm(vb)), eps)
    return float(np.dot(va, vb) / denom)


class ECAPAEncoder:
    """SpeechBrain 1.x ECAPA-TDNN speaker embedding (192-d, L2-normalized)."""

    dim = 192

    def __init__(self, device: str = "cuda"):
        from speechbrain.inference.speaker import EncoderClassifier

        self.device = device
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": device},
        )

    def embed(self, wav16k: np.ndarray) -> np.ndarray:
        import torch

        x = torch.from_numpy(np.asarray(wav16k, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            emb = self.model.encode_batch(x)  # [1, 1, 192]
        return l2_normalize(emb.squeeze().cpu().numpy())

    def embed_references(
        self,
        wavs16k: list[np.ndarray],
        sr: int = 16000,
        chunk_s: float = 3.0,
    ) -> np.ndarray:
        """Chunk reference utterances into ``chunk_s`` windows, average embeddings, and L2-norm."""
        chunk_len = max(1, int(round(sr * chunk_s)))
        min_len = max(1, int(round(sr * 0.5)))
        embs: list[np.ndarray] = []
        for wav in wavs16k:
            w = np.asarray(wav, dtype=np.float32).reshape(-1)
            if w.size < min_len:
                continue
            if w.size <= chunk_len:
                embs.append(self.embed(w))
            else:
                for start in range(0, w.size, chunk_len):
                    seg = w[start : start + chunk_len]
                    if seg.size >= min_len:
                        embs.append(self.embed(seg))
        if not embs:
            return np.zeros(self.dim, dtype=np.float32)
        return l2_normalize(np.mean(np.stack(embs, axis=0), axis=0))


class WavLMSVEncoder:
    """Independent speaker verification encoder (microsoft/wavlm-base-plus-sv) for evaluation."""

    def __init__(self, device: str = "cuda"):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.device = device
        name = "microsoft/wavlm-base-plus-sv"
        self.extractor = AutoFeatureExtractor.from_pretrained(name)
        self.model = WavLMForXVector.from_pretrained(name).to(device).eval()

    def embed(self, wav16k: np.ndarray, sr: int = 16000) -> np.ndarray:
        import torch

        inputs = self.extractor(
            np.asarray(wav16k, dtype=np.float32),
            sampling_rate=sr,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            emb = self.model(**inputs).embeddings  # [1, 512]
        return l2_normalize(emb.squeeze(0).cpu().numpy())


_ECAPA_CACHE: dict[str, ECAPAEncoder] = {}
_WAVLM_SV_CACHE: dict[str, WavLMSVEncoder] = {}


def get_ecapa_encoder(device: str = "cuda") -> ECAPAEncoder:
    if device not in _ECAPA_CACHE:
        _ECAPA_CACHE[device] = ECAPAEncoder(device=device)
    return _ECAPA_CACHE[device]


def get_wavlm_sv_encoder(device: str = "cuda") -> WavLMSVEncoder:
    if device not in _WAVLM_SV_CACHE:
        _WAVLM_SV_CACHE[device] = WavLMSVEncoder(device=device)
    return _WAVLM_SV_CACHE[device]
