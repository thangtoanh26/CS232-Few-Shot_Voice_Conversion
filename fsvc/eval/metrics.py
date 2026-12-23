"""Objective VC metrics (pure numpy core functions + optional pretrained model wrappers)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from fsvc.features.align import interp_to_length


def _align_1d_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(a, dtype=np.float64).reshape(-1)
    xb = np.asarray(b, dtype=np.float64).reshape(-1)
    n = min(xa.size, xb.size)
    return xa[:n], xb[:n]


def pearson_corr(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Compute Pearson correlation coefficient between two 1-D arrays."""
    xa, xb = _align_1d_pair(a, b)
    if xa.size < 2:
        return float("nan")
    xa = xa - np.mean(xa)
    xb = xb - np.mean(xb)
    denom = float(np.sqrt(np.sum(xa * xa) * np.sum(xb * xb)))
    if denom < eps:
        return float("nan")
    return float(np.sum(xa * xb) / denom)


def logf0_metrics(
    f0_src: np.ndarray,
    uv_src: np.ndarray,
    f0_out: np.ndarray,
    uv_out: np.ndarray,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute z-norm log-F0 Pearson correlation, VDE, and mean-removed F0 RMSE in cents."""
    fs, fo = _align_1d_pair(f0_src, f0_out)
    us, uo = _align_1d_pair(uv_src.astype(bool), uv_out.astype(bool))
    if fs.size == 0:
        return {"f0_corr": float("nan"), "vde": float("nan"), "f0_rmse_cents": float("nan")}

    vde = float(np.mean(us.astype(bool) != uo.astype(bool)))
    both = us.astype(bool) & uo.astype(bool) & (fs > 0.0) & (fo > 0.0) & np.isfinite(fs) & np.isfinite(fo)
    if np.sum(both) < 2:
        return {"f0_corr": float("nan"), "vde": vde, "f0_rmse_cents": float("nan")}

    ls = np.log(fs[both])
    lo = np.log(fo[both])
    zs = (ls - np.mean(ls)) / max(float(np.std(ls)), eps)
    zo = (lo - np.mean(lo)) / max(float(np.std(lo)), eps)
    corr = pearson_corr(zs, zo, eps=eps)

    # Mean-removed RMSE in cents (1200 cents per octave)
    l2s = np.log2(fs[both])
    l2o = np.log2(fo[both])
    diff_cents = 1200.0 * ((l2o - np.mean(l2o)) - (l2s - np.mean(l2s)))
    rmse_cents = float(np.sqrt(np.mean(diff_cents * diff_cents)))
    return {"f0_corr": corr, "vde": vde, "f0_rmse_cents": rmse_cents}


def energy_pearson(en_src: np.ndarray, en_out: np.ndarray) -> float:
    """Compute Pearson correlation between source and output frame log-energy contours."""
    if np.size(en_src) == 0 or np.size(en_out) == 0:
        return float("nan")
    out_aligned = interp_to_length(np.asarray(en_out, dtype=np.float32), int(np.size(en_src)))
    return pearson_corr(en_src, out_aligned)


def mean_ci95(values: list[float] | np.ndarray) -> tuple[float, float]:
    """Return ``(mean, half_width_95_ci)`` ignoring NaN values."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(arr))
    if arr.size == 1:
        return mean, 0.0
    se = float(np.std(arr, ddof=1)) / math.sqrt(float(arr.size))
    return mean, 1.96 * se


def mcd_dtw(mfcc_ref: np.ndarray, mfcc_out: np.ndarray) -> float:
    """Compute Mel-Cepstral Distortion (dB) with simple Euclidean DTW alignment."""
    a = np.asarray(mfcc_ref, dtype=np.float64)  # [T1, D]
    b = np.asarray(mfcc_out, dtype=np.float64)  # [T2, D]
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] == 0 or b.shape[0] == 0:
        return float("nan")
    # Pairwise Euclidean distance matrix
    diff = a[:, None, :] - b[None, :, :]
    cost = np.sqrt(np.sum(diff * diff, axis=-1))
    t1, t2 = cost.shape
    dp = np.full((t1 + 1, t2 + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, t1 + 1):
        for j in range(1, t2 + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    # Backtrack length
    i, j, steps = t1, t2, 0
    while i > 0 or j > 0:
        steps += 1
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            prev = np.argmin([dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]])
            if prev == 0:
                i, j = i - 1, j - 1
            elif prev == 1:
                i -= 1
            else:
                j -= 1
    k = 10.0 * math.sqrt(2.0) / math.log(10.0)
    return float(k * dp[t1, t2] / max(steps, 1))


class EvalModels:
    """Lazy bundle of pretrained evaluation models (Whisper, WavLM-SV, emotion2vec, AST, UTMOS)."""

    def __init__(self, eval_cfg: dict[str, Any] | None = None, device: str = "cuda"):
        self.cfg = eval_cfg or {}
        self.device = device
        self._whisper = None
        self._wavlm_sv = None
        self._emo = None
        self._ast = None
        self._utmos = None

    def asr_wer_cer(self, wav16k: np.ndarray, ref_text: str) -> dict[str, float]:
        import jiwer
        from transformers import pipeline
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

        if not ref_text.strip():
            return {"wer": float("nan"), "cer": float("nan")}
        if self._whisper is None:
            model_name = self.cfg.get("whisper", "openai/whisper-large-v3-turbo")
            dev = 0 if str(self.device).startswith("cuda") else -1
            self._whisper = pipeline("automatic-speech-recognition", model=model_name, device=dev)
        hyp = self._whisper({"raw": np.asarray(wav16k, dtype=np.float32), "sampling_rate": 16000})["text"]
        norm = EnglishTextNormalizer()
        rn, hn = norm(ref_text), norm(hyp)
        if not rn.strip():
            return {"wer": float("nan"), "cer": float("nan")}
        return {"wer": float(jiwer.wer(rn, hn)), "cer": float(jiwer.cer(rn, hn))}

    def secs(self, wav_out16k: np.ndarray, wav_ref16k: np.ndarray) -> float:
        from fsvc.features.speaker import cosine, get_wavlm_sv_encoder

        if self._wavlm_sv is None:
            self._wavlm_sv = get_wavlm_sv_encoder(device=self.device)
        return cosine(self._wavlm_sv.embed(wav_out16k), self._wavlm_sv.embed(wav_ref16k))

    def emotion_compare(self, wav_src16k: np.ndarray, wav_out16k: np.ndarray) -> dict[str, Any]:
        from fsvc.features.emotion import get_emotion_analyzer
        from fsvc.features.speaker import cosine

        if self._emo is None:
            self._emo = get_emotion_analyzer(self.cfg.get("emotion2vec", "emotion2vec/emotion2vec_plus_base"))
        es = self._emo.analyze(wav_src16k, sr=16000)
        eo = self._emo.analyze(wav_out16k, sr=16000)
        return {
            "emo_src": es["label"],
            "emo_out": eo["label"],
            "emo_match": float(es["label"] == eo["label"]),
            "emo_cosine": cosine(es["embedding"], eo["embedding"]),
        }

    def ast_tags(self, wav16k: np.ndarray) -> dict[str, float]:
        from fsvc.features.emotion import get_ast_tagger

        if self._ast is None:
            self._ast = get_ast_tagger(
                self.cfg.get("ast", "MIT/ast-finetuned-audioset-10-10-0.4593"), device=self.device
            )
        return self._ast.tag(wav16k, sr=16000)

    def utmos(self, wav16k: np.ndarray) -> float:
        import torch

        if self._utmos is None:
            repo = self.cfg.get("utmos_repo", "tarepan/SpeechMOS:v1.2.0")
            self._utmos = torch.hub.load(repo, "utmos22_strong", trust_repo=True)
            self._utmos.to(self.device).eval()
        x = torch.from_numpy(np.asarray(wav16k, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            score = self._utmos(x, sr=16000)
        return float(score.squeeze().item())
