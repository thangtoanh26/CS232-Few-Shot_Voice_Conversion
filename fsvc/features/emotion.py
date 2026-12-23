"""Emotion recognition (emotion2vec) and paralinguistic audio tagging (AST)."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from fsvc.audio import save_wav

TARGET_AST_LABELS = (
    "Laughter",
    "Breathing",
    "Whispering",
    "Shout",
    "Yell",
    "Screaming",
    "Sigh",
    "Crying sobbing",
    "Speech",
)


def _norm_label(label: str) -> str:
    return re.sub(r"[,]", "", label).strip().lower()


class Emotion2VecAnalyzer:
    """Wrapper around ``emotion2vec/emotion2vec_plus_base`` via funasr."""

    def __init__(self, model_name: str = "emotion2vec/emotion2vec_plus_base"):
        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise ImportError(
                "funasr is required for emotion2vec. Install with: pip install funasr modelscope"
            ) from exc
        self.model = AutoModel(model=model_name, hub="hf")

    def analyze(self, wav_or_path: np.ndarray | str | Path, sr: int = 16000) -> dict[str, Any]:
        """Return dict with keys ``label``, ``scores``, and ``embedding`` (768-d np.ndarray)."""
        tmp_path: Path | None = None
        if isinstance(wav_or_path, (str, Path)):
            audio_path = str(wav_or_path)
        else:
            fd = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_path = Path(fd.name)
            fd.close()
            save_wav(tmp_path, np.asarray(wav_or_path, dtype=np.float32), sr)
            audio_path = str(tmp_path)

        try:
            res = self.model.generate(
                audio_path,
                output_dir=None,
                granularity="utterance",
                extract_embedding=True,
            )
            item = res[0] if isinstance(res, list) else res
            labels = item.get("labels", [])
            scores = item.get("scores", [])
            feats = np.asarray(item.get("feats", np.zeros(768)), dtype=np.float32).reshape(-1)
            score_map = {str(lbl): float(sc) for lbl, sc in zip(labels, scores)}
            best_label = max(score_map, key=score_map.get) if score_map else "unknown"
            # Strip bilingual prefix like "生气/angry" if present
            short_label = best_label.split("/")[-1].strip().lower()
            return {"label": short_label, "raw_label": best_label, "scores": score_map, "embedding": feats}
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


class ASTTagger:
    """Wrapper around AudioSet AST classifier for paralinguistic events."""

    def __init__(
        self,
        model_name: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
        device: str | int = 0,
    ):
        from transformers import pipeline

        dev = 0 if str(device).startswith("cuda") else -1
        self.pipe = pipeline("audio-classification", model=model_name, device=dev, top_k=None)

    def tag(self, wav16k: np.ndarray, sr: int = 16000) -> dict[str, float]:
        """Return probabilities for ``TARGET_AST_LABELS`` (case/comma-insensitive matching)."""
        outputs = self.pipe({"raw": np.asarray(wav16k, dtype=np.float32), "sampling_rate": int(sr)})
        raw_map = {_norm_label(o["label"]): float(o["score"]) for o in outputs}
        return {lbl: raw_map.get(_norm_label(lbl), 0.0) for lbl in TARGET_AST_LABELS}


_EMO_CACHE: dict[str, Emotion2VecAnalyzer] = {}
_AST_CACHE: dict[tuple[str, str], ASTTagger] = {}


def get_emotion_analyzer(model_name: str = "emotion2vec/emotion2vec_plus_base") -> Emotion2VecAnalyzer:
    if model_name not in _EMO_CACHE:
        _EMO_CACHE[model_name] = Emotion2VecAnalyzer(model_name=model_name)
    return _EMO_CACHE[model_name]


def get_ast_tagger(
    model_name: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
    device: str = "cuda",
) -> ASTTagger:
    key = (model_name, str(device))
    if key not in _AST_CACHE:
        _AST_CACHE[key] = ASTTagger(model_name=model_name, device=device)
    return _AST_CACHE[key]
