"""Generate Colab/Kaggle Jupyter notebooks as pure JSON (no nbformat dependency required)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"


def _md(text: str) -> dict[str, Any]:
    lines = text.splitlines(keepends=True)
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code(text: str) -> dict[str, Any]:
    lines = text.splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _make_nb(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SETUP_CELL = """\
# Common Colab / Kaggle setup
import os, sys, pathlib

IS_KAGGLE = os.path.exists('/kaggle/working')
IS_COLAB = 'google.colab' in sys.modules

if IS_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    WORK_ROOT = pathlib.Path('/content/CS232')
    PERSIST_ROOT = pathlib.Path('/content/drive/MyDrive/CS232')
elif IS_KAGGLE:
    WORK_ROOT = pathlib.Path('/kaggle/working/CS232')
    PERSIST_ROOT = pathlib.Path('/kaggle/working/fsvc_persist')
else:
    WORK_ROOT = pathlib.Path('.').resolve()
    PERSIST_ROOT = WORK_ROOT / 'persist'

PERSIST_ROOT.mkdir(parents=True, exist_ok=True)
REPO_URL = '<REPLACE_WITH_YOUR_GITHUB_REPO_URL>'  # e.g. https://github.com/you/CS232.git

if not WORK_ROOT.exists() and not REPO_URL.startswith('<'):
    !git clone {REPO_URL} {WORK_ROOT}
elif not WORK_ROOT.exists():
    print('Set REPO_URL or copy the repo into', WORK_ROOT)

if WORK_ROOT.exists():
    %cd {WORK_ROOT}
!pip -q install -r requirements.txt
!mkdir -p external && ([ -d external/BigVGAN ] || git clone --depth 1 https://github.com/NVIDIA/BigVGAN.git external/BigVGAN)
!python -m fsvc.smoke_test
"""


def build_notebooks() -> dict[str, dict[str, Any]]:
    nb1 = _make_nb([
        _md("# 01 — Khám phá Pipeline Trích xuất Đặc trưng (Feature Pipeline)\nMinh họa trực quan Mel-spectrogram (khớp BigVGAN), so sánh 3 backend F0 (CREPE vs Harvest vs pYIN) trên clip biểu cảm, Energy, ma trận cosine ECAPA, và emotion2vec/AST."),
        _code(SETUP_CELL),
        _code("""\
import numpy as np
import matplotlib.pyplot as plt
import torch
from fsvc.config import load_config
from fsvc.audio import load_wav, mel_spectrogram, resample_audio
from fsvc.features.f0 import extract_f0
from fsvc.features.energy import frame_log_energy, normalize_energy, energy_stats

cfg = load_config()
SAMPLE_WAV = 'path/to/expressive_clip.wav'  # whisper / shout / laugh clip

if pathlib.Path(SAMPLE_WAV).exists():
    wav = load_wav(SAMPLE_WAV, sr=cfg['audio']['sr'])
    mel = mel_spectrogram(torch.from_numpy(wav), cfg['audio']).numpy()
    t_mel = mel.shape[1]
    en = normalize_energy(frame_log_energy(wav, cfg['audio']['n_fft'], cfg['audio']['hop'])[:t_mel], None)
    wav16 = resample_audio(wav, cfg['audio']['sr'], 16000)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=False)
    axes[0].plot(wav); axes[0].set_title('Waveform (22.05 kHz)')
    axes[1].imshow(mel, origin='lower', aspect='auto', cmap='magma'); axes[1].set_title('Log-Mel (80 bands, BigVGAN-exact)')
    axes[2].plot(en); axes[2].set_title('Normalized Log-RMS Energy')
    fig.tight_layout(); plt.show()

    # Compare 3 F0 backends
    plt.figure(figsize=(12, 4))
    for be in ['crepe', 'harvest', 'pyin']:
        f0, uv = extract_f0(wav16, 16000, t_mel, f0_cfg=cfg['f0'], backend=be, device='cuda' if torch.cuda.is_available() else 'cpu')
        f0_plot = np.where(uv, f0, np.nan)
        plt.plot(f0_plot, label=f'{be} (voiced={uv.mean():.2f})')
    plt.title('F0 backend comparison (50-1100 Hz)'); plt.ylabel('Hz'); plt.legend(); plt.grid(True); plt.show()
else:
    print('Set SAMPLE_WAV to an audio clip (whisper/shout/laugh) to inspect.')
"""),
        _code("""\
# Speaker ECAPA cosine similarity matrix + emotion2vec / AST demo
from fsvc.features.speaker import get_ecapa_encoder, cosine
from fsvc.features.emotion import get_emotion_analyzer, get_ast_tagger

CLIPS = []  # e.g. ['spk1_a.wav', 'spk1_b.wav', 'spk2_a.wav', 'spk2_b.wav']
if CLIPS:
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ecapa = get_ecapa_encoder(device=dev)
    embs = [ecapa.embed(resample_audio(load_wav(p, 22050), 22050, 16000)) for p in CLIPS]
    mat = np.array([[cosine(a, b) for b in embs] for a in embs])
    plt.imshow(mat, vmin=0, vmax=1, cmap='viridis'); plt.colorbar(); plt.title('ECAPA Cosine Similarity'); plt.show()

    emo = get_emotion_analyzer()
    ast = get_ast_tagger(device=dev)
    for p in CLIPS:
        w16 = resample_audio(load_wav(p, 22050), 22050, 16000)
        print(p, '-> emotion:', emo.analyze(w16)['label'], '| AST:', {k: round(v, 3) for k, v in ast.tag(w16).items() if v > 0.05})
"""),
    ])

    nb2 = _make_nb([
        _md("# 02 — Tải dữ liệu, Manifests, Splits & Tiền xử lý\nTải VCTK / EARS (ESD tải thủ công), tạo manifest, chia split speaker-disjoint, và trích cache đặc trưng (có hỗ trợ resume)."),
        _code(SETUP_CELL),
        _code("""\
# Download VCTK and a balanced subset of EARS speakers (adjust as needed)
!python -m fsvc.data.download vctk --root data/raw
!python -m fsvc.data.download esd --root data/raw  # prints manual Google Drive instructions
# Example: download first 12 EARS speakers (expand up to p107 when disk allows)
!python -m fsvc.data.download ears --root data/raw --speakers p001 p002 p003 p004 p005 p006 p007 p008 p009 p010 p011 p012
"""),
        _code("""\
# Build manifests and speaker-disjoint splits
!python -m fsvc.data.manifests --raw-root data/raw --out-dir data/manifests --datasets vctk esd ears
!python -m fsvc.data.splits --manifest-dir data/manifests --out data/splits/splits.json --datasets vctk esd ears
"""),
        _code("""\
# Resumable feature preprocessing (saves cache/<dataset>/<utt_id>.pt)
!python -m fsvc.data.preprocess --config configs/base.yaml --device cuda
# Tip: copy/sync `cache/` to PERSIST_ROOT on Drive or publish as a private Kaggle Dataset!
"""),
    ])

    nb3 = _make_nb([
        _md("# 03 — Huấn luyện & Resume (Regression → OT-CFM)\nLưu checkpoint mỗi 2k bước lên Google Drive / Kaggle output để resume giữa các session."),
        _code(SETUP_CELL),
        _code("""\
# Optional: link persisted cache & checkpoints
# !ln -sfn {PERSIST_ROOT}/cache cache
MODE = 'regression'  # 'regression' (100k steps) or 'cfm' (200k steps)
CKPT_DIR = PERSIST_ROOT / 'checkpoints' / MODE
!python -m fsvc.train --config configs/{MODE}.yaml --ckpt-dir {CKPT_DIR} --resume --device cuda
"""),
        _code("""\
# Launch TensorBoard
%load_ext tensorboard
%tensorboard --logdir {PERSIST_ROOT}/checkpoints
"""),
    ])

    nb4 = _make_nb([
        _md("# 04 — Đánh giá & Tổng hợp Kết quả\nTạo `pairs.csv` held-out (ref đích chỉ dùng neutral), chạy đánh giá `world`, `knnvc`, `ours`, (tùy chọn `seedvc`), và xuất bảng markdown + biểu đồ."),
        _code(SETUP_CELL),
        _code("""\
!python -m fsvc.eval.protocol --manifest-dir data/manifests --splits data/splits/splits.json --config configs/eval_protocol.yaml --out results/protocol/pairs.csv
"""),
        _code("""\
# Run baselines and our model
CKPT = PERSIST_ROOT / 'checkpoints' / 'cfm' / 'best.pt'
!python -m fsvc.eval.run_eval --method world --pairs results/protocol/pairs.csv --max-pairs 40 --device cuda
!python -m fsvc.eval.run_eval --method knnvc --pairs results/protocol/pairs.csv --max-pairs 40 --device cuda
if CKPT.exists():
    !python -m fsvc.eval.run_eval --method ours --ckpt {CKPT} --pairs results/protocol/pairs.csv --max-pairs 40 --device cuda
"""),
        _code("""\
# Aggregate into mean ± 95% CI markdown report
!python -m fsvc.eval.aggregate --results-root results --out results/summary.md
"""),
    ])

    nb5 = _make_nb([
        _md("# 05 — Demo Gradio\nKhởi chạy giao diện Gradio (có `--share`) cho Few-shot Expressive Voice Conversion."),
        _code(SETUP_CELL),
        _code("""\
CKPT = PERSIST_ROOT / 'checkpoints' / 'cfm' / 'best.pt'
!python -m app.demo --ckpt {CKPT} --device cuda --share
"""),
    ])

    return {
        "01_feature_pipeline.ipynb": nb1,
        "02_data_preprocess.ipynb": nb2,
        "03_train.ipynb": nb3,
        "04_eval.ipynb": nb4,
        "05_demo.ipynb": nb5,
    }


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    for name, nb in build_notebooks().items():
        path = NB_DIR / name
        path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[notebook] Wrote {path}")


if __name__ == "__main__":
    main()
