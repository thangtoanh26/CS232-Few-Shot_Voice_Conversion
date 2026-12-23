"""Resumable offline feature preprocessing CLI (run on Colab/Kaggle GPU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from fsvc.audio import load_wav, mel_spectrogram, preprocess_wav, resample_audio
from fsvc.config import load_config
from fsvc.data.manifests import read_manifest
from fsvc.data.perturb import perturb_waveform
from fsvc.features.content import get_content_encoder
from fsvc.features.energy import energy_stats, frame_log_energy
from fsvc.features.f0 import extract_f0, logf0_stats
from fsvc.features.speaker import get_ecapa_encoder


def preprocess_dataset(
    cfg: dict[str, Any],
    datasets: list[str] | None = None,
    device: str = "cuda",
    max_utts: int | None = None,
) -> None:
    import torch

    audio_cfg = cfg["audio"]
    f0_cfg = cfg["f0"]
    sr = int(audio_cfg["sr"])
    ssl_sr = int(audio_cfg["ssl_sr"])
    n_fft = int(audio_cfg["n_fft"])
    hop = int(audio_cfg["hop"])

    manifest_dir = Path(cfg["paths"]["data_root"]) / "manifests"
    splits_path = Path(cfg["paths"]["data_root"]) / "splits" / "splits.json"
    cache_root = Path(cfg["paths"]["cache_root"])
    stats_dir = cache_root / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    train_speakers: set[str] = set()
    if splits_path.exists():
        splits = json.loads(splits_path.read_text(encoding="utf-8"))
        for ds_info in splits.get("datasets", {}).values():
            train_speakers.update(ds_info.get("train", []))

    content_enc = get_content_encoder(
        cfg["content"]["backend"], device=device, layer=int(cfg["content"].get("layer", 9))
    )
    ecapa_enc = get_ecapa_encoder(device=device)
    rng = np.random.default_rng(int(cfg.get("seed", 1234)))

    ds_list = datasets or cfg["data"].get("datasets", ["vctk", "esd", "ears"])
    for ds in ds_list:
        csv_path = manifest_dir / f"{ds}.csv"
        if not csv_path.exists():
            print(f"[skip] Missing manifest: {csv_path}")
            continue
        rows = read_manifest(csv_path)
        if max_utts is not None:
            rows = rows[:max_utts]
        ds_cache = cache_root / ds
        ds_cache.mkdir(parents=True, exist_ok=True)

        for r in tqdm(rows, desc=f"preprocess:{ds}"):
            utt_id = r["utt_id"]
            out_pt = ds_cache / f"{utt_id}.pt"
            if out_pt.exists():
                continue
            wav_path = Path(r["path"])
            if not wav_path.exists():
                continue

            wav = load_wav(wav_path, sr=sr)
            wav = preprocess_wav(wav, sr, audio_cfg)
            if wav.size < n_fft:
                continue

            wav_t = torch.from_numpy(wav).to(device)
            mel = mel_spectrogram(wav_t, audio_cfg).cpu()  # [80, T_mel]
            t_mel = int(mel.shape[-1])
            energy = frame_log_energy(wav, n_fft=n_fft, hop=hop)[:t_mel]
            if energy.size < t_mel:
                energy = np.pad(energy, (0, t_mel - energy.size), mode="edge")

            wav16 = resample_audio(wav, sr, ssl_sr)
            f0, uv = extract_f0(wav16, ssl_sr, target_len=t_mel, f0_cfg=f0_cfg, device=device)

            c_orig = content_enc.extract(wav16)
            wav16_p1 = perturb_waveform(wav16, ssl_sr, rng=rng)
            c_p1 = content_enc.extract(wav16_p1)
            wav16_p2 = perturb_waveform(wav16, ssl_sr, rng=rng)
            c_p2 = content_enc.extract(wav16_p2)

            ecapa = ecapa_enc.embed(wav16)

            item = {
                "utt_id": utt_id,
                "dataset": ds,
                "speaker": r["speaker"],
                "category": r.get("category", "neutral"),
                "duration": float(wav.size) / float(sr),
                "mel": mel.to(torch.float16),
                "f0": torch.from_numpy(f0.astype(np.float32)),
                "uv": torch.from_numpy(uv.astype(bool)),
                "energy": torch.from_numpy(energy.astype(np.float16)),
                "content": {
                    "orig": torch.from_numpy(c_orig.astype(np.float16)),
                    "p1": torch.from_numpy(c_p1.astype(np.float16)),
                    "p2": torch.from_numpy(c_p2.astype(np.float16)),
                },
                "ecapa": torch.from_numpy(ecapa.astype(np.float16)),
            }
            torch.save(item, out_pt)

    # Compute speaker_stats.json and mel_stats.pt on TRAIN speakers only
    compute_cache_stats(cfg, ds_list, train_speakers)


def compute_cache_stats(
    cfg: dict[str, Any],
    datasets: list[str],
    train_speakers: set[str],
) -> None:
    import torch

    cache_root = Path(cfg["paths"]["cache_root"])
    stats_dir = cache_root / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    f0_cfg = cfg["f0"]

    spk_f0: dict[str, list[np.ndarray]] = {}
    spk_uv: dict[str, list[np.ndarray]] = {}
    spk_en: dict[str, list[np.ndarray]] = {}

    mel_sum = None
    mel_sq = None
    mel_count = 0

    for ds in datasets:
        ds_cache = cache_root / ds
        if not ds_cache.exists():
            continue
        for pt in tqdm(sorted(ds_cache.glob("*.pt")), desc=f"stats:{ds}"):
            item = torch.load(pt, map_location="cpu", weights_only=False)
            spk = item["speaker"]
            if train_speakers and spk not in train_speakers:
                continue
            f0 = item["f0"].numpy().astype(np.float32)
            uv = item["uv"].numpy().astype(bool)
            en = item["energy"].numpy().astype(np.float32)
            spk_f0.setdefault(spk, []).append(f0)
            spk_uv.setdefault(spk, []).append(uv)
            spk_en.setdefault(spk, []).append(en)

            mel = item["mel"].to(torch.float64).numpy()  # [80, T]
            if mel_sum is None:
                mel_sum = np.zeros(mel.shape[0], dtype=np.float64)
                mel_sq = np.zeros(mel.shape[0], dtype=np.float64)
            mel_sum += mel.sum(axis=1)
            mel_sq += (mel * mel).sum(axis=1)
            mel_count += mel.shape[1]

    speaker_stats: dict[str, Any] = {}
    for spk in sorted(spk_f0.keys()):
        f0_all = np.concatenate(spk_f0[spk])
        uv_all = np.concatenate(spk_uv[spk])
        f0_st = logf0_stats(
            f0_all,
            uv_all,
            min_voiced_ratio=float(f0_cfg["min_voiced_ratio"]),
            sigma_floor=float(f0_cfg["sigma_floor"]),
        )
        en_st = energy_stats(spk_en[spk], sigma_floor=float(f0_cfg["sigma_floor"]))
        speaker_stats[spk] = {"f0": f0_st, "energy": en_st}

    (stats_dir / "speaker_stats.json").write_text(json.dumps(speaker_stats, indent=2), encoding="utf-8")
    print(f"[stats] Wrote speaker_stats.json ({len(speaker_stats)} speakers)")

    if mel_sum is not None and mel_sq is not None and mel_count > 0:
        mean = mel_sum / mel_count
        var = np.maximum(mel_sq / mel_count - mean * mean, 1e-6)
        std = np.sqrt(var)
        torch.save(
            {"mean": torch.from_numpy(mean.astype(np.float32)), "std": torch.from_numpy(std.astype(np.float32))},
            stats_dir / "mel_stats.pt",
        )
        print(f"[stats] Wrote mel_stats.pt (frames={mel_count})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess manifests into cached feature tensors.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-utts", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    preprocess_dataset(cfg, datasets=args.datasets, device=args.device, max_utts=args.max_utts)


if __name__ == "__main__":
    main()
