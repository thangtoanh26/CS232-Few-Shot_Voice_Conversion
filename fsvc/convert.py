"""Unified conversion entrypoint supporting world, knnvc, ours, and optional seedvc."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from fsvc.audio import load_wav, mel_spectrogram, preprocess_wav, resample_audio
from fsvc.config import load_config
from fsvc.features.align import interp_to_length
from fsvc.features.energy import energy_stats, frame_log_energy, normalize_energy
from fsvc.features.f0 import convert_f0, extract_f0, f0_to_coarse, logf0_stats

logger = logging.getLogger(__name__)


def _ours_convert(
    source_path: str | Path,
    ref_paths: list[str | Path],
    source_ref_paths: list[str | Path] | None,
    semitone_shift: float,
    cfg: dict[str, Any],
    ckpt_path: str | Path | None,
    cfm_steps: int,
    cfg_scale: float,
    adapt_delta: str | Path | None,
    device: str,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    import torch

    from fsvc.features.content import get_content_encoder
    from fsvc.features.speaker import get_ecapa_encoder
    from fsvc.models.decoder import VCDecoder
    from fsvc.models.vocoder import get_vocoder

    if ckpt_path is None:
        raise ValueError("method='ours' requires a checkpoint path (ckpt=...).")

    audio_cfg = cfg["audio"]
    f0_cfg = cfg["f0"]
    sr = int(audio_cfg["sr"])
    ssl_sr = int(audio_cfg["ssl_sr"])
    n_fft = int(audio_cfg["n_fft"])
    hop = int(audio_cfg["hop"])
    sigma_floor = float(f0_cfg.get("sigma_floor", 0.05))
    min_vr = float(f0_cfg.get("min_voiced_ratio", 0.05))

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = ckpt.get("config", cfg)
    model = VCDecoder(model_cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])
    if adapt_delta is not None:
        delta_obj = torch.load(adapt_delta, map_location=device, weights_only=False)
        model.load_state_dict(delta_obj["delta"], strict=False)

    mel_stats_path = Path(cfg["paths"]["cache_root"]) / "stats" / "mel_stats.pt"
    if mel_stats_path.exists():
        ms = torch.load(mel_stats_path, map_location="cpu", weights_only=False)
        mel_mean = ms["mean"].numpy().astype(np.float32)
        mel_std = ms["std"].numpy().astype(np.float32)
    else:
        mel_mean = np.zeros(int(audio_cfg["n_mels"]), dtype=np.float32)
        mel_std = np.ones(int(audio_cfg["n_mels"]), dtype=np.float32)

    src_wav = preprocess_wav(load_wav(source_path, sr=sr), sr, audio_cfg)
    mel_src = mel_spectrogram(torch.from_numpy(src_wav).to(device), audio_cfg).cpu().numpy()
    t_mel = mel_src.shape[1]
    en_src = frame_log_energy(src_wav, n_fft=n_fft, hop=hop)[:t_mel]
    if en_src.size < t_mel:
        en_src = np.pad(en_src, (0, t_mel - en_src.size), mode="edge")
    src_wav16 = resample_audio(src_wav, sr, ssl_sr)
    f0_src, uv_src = extract_f0(src_wav16, ssl_sr, target_len=t_mel, f0_cfg=f0_cfg, device=device)

    # Source stats (warn if falling back to utterance-level stats)
    if source_ref_paths:
        sr_f0s, sr_uvs, sr_ens = [], [], []
        for sp in source_ref_paths:
            sw = preprocess_wav(load_wav(sp, sr=sr), sr, audio_cfg)
            sw16 = resample_audio(sw, sr, ssl_sr)
            sf0, suv = extract_f0(sw16, ssl_sr, max(8, len(sw) // hop), f0_cfg=f0_cfg, device=device)
            sr_f0s.append(sf0)
            sr_uvs.append(suv)
            sr_ens.append(frame_log_energy(sw, n_fft=n_fft, hop=hop))
        src_f0_stats = logf0_stats(np.concatenate(sr_f0s), np.concatenate(sr_uvs), min_vr, sigma_floor)
        src_en_stats = energy_stats(sr_ens, sigma_floor)
    else:
        logger.warning(
            "source_ref_paths not provided: computing F0/energy stats from the single source utterance. "
            "Overall emotional pitch/loudness level may be pulled toward the target speaker."
        )
        src_f0_stats = logf0_stats(f0_src, uv_src, min_vr, sigma_floor)
        src_en_stats = energy_stats(en_src, sigma_floor)

    # Target reference stats & ECAPA embedding
    ref_wavs16, tg_f0s, tg_uvs = [], [], []
    for rp in ref_paths:
        rw = preprocess_wav(load_wav(rp, sr=sr), sr, audio_cfg)
        rw16 = resample_audio(rw, sr, ssl_sr)
        rf0, ruv = extract_f0(rw16, ssl_sr, max(8, len(rw) // hop), f0_cfg=f0_cfg, device=device)
        ref_wavs16.append(rw16)
        tg_f0s.append(rf0)
        tg_uvs.append(ruv)
    tgt_f0_stats = logf0_stats(np.concatenate(tg_f0s), np.concatenate(tg_uvs), min_vr, sigma_floor)

    f0_conv = convert_f0(f0_src, uv_src, src_f0_stats, tgt_f0_stats, semitone_shift=semitone_shift, sigma_floor=sigma_floor)
    f0_coarse = f0_to_coarse(
        f0_conv, n_bins=int(model_cfg["model"].get("f0_bins", 256)),
        fmin=float(f0_cfg["fmin"]), fmax=float(f0_cfg["fmax"]),
    )
    en_z = normalize_energy(en_src, src_en_stats, sigma_floor=sigma_floor)

    content_enc = get_content_encoder(
        model_cfg["content"]["backend"], device=device, layer=int(model_cfg["content"].get("layer", 9))
    )
    content = interp_to_length(content_enc.extract(src_wav16), t_mel)

    ecapa_enc = get_ecapa_encoder(device=device)
    spk_emb = ecapa_enc.embed_references(
        ref_wavs16, sr=ssl_sr, chunk_s=float(cfg["speaker"].get("ref_chunk_s", 3.0))
    )

    mel_norm = model.sample(
        content=torch.from_numpy(content).unsqueeze(0).to(device),
        f0_coarse=torch.from_numpy(f0_coarse).unsqueeze(0).to(device),
        uv=torch.from_numpy(uv_src.astype(np.int64)).unsqueeze(0).to(device),
        energy=torch.from_numpy(en_z).unsqueeze(0).to(device),
        spk_emb=torch.from_numpy(spk_emb).unsqueeze(0).to(device),
        mask=torch.ones(1, t_mel, dtype=torch.bool, device=device),
        n_steps=int(cfm_steps),
        cfg_scale=float(cfg_scale),
    ).squeeze(0).cpu().numpy()  # [T, 80]

    mel_out = (mel_norm * mel_std[None, :] + mel_mean[None, :]).T  # [80, T]
    vocoder = get_vocoder(cfg, device=device)
    wav_out = vocoder.mel_to_wav(mel_out)
    return wav_out, sr, {"f0_src": f0_src, "f0_expected": f0_conv, "mel_src": mel_src, "mel_out": mel_out}


def convert(
    source_path: str | Path,
    ref_paths: list[str | Path],
    method: str = "ours",
    source_ref_paths: list[str | Path] | None = None,
    semitone_shift: float = 0.0,
    ckpt: str | Path | None = None,
    cfm_steps: int = 16,
    cfg_scale: float = 0.7,
    adapt_delta: str | Path | None = None,
    config_path: str | Path | None = None,
    device: str = "cuda",
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Unified VC API returning ``(wav_float32, sr, info_dict)``."""
    cfg = load_config(config_path)
    sr = int(cfg["audio"]["sr"])
    method = method.lower()

    if method == "ours":
        return _ours_convert(
            source_path=source_path,
            ref_paths=ref_paths,
            source_ref_paths=source_ref_paths,
            semitone_shift=semitone_shift,
            cfg=cfg,
            ckpt_path=ckpt,
            cfm_steps=cfm_steps,
            cfg_scale=cfg_scale,
            adapt_delta=adapt_delta,
            device=device,
        )
    if method == "world":
        from fsvc.baselines.world_vc import world_convert

        src_wav = preprocess_wav(load_wav(source_path, sr=sr), sr, cfg["audio"])
        ref_wavs = [preprocess_wav(load_wav(p, sr=sr), sr, cfg["audio"]) for p in ref_paths]
        src_refs = (
            [preprocess_wav(load_wav(p, sr=sr), sr, cfg["audio"]) for p in source_ref_paths]
            if source_ref_paths
            else None
        )
        wav_out, info = world_convert(
            src_wav, ref_wavs, sr=sr, hop=int(cfg["audio"]["hop"]),
            f0_cfg=cfg["f0"], src_ref_wavs=src_refs, semitone_shift=semitone_shift, device=device,
        )
        return wav_out, sr, info
    if method == "knnvc":
        from fsvc.baselines.knn_vc import knnvc_convert

        wav_out, info = knnvc_convert(source_path, ref_paths, target_sr=sr, device=device)
        return wav_out, sr, info
    if method == "seedvc":
        from fsvc.baselines.seed_vc import seedvc_convert

        wav_out, info = seedvc_convert(source_path, ref_paths[0], target_sr=sr)
        return wav_out, sr, info
    raise ValueError(f"Unknown method: {method!r}. Expected one of world, knnvc, ours, seedvc.")
