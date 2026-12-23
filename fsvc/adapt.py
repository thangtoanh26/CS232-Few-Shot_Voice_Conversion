"""Few-shot target speaker adaptation: fine-tune only AdaLN and speaker projection."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np

from fsvc.audio import load_wav, mel_spectrogram, preprocess_wav, resample_audio
from fsvc.config import load_config
from fsvc.features.align import interp_to_length
from fsvc.features.content import get_content_encoder
from fsvc.features.energy import energy_stats, frame_log_energy, normalize_energy
from fsvc.features.f0 import extract_f0, f0_to_coarse
from fsvc.features.speaker import get_ecapa_encoder


def adapt_speaker(
    cfg: dict[str, Any],
    ckpt_path: Path,
    ref_paths: list[Path],
    out_delta_path: Path,
    steps: int = 600,
    lr: float = 1e-4,
    device: str = "cuda",
) -> Path:
    """Fine-tune only AdaLN projections and speaker projection on >=30s target audio."""
    import torch

    from fsvc.models.decoder import VCDecoder

    audio_cfg = cfg["audio"]
    sr = int(audio_cfg["sr"])
    ssl_sr = int(audio_cfg["ssl_sr"])
    n_fft = int(audio_cfg["n_fft"])
    hop = int(audio_cfg["hop"])
    f0_cfg = cfg["f0"]

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = ckpt.get("config", cfg)
    model = VCDecoder(model_cfg).to(device)
    model.load_state_dict(ckpt["model"])

    mel_stats_path = Path(cfg["paths"]["cache_root"]) / "stats" / "mel_stats.pt"
    if mel_stats_path.exists():
        ms = torch.load(mel_stats_path, map_location="cpu", weights_only=False)
        mel_mean = ms["mean"].numpy().astype(np.float32)
        mel_std = ms["std"].numpy().astype(np.float32)
    else:
        mel_mean = np.zeros(int(audio_cfg["n_mels"]), dtype=np.float32)
        mel_std = np.ones(int(audio_cfg["n_mels"]), dtype=np.float32)

    content_enc = get_content_encoder(cfg["content"]["backend"], device=device, layer=int(cfg["content"].get("layer", 9)))
    ecapa_enc = get_ecapa_encoder(device=device)

    wavs16: list[np.ndarray] = []
    utts: list[dict[str, Any]] = []
    energies: list[np.ndarray] = []
    for p in ref_paths:
        wav = preprocess_wav(load_wav(p, sr=sr), sr, audio_cfg)
        if wav.size < n_fft:
            continue
        mel = mel_spectrogram(torch.from_numpy(wav).to(device), audio_cfg).cpu().numpy()
        t_mel = mel.shape[1]
        en = frame_log_energy(wav, n_fft=n_fft, hop=hop)[:t_mel]
        wav16 = resample_audio(wav, sr, ssl_sr)
        f0, uv = extract_f0(wav16, ssl_sr, target_len=t_mel, f0_cfg=f0_cfg, device=device)
        c = interp_to_length(content_enc.extract(wav16), t_mel)
        wavs16.append(wav16)
        energies.append(en)
        utts.append({"mel": mel, "f0": f0, "uv": uv, "energy": en, "content": c})

    if not utts:
        raise ValueError("No valid reference audio files provided for adaptation.")

    total_s = sum(len(w) / float(ssl_sr) for w in wavs16)
    if total_s < 30.0:
        print(f"[warn] Only {total_s:.1f}s of target audio provided (>=30s recommended for adaptation).")

    spk_emb_np = ecapa_enc.embed_references(wavs16, sr=ssl_sr, chunk_s=float(cfg["speaker"].get("ref_chunk_s", 3.0)))
    en_st = energy_stats(energies, sigma_floor=float(f0_cfg.get("sigma_floor", 0.05)))
    f0_bins = int(model_cfg["model"].get("f0_bins", 256))

    # Freeze everything except AdaLN and speaker projection
    for p in model.parameters():
        p.requires_grad = False
    adapt_params = model.adaptation_parameters()
    for p in adapt_params:
        p.requires_grad = True
    adapt_names = {n for n, p in model.named_parameters() if p.requires_grad}

    optimizer = torch.optim.AdamW(adapt_params, lr=lr, weight_decay=0.01)
    model.train()
    crop = int(cfg["data"].get("crop_frames", 256))

    for step in range(1, steps + 1):
        u = random.choice(utts)
        mel = (u["mel"] - mel_mean[:, None]) / np.maximum(mel_std[:, None], 1e-5)
        content = u["content"]
        f0_c = f0_to_coarse(u["f0"], n_bins=f0_bins, fmin=float(f0_cfg["fmin"]), fmax=float(f0_cfg["fmax"]))
        uv = u["uv"]
        en_z = normalize_energy(u["energy"], en_st, sigma_floor=float(f0_cfg["sigma_floor"]))
        t_len = mel.shape[1]
        if t_len > crop:
            s = random.randint(0, t_len - crop)
            mel = mel[:, s : s + crop]
            content = content[s : s + crop]
            f0_c = f0_c[s : s + crop]
            uv = uv[s : s + crop]
            en_z = en_z[s : s + crop]
            t_len = crop

        batch = {
            "mel": torch.from_numpy(mel.T).unsqueeze(0).to(device),
            "content": torch.from_numpy(content).unsqueeze(0).to(device),
            "f0_coarse": torch.from_numpy(f0_c).unsqueeze(0).to(device),
            "uv": torch.from_numpy(uv.astype(np.int64)).unsqueeze(0).to(device),
            "energy": torch.from_numpy(en_z).unsqueeze(0).to(device),
            "mask": torch.ones(1, t_len, dtype=torch.bool, device=device),
            "spk_emb": torch.from_numpy(spk_emb_np).unsqueeze(0).to(device),
        }
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapt_params, 1.0)
        optimizer.step()
        if step % 100 == 0 or step == 1:
            print(f"[adapt] step {step:>4d}/{steps} | loss={loss.item():.4f}")

    # Save only the adapted subset of weights (compact delta)
    delta = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in adapt_names}
    out_delta_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"delta": delta, "steps": steps, "ref_seconds": total_s}, out_delta_path)
    print(f"[adapt] Saved delta ({len(delta)} tensors) -> {out_delta_path}")
    return out_delta_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Few-shot target adaptation (AdaLN + speaker proj).")
    parser.add_argument("--config", type=Path, default=Path("configs/cfm.yaml"))
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--refs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    cfg = load_config(args.config)
    adapt_speaker(cfg, args.ckpt, args.refs, args.out, steps=args.steps, lr=args.lr, device=args.device)


if __name__ == "__main__":
    main()
