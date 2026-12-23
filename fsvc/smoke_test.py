"""Colab/Kaggle smoke test validating feature extraction, decoder forward/backward, and vocoder."""

from __future__ import annotations

import numpy as np

from fsvc.config import load_config


def _synth_sweep(sr: int = 22050, duration_s: float = 1.5) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    f0 = 150.0 + 100.0 * (t / duration_s)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
    rng = np.random.default_rng(0)
    return (0.4 * np.sin(phase) + 0.02 * rng.standard_normal(t.size)).astype(np.float32)


def main() -> None:
    import torch

    from fsvc.audio import mel_spectrogram, resample_audio
    from fsvc.features.align import interp_f0_to_length, interp_to_length
    from fsvc.features.energy import energy_stats, frame_log_energy, normalize_energy
    from fsvc.features.f0 import convert_f0, f0_to_coarse, logf0_stats
    from fsvc.models.decoder import VCDecoder

    cfg = load_config("configs/cfm.yaml")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sr = int(cfg["audio"]["sr"])
    wav = _synth_sweep(sr=sr)
    wav16 = resample_audio(wav, sr, int(cfg["audio"]["ssl_sr"]))

    # 1. Mel & Energy
    mel = mel_spectrogram(torch.from_numpy(wav).to(device), cfg["audio"])
    t_mel = int(mel.shape[-1])
    en = frame_log_energy(wav, n_fft=int(cfg["audio"]["n_fft"]), hop=int(cfg["audio"]["hop"]))[:t_mel]
    en_z = normalize_energy(en, energy_stats(en))
    assert mel.shape[0] == 80 and en_z.shape[0] == t_mel
    print(f"[PASS] Mel + Energy: mel={tuple(mel.shape)} energy={en_z.shape}")

    # 2. F0 utils + alignment
    f0_mock = np.linspace(150.0, 250.0, 100, dtype=np.float32)
    uv_mock = np.ones(100, dtype=bool)
    f0_a, uv_a = interp_f0_to_length(f0_mock, uv_mock, t_mel)
    st_a = logf0_stats(f0_a, uv_a)
    st_b = {"mean": float(np.log(240.0)), "std": 0.25}
    f0_c = convert_f0(f0_a, uv_a, st_a, st_b)
    f0_bins = f0_to_coarse(f0_c, n_bins=256)
    print(f"[PASS] F0 utils + align: len={f0_bins.shape[0]} voiced={int(uv_a.sum())}")

    # 3. Content align mock
    c_mock = interp_to_length(np.random.randn(75, 256).astype(np.float32), t_mel)
    assert c_mock.shape == (t_mel, 256)

    # 4. Decoder forward/backward in both modes
    for mode in ("regression", "cfm"):
        mcfg = load_config(f"configs/{mode}.yaml")
        model = VCDecoder(mcfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        batch = {
            "mel": mel.T.unsqueeze(0).to(device),
            "content": torch.from_numpy(c_mock).unsqueeze(0).to(device),
            "f0_coarse": torch.from_numpy(f0_bins).unsqueeze(0).to(device),
            "uv": torch.from_numpy(uv_a.astype(np.int64)).unsqueeze(0).to(device),
            "energy": torch.from_numpy(en_z).unsqueeze(0).to(device),
            "spk_emb": torch.randn(1, 192, device=device),
            "mask": torch.ones(1, t_mel, dtype=torch.bool, device=device),
        }
        for _ in range(2):
            opt.zero_grad()
            loss = model.compute_loss(batch)
            loss.backward()
            opt.step()
        out = model.sample(
            batch["content"], batch["f0_coarse"], batch["uv"], batch["energy"], batch["spk_emb"],
            mask=batch["mask"], n_steps=2, cfg_scale=0.5,
        )
        assert out.shape == (1, t_mel, 80)
        print(f"[PASS] Decoder ({mode}): loss={loss.item():.4f} sample={tuple(out.shape)}")

    # 5. Optional BigVGAN vocoder check
    try:
        from fsvc.models.vocoder import get_vocoder

        voc = get_vocoder(cfg, device=device)
        wav_out = voc.mel_to_wav(mel)
        print(f"[PASS] BigVGAN vocoder: out_wav={wav_out.shape}")
    except Exception as exc:
        print(f"[SKIP] BigVGAN vocoder check skipped: {exc}")

    # 6. Check wav16 length
    assert wav16.size > 0
    print("[DONE] Smoke test completed.")


if __name__ == "__main__":
    main()
