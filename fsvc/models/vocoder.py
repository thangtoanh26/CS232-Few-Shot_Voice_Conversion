"""BigVGAN v2 22 kHz vocoder wrapper with strict mel config assertion."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _ensure_bigvgan_repo(repo_dir: Path) -> None:
    if not repo_dir.exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/NVIDIA/BigVGAN.git", str(repo_dir)],
            check=True,
        )
    repo_str = str(repo_dir.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def assert_mel_config_matches(vocoder_cfg: dict[str, Any], audio_cfg: dict[str, Any]) -> None:
    """Assert BigVGAN config.json matches our audio/mel settings exactly."""
    checks = [
        ("sampling_rate", "sr"),
        ("n_fft", "n_fft"),
        ("win_size", "win"),
        ("hop_size", "hop"),
        ("num_mels", "n_mels"),
        ("fmin", "fmin"),
        ("fmax", "fmax"),
    ]
    mismatches: list[str] = []
    for vk, ak in checks:
        v_val = vocoder_cfg.get(vk)
        a_val = audio_cfg.get(ak)
        # Allow None vs sr/2 equivalence for fmax
        if vk == "fmax":
            sr = float(audio_cfg["sr"])
            v_eff = sr / 2.0 if v_val is None else float(v_val)
            a_eff = sr / 2.0 if a_val is None else float(a_val)
            if abs(v_eff - a_eff) > 1e-3:
                mismatches.append(f"{vk}={v_val!r} vs {ak}={a_val!r}")
        elif v_val != a_val:
            mismatches.append(f"{vk}={v_val!r} vs {ak}={a_val!r}")
    if mismatches:
        raise ValueError(
            "Vocoder mel config mismatch with configs/base.yaml: " + ", ".join(mismatches)
        )


class BigVGANVocoder:
    """Wrapper around NVIDIA BigVGAN v2 loaded from Hugging Face."""

    def __init__(self, cfg: dict[str, Any], device: str = "cuda"):
        import torch
        from huggingface_hub import hf_hub_download

        vcfg = cfg["vocoder"]
        acfg = cfg["audio"]
        name = str(vcfg["name"])
        repo_dir = Path(vcfg.get("repo_dir", "external/BigVGAN"))

        cfg_file = hf_hub_download(repo_id=name, filename="config.json")
        voc_cfg_json = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
        assert_mel_config_matches(voc_cfg_json, acfg)

        _ensure_bigvgan_repo(repo_dir)
        import bigvgan  # type: ignore

        self.device = device
        self.model = bigvgan.BigVGAN.from_pretrained(name, use_cuda_kernel=False)
        self.model.remove_weight_norm()
        self.model = self.model.eval().to(device)
        self._torch = torch

    def mel_to_wav(self, mel: Any) -> np.ndarray:
        """Convert log-mel ``[80, T]`` or ``[1, 80, T]`` (numpy or tensor) to 1-D float32 wav."""
        torch = self._torch
        if isinstance(mel, np.ndarray):
            m = torch.from_numpy(mel.astype(np.float32))
        else:
            m = mel.detach().to(torch.float32)
        if m.ndim == 2:
            m = m.unsqueeze(0)
        m = m.to(self.device)
        with torch.inference_mode():
            wav = self.model(m)  # [1, 1, T_wav]
        return wav.squeeze().cpu().numpy().astype(np.float32)


_VOCODER_CACHE: dict[tuple[str, str], BigVGANVocoder] = {}


def get_vocoder(cfg: dict[str, Any], device: str = "cuda") -> BigVGANVocoder:
    key = (str(cfg["vocoder"]["name"]), str(device))
    if key not in _VOCODER_CACHE:
        _VOCODER_CACHE[key] = BigVGANVocoder(cfg, device=device)
    return _VOCODER_CACHE[key]
