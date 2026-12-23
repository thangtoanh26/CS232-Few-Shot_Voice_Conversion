"""PyTorch Dataset and collate_fn reading cached feature files."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from fsvc.features.align import interp_to_length
from fsvc.features.energy import normalize_energy
from fsvc.features.f0 import f0_to_coarse


class FSVCDataset:
    """Self-reconstruction dataset with perturbed content and neutral-preferred ECAPA conditioning."""

    def __init__(
        self,
        cfg: dict[str, Any],
        split: str = "train",
        datasets: list[str] | None = None,
    ):
        import torch

        self.cfg = cfg
        self.split = split
        self.crop_frames = int(cfg["data"].get("crop_frames", 256))
        self.perturb_probs = list(cfg["data"].get("perturb_probs", [0.2, 0.4, 0.4]))
        self.n_ref = int(cfg["speaker"].get("n_ref_utts_train", 4))
        self.f0_bins = int(cfg["model"].get("f0_bins", 256))
        self.fmin = float(cfg["f0"].get("fmin", 50.0))
        self.fmax = float(cfg["f0"].get("fmax", 1100.0))
        self.sigma_floor = float(cfg["f0"].get("sigma_floor", 0.05))

        cache_root = Path(cfg["paths"]["cache_root"])
        splits_path = Path(cfg["paths"]["data_root"]) / "splits" / "splits.json"
        stats_path = cache_root / "stats" / "speaker_stats.json"
        mel_stats_path = cache_root / "stats" / "mel_stats.pt"

        allowed_speakers: set[str] | None = None
        if splits_path.exists():
            splits = json.loads(splits_path.read_text(encoding="utf-8"))
            allowed_speakers = set()
            for ds_info in splits.get("datasets", {}).values():
                allowed_speakers.update(ds_info.get(split, []))

        self.speaker_stats: dict[str, Any] = {}
        if stats_path.exists():
            self.speaker_stats = json.loads(stats_path.read_text(encoding="utf-8"))

        if mel_stats_path.exists():
            ms = torch.load(mel_stats_path, map_location="cpu", weights_only=False)
            self.mel_mean = ms["mean"].numpy().astype(np.float32)
            self.mel_std = ms["std"].numpy().astype(np.float32)
        else:
            n_mels = int(cfg["audio"]["n_mels"])
            self.mel_mean = np.zeros(n_mels, dtype=np.float32)
            self.mel_std = np.ones(n_mels, dtype=np.float32)

        self.items: list[Path] = []
        self.spk_to_paths: dict[str, list[Path]] = {}
        self.spk_to_neutral_paths: dict[str, list[Path]] = {}
        self.ecapa_cache: dict[Path, np.ndarray] = {}

        ds_list = datasets or cfg["data"].get("datasets", ["vctk", "esd", "ears"])
        for ds in ds_list:
            ds_dir = cache_root / ds
            if not ds_dir.exists():
                continue
            for pt in sorted(ds_dir.glob("*.pt")):
                meta = torch.load(pt, map_location="cpu", weights_only=False)
                spk = meta["speaker"]
                if allowed_speakers is not None and spk not in allowed_speakers:
                    continue
                self.items.append(pt)
                self.spk_to_paths.setdefault(spk, []).append(pt)
                if meta.get("category", "") in ("neutral", "regular"):
                    self.spk_to_neutral_paths.setdefault(spk, []).append(pt)
                self.ecapa_cache[pt] = meta["ecapa"].numpy().astype(np.float32)

    def __len__(self) -> int:
        return len(self.items)

    def _sample_speaker_emb(self, spk: str, exclude_path: Path) -> np.ndarray:
        neutral = [p for p in self.spk_to_neutral_paths.get(spk, []) if p != exclude_path]
        pool = neutral if neutral else [p for p in self.spk_to_paths.get(spk, []) if p != exclude_path]
        if not pool:
            emb = self.ecapa_cache[exclude_path]
        else:
            k = min(self.n_ref, len(pool))
            chosen = random.sample(pool, k)
            emb = np.mean([self.ecapa_cache[p] for p in chosen], axis=0)
        norm = max(float(np.linalg.norm(emb)), 1e-8)
        return (emb / norm).astype(np.float32)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        import torch

        pt = self.items[idx]
        item = torch.load(pt, map_location="cpu", weights_only=False)
        mel = item["mel"].numpy().astype(np.float32)  # [80, T]
        f0 = item["f0"].numpy().astype(np.float32)    # [T]
        uv = item["uv"].numpy().astype(bool)          # [T]
        energy = item["energy"].numpy().astype(np.float32)  # [T]
        t_mel = mel.shape[1]

        if self.split == "train":
            variant = random.choices(["orig", "p1", "p2"], weights=self.perturb_probs, k=1)[0]
        else:
            variant = "orig"
        content_native = item["content"][variant].numpy().astype(np.float32)
        content = interp_to_length(content_native, t_mel)  # [T_mel, D]

        spk = item["speaker"]
        en_st = self.speaker_stats.get(spk, {}).get("energy")
        energy_z = normalize_energy(energy, en_st, sigma_floor=self.sigma_floor)
        f0_coarse = f0_to_coarse(f0, n_bins=self.f0_bins, fmin=self.fmin, fmax=self.fmax)

        # Normalize mel using global train stats
        mel_norm = (mel - self.mel_mean[:, None]) / np.maximum(self.mel_std[:, None], 1e-5)

        if self.split == "train" and t_mel > self.crop_frames:
            start = random.randint(0, t_mel - self.crop_frames)
            end = start + self.crop_frames
            mel_norm = mel_norm[:, start:end]
            content = content[start:end]
            f0_coarse = f0_coarse[start:end]
            uv = uv[start:end]
            energy_z = energy_z[start:end]

        spk_emb = self._sample_speaker_emb(spk, pt)
        return {
            "mel": mel_norm.T.astype(np.float32),       # [T, 80]
            "content": content.astype(np.float32),      # [T, D]
            "f0_coarse": f0_coarse.astype(np.int64),    # [T]
            "uv": uv.astype(np.int64),                  # [T]
            "energy": energy_z.astype(np.float32),      # [T]
            "spk_emb": spk_emb.astype(np.float32),      # [192]
        }


def collate_fsvc(batch: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    """Pad variable-length sequences in a batch and return a validity mask [B, T]."""
    import torch

    max_t = max(b["mel"].shape[0] for b in batch)
    bsz = len(batch)
    n_mels = batch[0]["mel"].shape[1]
    c_dim = batch[0]["content"].shape[1]

    mel = torch.zeros(bsz, max_t, n_mels, dtype=torch.float32)
    content = torch.zeros(bsz, max_t, c_dim, dtype=torch.float32)
    f0_coarse = torch.zeros(bsz, max_t, dtype=torch.long)
    uv = torch.zeros(bsz, max_t, dtype=torch.long)
    energy = torch.zeros(bsz, max_t, dtype=torch.float32)
    mask = torch.zeros(bsz, max_t, dtype=torch.bool)
    spk_emb = torch.stack([torch.from_numpy(b["spk_emb"]) for b in batch], dim=0)

    for i, b in enumerate(batch):
        t = b["mel"].shape[0]
        mel[i, :t] = torch.from_numpy(b["mel"])
        content[i, :t] = torch.from_numpy(b["content"])
        f0_coarse[i, :t] = torch.from_numpy(b["f0_coarse"])
        uv[i, :t] = torch.from_numpy(b["uv"])
        energy[i, :t] = torch.from_numpy(b["energy"])
        mask[i, :t] = True

    return {
        "mel": mel,
        "content": content,
        "f0_coarse": f0_coarse,
        "uv": uv,
        "energy": energy,
        "mask": mask,
        "spk_emb": spk_emb,
    }
