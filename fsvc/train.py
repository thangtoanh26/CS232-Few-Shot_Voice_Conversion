"""Resumable training script for VCDecoder (regression or OT-CFM)."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from fsvc.config import load_config


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lr_schedule(step: int, warmup_steps: int, max_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / max(1, warmup_steps)
    progress = float(step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _rotate_checkpoints(ckpt_dir: Path, keep_last: int) -> None:
    ckpts = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    while len(ckpts) > keep_last:
        old = ckpts.pop(0)
        old.unlink(missing_ok=True)


def train(
    cfg: dict[str, Any],
    ckpt_dir: Path,
    resume: bool = False,
    device: str = "cuda",
) -> None:
    import torch
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter

    from fsvc.data.dataset import FSVCDataset, collate_fsvc
    from fsvc.models.decoder import VCDecoder

    _set_seed(int(cfg.get("seed", 1234)))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ckpt_dir / "tb"
    writer = SummaryWriter(log_dir=str(log_dir))

    tcfg = cfg["train"]
    train_ds = FSVCDataset(cfg, split="train")
    val_ds = FSVCDataset(cfg, split="val")
    if len(train_ds) == 0:
        raise RuntimeError("Training dataset is empty. Run fsvc.data.preprocess first.")

    train_loader = DataLoader(
        train_ds,
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
        num_workers=int(tcfg.get("num_workers", 2)),
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fsvc,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=min(16, max(1, len(val_ds))),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fsvc,
        )
        if len(val_ds) > 0
        else None
    )

    model = VCDecoder(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )
    max_steps = int(tcfg["max_steps"])
    warmup_steps = int(tcfg.get("warmup_steps", 2000))
    use_amp = bool(tcfg.get("amp", True)) and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step = 0
    best_val = float("inf")
    latest_path = ckpt_dir / "latest.pt"
    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt.get("step", 0))
        best_val = float(ckpt.get("best_val", float("inf")))
        print(f"[resume] Restored from {latest_path} at step {step} (best_val={best_val:.4f})")

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[train] mode={model.mode} params={n_params:.2f}M train_utts={len(train_ds)} val_utts={len(val_ds)}")

    model.train()
    data_iter = iter(train_loader)
    vocoder = None

    while step < max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        lr_mult = _lr_schedule(step, warmup_steps, max_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = float(tcfg["lr"]) * lr_mult

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            loss = model.compute_loss(batch)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 1.0)))
        scaler.step(optimizer)
        scaler.update()

        step += 1
        if step % int(tcfg.get("log_every", 50)) == 0 or step == 1:
            lr_now = optimizer.param_groups[0]["lr"]
            writer.add_scalar("train/loss", float(loss.item()), step)
            writer.add_scalar("train/lr", lr_now, step)
            print(f"step {step:>6d}/{max_steps} | loss={loss.item():.4f} | lr={lr_now:.2e}")

        if val_loader is not None and step % int(tcfg.get("val_every", 1000)) == 0:
            model.eval()
            losses = []
            with torch.inference_mode():
                for vb in val_loader:
                    vb = {k: v.to(device) for k, v in vb.items()}
                    losses.append(float(model.compute_loss(vb).item()))
            val_loss = float(np.mean(losses))
            writer.add_scalar("val/loss", val_loss, step)
            print(f"[val] step {step} | val_loss={val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    {"step": step, "best_val": best_val, "model": model.state_dict(), "config": cfg},
                    ckpt_dir / "best.pt",
                )
            model.train()

        if val_loader is not None and step % int(tcfg.get("vocode_every", 5000)) == 0:
            try:
                if vocoder is None:
                    from fsvc.models.vocoder import get_vocoder

                    vocoder = get_vocoder(cfg, device=device)
                model.eval()
                vb = next(iter(val_loader))
                vb = {k: v[:2].to(device) for k, v in vb.items()}
                mel_pred = model.sample(
                    vb["content"], vb["f0_coarse"], vb["uv"], vb["energy"], vb["spk_emb"],
                    mask=vb["mask"],
                    n_steps=int(cfg["model"].get("cfm_steps", 16)),
                    cfg_scale=float(cfg["model"].get("cfg_scale", 0.7)),
                )
                mean_t = torch.from_numpy(train_ds.mel_mean).to(device)
                std_t = torch.from_numpy(train_ds.mel_std).to(device)
                mel_denorm = mel_pred * std_t[None, None, :] + mean_t[None, None, :]
                for idx in range(mel_denorm.shape[0]):
                    t_valid = int(vb["mask"][idx].sum().item())
                    wav = vocoder.mel_to_wav(mel_denorm[idx, :t_valid].T)
                    writer.add_audio(f"val/sample_{idx}", wav, step, sample_rate=int(cfg["audio"]["sr"]))
                model.train()
            except Exception as exc:
                print(f"[warn] Vocode preview skipped at step {step}: {exc}")

        if step % int(tcfg.get("save_every", 2000)) == 0 or step == max_steps:
            payload = {
                "step": step,
                "best_val": best_val,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": cfg,
            }
            torch.save(payload, ckpt_dir / f"step_{step:07d}.pt")
            torch.save(payload, latest_path)
            _rotate_checkpoints(ckpt_dir, int(tcfg.get("keep_last", 3)))
            print(f"[save] Checkpoint saved at step {step} -> {ckpt_dir}")

    writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VCDecoder.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg, args.ckpt_dir, resume=args.resume, device=args.device)


if __name__ == "__main__":
    main()
