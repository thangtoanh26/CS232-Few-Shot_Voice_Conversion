"""Run VC methods over pairs.csv, cache output audio, and write per-pair metrics.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from fsvc.audio import load_wav, resample_audio, save_wav
from fsvc.config import load_config, load_yaml
from fsvc.convert import convert
from fsvc.eval.metrics import EvalModels, energy_pearson, logf0_metrics
from fsvc.features.energy import frame_log_energy
from fsvc.features.f0 import extract_f0


def run_eval_method(
    method: str,
    pairs_csv: Path,
    results_root: Path,
    eval_cfg_path: Path,
    base_cfg_path: Path | None = None,
    ckpt: Path | None = None,
    adapt_delta: Path | None = None,
    cfm_steps: int = 16,
    cfg_scale: float = 0.7,
    device: str = "cuda",
    max_pairs: int | None = None,
) -> Path:
    cfg = load_config(base_cfg_path)
    proto_cfg = load_yaml(eval_cfg_path)
    skip_wer = set(proto_cfg["protocol"].get("skip_wer_categories", ["laugh", "breath"]))
    ast_tag_map: dict[str, list[str]] = proto_cfg["protocol"].get("ast_tag_map", {})
    sr = int(cfg["audio"]["sr"])
    n_fft = int(cfg["audio"]["n_fft"])
    hop = int(cfg["audio"]["hop"])

    out_dir = results_root / method
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = out_dir / "metrics.csv"

    with open(pairs_csv, "r", encoding="utf-8", newline="") as f:
        pairs = list(csv.DictReader(f))
    if max_pairs is not None:
        pairs = pairs[:max_pairs]

    em = EvalModels(proto_cfg.get("eval_models", {}), device=device)
    rows: list[dict[str, Any]] = []

    for p in tqdm(pairs, desc=f"eval:{method}"):
        pair_id = p["pair_id"]
        src_path = Path(p["src_path"])
        ref_paths = [Path(x) for x in p["ref_paths"].split("|") if x]
        src_ref_paths = [Path(x) for x in p["src_ref_paths"].split("|") if x] or None
        cat = p["category"]

        out_wav_path = wav_dir / f"{pair_id}.wav"
        if out_wav_path.exists():
            wav_out = load_wav(out_wav_path, sr=sr)
        else:
            wav_out, out_sr, _ = convert(
                source_path=src_path,
                ref_paths=ref_paths,
                method=method,
                source_ref_paths=src_ref_paths,
                ckpt=ckpt,
                cfm_steps=cfm_steps,
                cfg_scale=cfg_scale,
                adapt_delta=adapt_delta,
                config_path=base_cfg_path,
                device=device,
            )
            save_wav(out_wav_path, wav_out, out_sr)

        wav_src = load_wav(src_path, sr=sr)
        wav_tgt = load_wav(ref_paths[0], sr=sr)
        wav_src16 = resample_audio(wav_src, sr, 16000)
        wav_out16 = resample_audio(wav_out, sr, 16000)
        wav_tgt16 = resample_audio(wav_tgt, sr, 16000)

        t_len = max(8, len(wav_src) // hop)
        f0_s, uv_s = extract_f0(wav_src16, 16000, t_len, f0_cfg=cfg["f0"], device=device)
        f0_o, uv_o = extract_f0(wav_out16, 16000, t_len, f0_cfg=cfg["f0"], device=device)
        f0m = logf0_metrics(f0_s, uv_s, f0_o, uv_o)
        en_s = frame_log_energy(wav_src, n_fft=n_fft, hop=hop)
        en_o = frame_log_energy(wav_out, n_fft=n_fft, hop=hop)
        en_corr = energy_pearson(en_s, en_o)

        row: dict[str, Any] = {
            "pair_id": pair_id,
            "method": method,
            "dataset": p["dataset"],
            "category": cat,
            "gender_combo": p["gender_combo"],
            "ref_len_s": p["ref_len_s"],
            "f0_corr": f0m["f0_corr"],
            "vde": f0m["vde"],
            "f0_rmse_cents": f0m["f0_rmse_cents"],
            "energy_corr": en_corr,
            "secs_tgt": em.secs(wav_out16, wav_tgt16),
            "secs_src": em.secs(wav_out16, wav_src16),
            "utmos": em.utmos(wav_out16),
        }

        if cat in skip_wer:
            row["wer"] = float("nan")
            row["cer"] = float("nan")
        else:
            asr = em.asr_wer_cer(wav_out16, p.get("src_text", ""))
            row.update(asr)

        try:
            emo = em.emotion_compare(wav_src16, wav_out16)
            row.update(emo)
            row["esd_acc"] = float(emo["emo_out"] == cat) if p["dataset"] == "esd" else float("nan")
        except Exception:
            row.update({"emo_src": "", "emo_out": "", "emo_match": float("nan"), "emo_cosine": float("nan"), "esd_acc": float("nan")})

        if cat in ast_tag_map:
            tags_src = em.ast_tags(wav_src16)
            tags_out = em.ast_tags(wav_out16)
            keys = ast_tag_map[cat]
            p_src = max((tags_src.get(k, 0.0) for k in keys), default=0.0)
            p_out = max((tags_out.get(k, 0.0) for k in keys), default=0.0)
            row["ast_src_prob"] = p_src
            row["ast_out_prob"] = p_out
        else:
            row["ast_src_prob"] = float("nan")
            row["ast_out_prob"] = float("nan")

        rows.append(row)

    if rows:
        fieldnames = list(rows[0].keys())
        with open(metrics_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    print(f"[eval] Wrote {len(rows)} rows -> {metrics_csv}")
    return metrics_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a VC method over pairs.csv.")
    parser.add_argument("--method", required=True, choices=["world", "knnvc", "ours", "seedvc"])
    parser.add_argument("--pairs", type=Path, default=Path("results/protocol/pairs.csv"))
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval_protocol.yaml"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--adapt-delta", type=Path, default=None)
    parser.add_argument("--cfm-steps", type=int, default=16)
    parser.add_argument("--cfg-scale", type=float, default=0.7)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-pairs", type=int, default=None)
    args = parser.parse_args()
    run_eval_method(
        method=args.method,
        pairs_csv=args.pairs,
        results_root=args.results_root,
        eval_cfg_path=args.eval_config,
        base_cfg_path=args.config,
        ckpt=args.ckpt,
        adapt_delta=args.adapt_delta,
        cfm_steps=args.cfm_steps,
        cfg_scale=args.cfg_scale,
        device=args.device,
        max_pairs=args.max_pairs,
    )


if __name__ == "__main__":
    main()
