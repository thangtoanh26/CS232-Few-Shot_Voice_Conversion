"""Deterministic evaluation pair generation from held-out test speakers.

Target reference utterances MUST come from neutral/regular speech so that any
expression in the output is strictly attributable to the source audio.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from fsvc.config import load_yaml
from fsvc.data.manifests import read_manifest

PAIR_COLUMNS = [
    "pair_id",
    "dataset",
    "category",
    "gender_combo",
    "src_utt_id",
    "src_speaker",
    "src_gender",
    "src_path",
    "src_text",
    "tgt_speaker",
    "tgt_gender",
    "ref_len_s",
    "ref_paths",
    "src_ref_paths",
]


def _pick_refs_by_duration(
    rows: list[dict[str, str]],
    target_s: float,
    rng: random.Random,
    exclude_utt_id: str | None = None,
) -> list[str]:
    pool = [r for r in rows if r.get("utt_id") != exclude_utt_id]
    rng.shuffle(pool)
    picked: list[str] = []
    acc = 0.0
    for r in pool:
        dur = float(r.get("duration") or 0.0)
        if dur <= 0.0:
            dur = 2.0
        picked.append(r["path"])
        acc += dur
        if acc >= target_s:
            break
    return picked


def generate_pairs(
    manifests: dict[str, list[dict[str, str]]],
    splits: dict[str, Any],
    protocol_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build evaluation pairs covering categories, 4 gender combos, and reference lengths."""
    pcfg = protocol_cfg.get("protocol", protocol_cfg)
    rng = random.Random(int(pcfg.get("seed", 1234)))
    n_per_cat = int(pcfg.get("n_utts_per_category", 20))
    ref_lengths = [int(x) for x in pcfg.get("ref_lengths_s", [3, 10, 30, 60])]
    ref_cats = set(pcfg.get("ref_categories", ["neutral"]))
    cat_map: dict[str, list[str]] = pcfg.get("categories", {})

    test_speakers: set[str] = set()
    for ds_info in splits.get("datasets", {}).values():
        test_speakers.update(ds_info.get("test", []))

    # Build neutral reference pools per held-out speaker across all datasets
    spk_neutral: dict[str, list[dict[str, str]]] = {}
    spk_gender: dict[str, str] = {}
    for rows in manifests.values():
        for r in rows:
            spk = r["speaker"]
            if spk not in test_speakers:
                continue
            g = r.get("gender", "U").upper()
            if g in ("M", "F"):
                spk_gender[spk] = g
            if r.get("category", "") in ref_cats:
                spk_neutral.setdefault(spk, []).append(r)

    tgt_by_gender = {
        "M": sorted(s for s, g in spk_gender.items() if g == "M" and spk_neutral.get(s)),
        "F": sorted(s for s, g in spk_gender.items() if g == "F" and spk_neutral.get(s)),
    }

    pairs: list[dict[str, Any]] = []
    pair_idx = 0
    for ds, cats in cat_map.items():
        ds_rows = [r for r in manifests.get(ds, []) if r["speaker"] in test_speakers]
        for cat in cats:
            cat_rows = [r for r in ds_rows if r.get("category") == cat and r.get("gender") in ("M", "F")]
            if not cat_rows:
                continue
            rng.shuffle(cat_rows)
            chosen = cat_rows[:n_per_cat]
            for j, src in enumerate(chosen):
                sg = src["gender"].upper()
                # Cycle target gender to balance M2M/M2F/F2M/F2F
                tg = sg if (j % 2 == 0) else ("F" if sg == "M" else "M")
                cand_tgts = [s for s in tgt_by_gender.get(tg, []) if s != src["speaker"]]
                if not cand_tgts:
                    continue
                tgt_spk = rng.choice(cand_tgts)
                src_refs = _pick_refs_by_duration(
                    spk_neutral.get(src["speaker"], []), 30.0, rng, exclude_utt_id=src["utt_id"]
                )
                for rl in ref_lengths:
                    refs = _pick_refs_by_duration(spk_neutral[tgt_spk], float(rl), rng)
                    if not refs:
                        continue
                    pair_idx += 1
                    pairs.append(
                        {
                            "pair_id": f"p{pair_idx:05d}",
                            "dataset": ds,
                            "category": cat,
                            "gender_combo": f"{sg}2{tg}",
                            "src_utt_id": src["utt_id"],
                            "src_speaker": src["speaker"],
                            "src_gender": sg,
                            "src_path": src["path"],
                            "src_text": src.get("text", ""),
                            "tgt_speaker": tgt_spk,
                            "tgt_gender": tg,
                            "ref_len_s": rl,
                            "ref_paths": "|".join(refs),
                            "src_ref_paths": "|".join(src_refs),
                        }
                    )
    return pairs


def write_pairs_csv(pairs: list[dict[str, Any]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PAIR_COLUMNS)
        writer.writeheader()
        for p in pairs:
            writer.writerow({k: p.get(k, "") for k in PAIR_COLUMNS})
    print(f"[protocol] Wrote {len(pairs)} pairs -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate held-out evaluation pairs.csv.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits/splits.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/eval_protocol.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/protocol/pairs.csv"))
    args = parser.parse_args()

    manifests = {}
    for csv_p in sorted(args.manifest_dir.glob("*.csv")):
        manifests[csv_p.stem] = read_manifest(csv_p)
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    proto_cfg = load_yaml(args.config)
    pairs = generate_pairs(manifests, splits, proto_cfg)
    write_pairs_csv(pairs, args.out)


if __name__ == "__main__":
    main()
