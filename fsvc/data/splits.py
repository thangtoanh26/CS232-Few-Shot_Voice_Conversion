"""Deterministic speaker-disjoint train/val/test splitting balanced by gender."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from fsvc.data.manifests import read_manifest

DEFAULT_HELD_OUT = {
    "vctk": {"test_per_gender": 4, "val_per_gender": 1},
    "esd": {"test_per_gender": 1, "val_per_gender": 1},
    "ears": {"test_per_gender": 3, "val_per_gender": 1},
}


def make_speaker_splits(
    manifests: dict[str, list[dict[str, str]]],
    seed: int = 1234,
    counts: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Split speakers per dataset into disjoint train/val/test sets, balanced by gender."""
    rng = random.Random(seed)
    cfg = counts or DEFAULT_HELD_OUT
    result: dict[str, Any] = {"seed": seed, "datasets": {}, "speaker_gender": {}}

    for ds, rows in sorted(manifests.items()):
        spk_gender: dict[str, str] = {}
        for r in rows:
            spk = r["speaker"]
            g = r.get("gender", "U").upper()
            if spk not in spk_gender or (spk_gender[spk] == "U" and g in ("M", "F")):
                spk_gender[spk] = g if g in ("M", "F") else "U"
        result["speaker_gender"].update(spk_gender)

        males = sorted(s for s, g in spk_gender.items() if g == "M")
        females = sorted(s for s, g in spk_gender.items() if g == "F")
        others = sorted(s for s, g in spk_gender.items() if g == "U")
        rng.shuffle(males)
        rng.shuffle(females)
        rng.shuffle(others)

        ds_cfg = cfg.get(ds, {"test_per_gender": 1, "val_per_gender": 1})
        nt = int(ds_cfg["test_per_gender"])
        nv = int(ds_cfg["val_per_gender"])

        test_m, val_m, train_m = males[:nt], males[nt : nt + nv], males[nt + nv :]
        test_f, val_f, train_f = females[:nt], females[nt : nt + nv], females[nt + nv :]

        test_spk = sorted(test_m + test_f)
        val_spk = sorted(val_m + val_f)
        train_spk = sorted(train_m + train_f + others)

        # Ensure strict disjointness
        assert not (set(train_spk) & set(val_spk))
        assert not (set(train_spk) & set(test_spk))
        assert not (set(val_spk) & set(test_spk))

        result["datasets"][ds] = {
            "train": train_spk,
            "val": val_spk,
            "test": test_spk,
        }
    return result


def build_splits_from_dir(
    manifest_dir: Path,
    out_path: Path,
    datasets: list[str] | None = None,
    seed: int = 1234,
) -> Path:
    ds_names = datasets or ["vctk", "esd", "ears"]
    manifests: dict[str, list[dict[str, str]]] = {}
    for ds in ds_names:
        csv_p = manifest_dir / f"{ds}.csv"
        if csv_p.exists():
            manifests[ds] = read_manifest(csv_p)
    splits = make_speaker_splits(manifests, seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"[splits] Wrote {out_path}")
    for ds, sp in splits["datasets"].items():
        print(f"  {ds}: train={len(sp['train'])}, val={len(sp['val'])}, test={len(sp['test'])}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic speaker-disjoint splits.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--out", type=Path, default=Path("data/splits/splits.json"))
    parser.add_argument("--datasets", nargs="+", default=["vctk", "esd", "ears"])
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    build_splits_from_dir(args.manifest_dir, args.out, datasets=args.datasets, seed=args.seed)


if __name__ == "__main__":
    main()
