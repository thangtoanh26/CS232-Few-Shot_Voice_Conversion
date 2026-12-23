"""Build unified CSV manifests from raw VCTK, ESD, EARS, and optional Expresso directories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import soundfile as sf

MANIFEST_COLUMNS = [
    "utt_id",
    "dataset",
    "speaker",
    "gender",
    "path",
    "duration",
    "text",
    "category",
    "emotion",
    "style",
]

# Verified from HLTSingapore/Emotional-Speech-Data README metadata
ESD_EN_GENDER = {
    "0011": "M",
    "0012": "M",
    "0013": "M",
    "0014": "M",
    "0015": "F",
    "0016": "F",
    "0017": "F",
    "0018": "F",
    "0019": "M",
    "0020": "M",
}

VALID_CATEGORIES = {
    "neutral",
    "happy",
    "angry",
    "sad",
    "surprise",
    "whisper",
    "shout",
    "laugh",
    "breath",
    "other_expressive",
    "conversational",
}


def _wav_duration(path: Path) -> float:
    try:
        info = sf.info(str(path))
        return float(info.duration)
    except Exception:
        return 0.0


def _write_manifest(rows: list[dict[str, Any]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in MANIFEST_COLUMNS})
    print(f"[manifest] Wrote {len(rows)} rows -> {out_path}")
    return out_path


def _parse_vctk_genders(info_path: Path) -> dict[str, str]:
    genders: dict[str, str] = {}
    if not info_path.exists():
        return genders
    with open(info_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) >= 3:
            spk = parts[0]
            g = parts[2].upper()
            if g in ("M", "F"):
                genders[spk] = g
    return genders


def build_vctk_manifest(raw_root: Path, out_dir: Path) -> Path:
    candidates = [raw_root / "vctk" / "VCTK-Corpus-0.92", raw_root / "vctk"]
    base = next((p for p in candidates if (p / "wav48_silence_trimmed").exists()), None)
    if base is None:
        raise FileNotFoundError(f"VCTK wav48_silence_trimmed not found under {raw_root / 'vctk'}")
    genders = _parse_vctk_genders(base / "speaker-info.txt")
    rows: list[dict[str, Any]] = []
    wav_root = base / "wav48_silence_trimmed"
    txt_root = base / "txt"
    for spk_dir in sorted(p for p in wav_root.iterdir() if p.is_dir()):
        spk = spk_dir.name
        gender = genders.get(spk, "U")
        for wav in sorted(spk_dir.glob("*_mic1.flac")):
            stem = wav.stem.replace("_mic1", "")
            txt_path = txt_root / spk / f"{stem}.txt"
            text = txt_path.read_text(encoding="utf-8", errors="ignore").strip() if txt_path.exists() else ""
            rows.append(
                {
                    "utt_id": f"vctk_{stem}",
                    "dataset": "vctk",
                    "speaker": f"vctk_{spk}",
                    "gender": gender,
                    "path": str(wav.resolve()),
                    "duration": f"{_wav_duration(wav):.4f}",
                    "text": text,
                    "category": "neutral",
                    "emotion": "neutral",
                    "style": "read",
                }
            )
    return _write_manifest(rows, out_dir / "vctk.csv")


def _parse_esd_transcripts(txt_path: Path) -> dict[str, tuple[str, str]]:
    """Return mapping stem -> (text, emotion) from ESD tab-separated ``<spk>.txt``."""
    mapping: dict[str, tuple[str, str]] = {}
    if not txt_path.exists():
        return mapping
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 3:
                mapping[parts[0].strip()] = (parts[1].strip(), parts[2].strip().lower())
            elif len(parts) == 2:
                mapping[parts[0].strip()] = (parts[1].strip(), "")
    return mapping


def build_esd_manifest(raw_root: Path, out_dir: Path) -> Path:
    esd_root = raw_root / "esd"
    if not esd_root.exists():
        raise FileNotFoundError(f"ESD directory not found: {esd_root}")
    rows: list[dict[str, Any]] = []
    for spk in sorted(ESD_EN_GENDER.keys()):
        spk_dir = esd_root / spk
        if not spk_dir.exists():
            continue
        transcripts = _parse_esd_transcripts(spk_dir / f"{spk}.txt")
        gender = ESD_EN_GENDER[spk]
        for emo_dir in sorted(p for p in spk_dir.iterdir() if p.is_dir()):
            emo = emo_dir.name.lower()
            cat = emo if emo in ("neutral", "happy", "angry", "sad", "surprise") else "other_expressive"
            for wav in sorted(emo_dir.rglob("*.wav")):
                text, txt_emo = transcripts.get(wav.stem, ("", emo))
                rows.append(
                    {
                        "utt_id": f"esd_{wav.stem}",
                        "dataset": "esd",
                        "speaker": f"esd_{spk}",
                        "gender": gender,
                        "path": str(wav.resolve()),
                        "duration": f"{_wav_duration(wav):.4f}",
                        "text": text,
                        "category": cat,
                        "emotion": txt_emo or emo,
                        "style": "emotional_read",
                    }
                )
    return _write_manifest(rows, out_dir / "esd.csv")


def _map_ears_category(rel_parts: tuple[str, ...], stem: str) -> tuple[str, str, str]:
    joined = "/".join(rel_parts).lower() + " " + stem.lower()
    if "nonverbal" in joined:
        if "laugh" in joined:
            return "laugh", "neutral", "nonverbal"
        if any(k in joined for k in ("breath", "sigh", "inhale", "exhale", "gasp", "yawn")):
            return "breath", "neutral", "nonverbal"
        return "other_expressive", "neutral", "nonverbal"
    if "whisper" in joined:
        return "whisper", "neutral", "whisper"
    if "loud" in joined or "shout" in joined or "yell" in joined:
        return "shout", "neutral", "loud"
    if "regular" in joined:
        return "neutral", "neutral", "regular"
    if "freeform" in joined:
        return "conversational", "neutral", "freeform"
    for emo, mapped in (
        ("happy", "happy"),
        ("joy", "happy"),
        ("amusement", "happy"),
        ("anger", "angry"),
        ("angry", "angry"),
        ("sad", "sad"),
        ("sadness", "sad"),
        ("surprise", "surprise"),
        ("neutral", "neutral"),
    ):
        if emo in joined:
            return mapped, emo, "emotional"
    if "emo_" in joined or "emotional" in joined:
        return "other_expressive", stem.split("_")[0].lower(), "emotional"
    return "other_expressive", "unknown", "other"


def _parse_ears_genders(meta_path: Path) -> dict[str, str]:
    if not meta_path.exists():
        return {}
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    genders: dict[str, str] = {}
    for spk, info in data.items():
        if isinstance(info, dict):
            g = str(info.get("gender", "")).strip().upper()
            if g.startswith("M"):
                genders[spk] = "M"
            elif g.startswith("F"):
                genders[spk] = "F"
    return genders


def build_ears_manifest(raw_root: Path, out_dir: Path) -> Path:
    ears_root = raw_root / "ears"
    if not ears_root.exists():
        raise FileNotFoundError(f"EARS directory not found: {ears_root}")
    genders = _parse_ears_genders(ears_root / "speaker_statistics.json")
    transcripts_path = ears_root / "transcripts.json"
    transcripts = json.loads(transcripts_path.read_text(encoding="utf-8")) if transcripts_path.exists() else {}

    rows: list[dict[str, Any]] = []
    for spk_dir in sorted(p for p in ears_root.iterdir() if p.is_dir() and p.name.startswith("p")):
        spk = spk_dir.name
        gender = genders.get(spk, "U")
        for wav in sorted(spk_dir.rglob("*.wav")):
            rel = wav.relative_to(spk_dir)
            cat, emo, style = _map_ears_category(rel.parts[:-1], wav.stem)
            text = ""
            if isinstance(transcripts, dict):
                text = str(transcripts.get(wav.stem, ""))
            utt_key = "_".join(rel.with_suffix("").parts)
            rows.append(
                {
                    "utt_id": f"ears_{spk}_{utt_key}",
                    "dataset": "ears",
                    "speaker": f"ears_{spk}",
                    "gender": gender,
                    "path": str(wav.resolve()),
                    "duration": f"{_wav_duration(wav):.4f}",
                    "text": text,
                    "category": cat,
                    "emotion": emo,
                    "style": style,
                }
            )
    return _write_manifest(rows, out_dir / "ears.csv")


def build_expresso_manifest(raw_root: Path, out_dir: Path) -> Path:
    exp_root = raw_root / "expresso"
    if not exp_root.exists():
        raise FileNotFoundError(f"Expresso directory not found: {exp_root}")
    rows: list[dict[str, Any]] = []
    for wav in sorted(exp_root.rglob("*.wav")):
        low = str(wav).lower()
        if "laugh" in low:
            cat = "laugh"
        elif "whisper" in low:
            cat = "whisper"
        elif "happy" in low:
            cat = "happy"
        elif "sad" in low:
            cat = "sad"
        elif "angry" in low:
            cat = "angry"
        elif "default" in low:
            cat = "neutral"
        else:
            cat = "other_expressive"
        spk = wav.stem.split("_")[0]
        gender = "F" if spk in ("ex02", "ex04") else ("M" if spk in ("ex01", "ex03") else "U")
        rows.append(
            {
                "utt_id": f"expresso_{wav.stem}",
                "dataset": "expresso",
                "speaker": f"expresso_{spk}",
                "gender": gender,
                "path": str(wav.resolve()),
                "duration": f"{_wav_duration(wav):.4f}",
                "text": "",
                "category": cat,
                "emotion": cat,
                "style": wav.parent.name,
            }
        )
    return _write_manifest(rows, out_dir / "expresso.csv")


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified manifests for FSVC datasets.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--datasets", nargs="+", default=["vctk", "esd", "ears"])
    args = parser.parse_args()

    builders = {
        "vctk": build_vctk_manifest,
        "esd": build_esd_manifest,
        "ears": build_ears_manifest,
        "expresso": build_expresso_manifest,
    }
    for name in args.datasets:
        if name not in builders:
            raise ValueError(f"Unknown dataset: {name}")
        builders[name](args.raw_root, args.out_dir)


if __name__ == "__main__":
    main()
