"""Dataset download helpers and CLI (``python -m fsvc.data.download <name> --root data/raw``)."""

from __future__ import annotations

import argparse
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

VCTK_URL = "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip"
EARS_RELEASE_BASE = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset"
EARS_META_URLS = {
    "speaker_statistics.json": (
        "https://raw.githubusercontent.com/facebookresearch/ears_dataset/main/speaker_statistics.json"  # UNVERIFIED
    ),
    "transcripts.json": (
        "https://raw.githubusercontent.com/facebookresearch/ears_dataset/main/transcripts.json"  # UNVERIFIED
    ),
}
LIBRITTS_R_100_URL = "https://www.openslr.org/resources/141/train_clean_100.tar.gz"
EXPRESSO_URL = "https://dl.fbaipublicfiles.com/textless_nlp/expresso/expresso.tar"  # UNVERIFIED


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest}")
        return dest
    print(f"[download] {url} -> {dest}")
    try:
        from tqdm import tqdm

        class _TqdmHook:
            def __init__(self) -> None:
                self.bar = None

            def __call__(self, block_num: int, block_size: int, total_size: int) -> None:
                if self.bar is None:
                    self.bar = tqdm(total=total_size if total_size > 0 else None, unit="B", unit_scale=True)
                self.bar.update(block_size)

        hook = _TqdmHook()
        urllib.request.urlretrieve(url, str(dest), reporthook=hook)
        if hook.bar is not None:
            hook.bar.close()
    except ImportError:
        urllib.request.urlretrieve(url, str(dest))
    return dest


def _extract_archive(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {archive} -> {out_dir}")
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(out_dir)
    elif name.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(out_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive}")


def download_vctk(root: Path, keep_archive: bool = False) -> None:
    dest_dir = root / "vctk"
    archive = dest_dir / "VCTK-Corpus-0.92.zip"
    _download_file(VCTK_URL, archive)
    _extract_archive(archive, dest_dir)
    if not keep_archive and archive.exists():
        archive.unlink()


def download_ears(
    root: Path,
    speakers: list[str] | None = None,
    keep_archive: bool = False,
) -> None:
    dest_dir = root / "ears"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in EARS_META_URLS.items():
        try:
            _download_file(url, dest_dir / fname)
        except Exception as exc:
            print(f"[warn] Could not fetch {fname} from {url}: {exc}")
    spk_list = speakers or [f"p{i:03d}" for i in range(1, 108)]
    for spk in spk_list:
        spk_dir = dest_dir / spk
        if spk_dir.exists() and any(spk_dir.rglob("*.wav")):
            print(f"[skip] EARS {spk} already extracted.")
            continue
        url = f"{EARS_RELEASE_BASE}/{spk}.zip"
        archive = dest_dir / f"{spk}.zip"
        _download_file(url, archive)
        _extract_archive(archive, dest_dir)
        if not keep_archive and archive.exists():
            archive.unlink()


def download_libritts_r(root: Path, keep_archive: bool = False) -> None:
    dest_dir = root / "libritts_r"
    archive = dest_dir / "train_clean_100.tar.gz"
    _download_file(LIBRITTS_R_100_URL, archive)
    _extract_archive(archive, dest_dir)
    if not keep_archive and archive.exists():
        archive.unlink()


def download_expresso(root: Path, keep_archive: bool = False) -> None:
    print(
        "[note] EXPRESSO_URL is marked # UNVERIFIED. If download fails, use Hugging Face mirror "
        "'ylacombe/expresso'."
    )
    dest_dir = root / "expresso"
    archive = dest_dir / "expresso.tar"
    _download_file(EXPRESSO_URL, archive)
    _extract_archive(archive, dest_dir)
    if not keep_archive and archive.exists():
        archive.unlink()


def print_esd_instructions(root: Path) -> None:
    esd_dir = root / "esd"
    print(
        "ESD (Emotional Speech Dataset) must be downloaded MANUALLY.\n"
        "1. Open: https://github.com/HLTSingapore/Emotional-Speech-Data\n"
        "2. Follow the Google Drive download link in the README.\n"
        "3. Extract English speakers 0011..0020 into:\n"
        f"   {esd_dir.resolve()}/0011..0020/\n"
        "Each speaker folder should contain Neutral/, Happy/, Angry/, Sad/, Surprise/ and <spk>.txt."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download speech datasets for FSVC.")
    parser.add_argument("dataset", choices=["vctk", "ears", "esd", "expresso", "libritts_r"])
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--speakers", nargs="*", default=None, help="Subset of EARS speakers (e.g. p001 p002)")
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()

    if args.dataset == "vctk":
        download_vctk(args.root, keep_archive=args.keep_archive)
    elif args.dataset == "ears":
        download_ears(args.root, speakers=args.speakers, keep_archive=args.keep_archive)
    elif args.dataset == "esd":
        print_esd_instructions(args.root)
    elif args.dataset == "expresso":
        download_expresso(args.root, keep_archive=args.keep_archive)
    elif args.dataset == "libritts_r":
        download_libritts_r(args.root, keep_archive=args.keep_archive)
    _ = shutil  # keep explicit import clarity if extended


if __name__ == "__main__":
    main()
