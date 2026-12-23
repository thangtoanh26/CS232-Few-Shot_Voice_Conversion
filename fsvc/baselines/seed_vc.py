"""Optional upper-bound wrapper calling Plachtaa/seed-vc inference.py via subprocess."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from fsvc.audio import load_wav


def seedvc_convert(
    source_path: str | Path,
    ref_path: str | Path,
    seed_vc_dir: str | Path = "external/seed-vc",
    target_sr: int = 22050,
    diffusion_steps: int = 25,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run external Seed-VC repo as an optional upper bound (never used as our main method)."""
    repo = Path(seed_vc_dir)
    infer_py = repo / "inference.py"
    if not infer_py.exists():
        raise FileNotFoundError(
            f"Seed-VC not found at {infer_py}. Clone https://github.com/Plachtaa/seed-vc "
            f"into {repo} to use this optional upper-bound baseline."
        )
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        cmd = [
            sys.executable,
            str(infer_py),
            "--source",
            str(source_path),
            "--target",
            str(ref_path),
            "--output",
            str(out_dir),
            "--diffusion-steps",
            str(diffusion_steps),
        ]
        subprocess.run(cmd, cwd=str(repo), check=True)
        wavs = sorted(out_dir.glob("*.wav"))
        if not wavs:
            raise RuntimeError("Seed-VC finished without writing any output WAV file.")
        wav = load_wav(wavs[0], sr=target_sr)
    return wav, {"diffusion_steps": diffusion_steps}
