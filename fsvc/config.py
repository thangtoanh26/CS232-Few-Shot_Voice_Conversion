"""YAML configuration loader with recursive merge over base.yaml."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_BASE_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "base.yaml"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} must be a YAML mapping.")
    return data


def load_config(
    config_path: str | Path | None = None,
    base_path: str | Path = DEFAULT_BASE_CONFIG,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load base YAML config, optionally merge a model/experiment config and dict overrides."""
    cfg = load_yaml(base_path)
    if config_path is not None:
        cfg_p = Path(config_path)
        if cfg_p.resolve() != Path(base_path).resolve():
            cfg = _deep_merge(cfg, load_yaml(cfg_p))
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


def get_audio_fmax(audio_cfg: dict[str, Any]) -> float:
    """Resolve effective fmax (None means Nyquist sr/2)."""
    fmax = audio_cfg.get("fmax")
    return float(audio_cfg["sr"]) / 2.0 if fmax is None else float(fmax)
