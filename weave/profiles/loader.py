"""Deterministic profile discovery and strict loading."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import HardwareProfile

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


def discover_profiles(data_dir: str | Path | None = None) -> tuple[Path, ...]:
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    if not root.is_dir():
        raise FileNotFoundError(f"profile directory not found: {root}")
    files = tuple(sorted(root.glob("*.json")))
    if not files:
        raise FileNotFoundError(f"no *.json profile files under {root}")
    return files


def load_profile(path: str | Path) -> HardwareProfile:
    source = Path(path)
    try:
        raw: Any = json.loads(source.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{source}: unreadable profile JSON: {exc}") from None
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: profile root must be a JSON object")
    try:
        return HardwareProfile.from_dict(raw, source_path=source.as_posix())
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"{source}: {exc}") from None


def load_profiles(data_dir: str | Path | None = None) -> dict[str, HardwareProfile]:
    out: dict[str, HardwareProfile] = {}
    for path in discover_profiles(data_dir):
        profile = load_profile(path)
        if profile.hw_id in out:
            raise ValueError(f"duplicate hw_id {profile.hw_id!r} in {path}")
        out[profile.hw_id] = profile
    return out


def load_profile_by_hw(hw_id: str, data_dir: str | Path | None = None) -> HardwareProfile:
    profiles = load_profiles(data_dir)
    if hw_id not in profiles:
        raise KeyError(f"unknown hw_id {hw_id!r}; known: {sorted(profiles)}")
    return profiles[hw_id]