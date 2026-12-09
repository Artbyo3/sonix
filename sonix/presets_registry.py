"""Persistent user preset registry (~/.sonix/presets/*.yaml) for custom authored instruments."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Optional
import yaml

from .schema import InstrumentSpec


def _sanitize_preset_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    if not cleaned:
        raise ValueError(f"Invalid preset name: {name!r}")
    return cleaned


def get_presets_dir(presets_dir: str | Path | None = None) -> Path:
    """Return user presets directory (explicit override, SONIX_PRESETS_DIR, or ~/.sonix/presets)."""
    if presets_dir is not None:
        return Path(presets_dir)
    env_dir = os.environ.get("SONIX_PRESETS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".sonix" / "presets"


def _read_preset_file(path: Path) -> InstrumentSpec:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    return InstrumentSpec.model_validate(data)


def list_user_presets(presets_dir: str | Path | None = None) -> Dict[str, InstrumentSpec]:
    """Load and validate all user-saved instrument presets from disk."""
    root = get_presets_dir(presets_dir)
    if not root.exists():
        return {}
    presets: Dict[str, InstrumentSpec] = {}
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".yaml", ".yml", ".json"):
            continue
        presets[p.stem] = _read_preset_file(p)
    return presets


def load_user_preset(name: str, presets_dir: str | Path | None = None) -> Optional[InstrumentSpec]:
    """Load a single saved user preset by name if it exists on disk."""
    root = get_presets_dir(presets_dir)
    if not root.exists():
        return None
    for ext in (".yaml", ".yml", ".json"):
        candidate = root / f"{name}{ext}"
        if candidate.is_file():
            return _read_preset_file(candidate)
    return None


def save_user_preset(
    name: str,
    spec: InstrumentSpec,
    presets_dir: str | Path | None = None,
) -> Path:
    """Persist an authored InstrumentSpec as a named YAML preset on disk."""
    safe_name = _sanitize_preset_name(name)
    root = get_presets_dir(presets_dir)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"{safe_name}.yaml"
    payload = spec.model_dump(exclude_none=True)
    dest.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return dest
