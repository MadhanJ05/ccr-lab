"""Configuration loading.

Configs are plain YAML files. Relative paths inside a config are resolved against the
repository root, which is the parent of the folder that holds the config file
(``config/base.yaml`` -> repository root).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a configuration value is missing or invalid."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config and record where it came from.

    Adds two private keys: ``_config_path`` (absolute path of the file) and ``_root``
    (directory used to resolve relative paths).
    """
    path = Path(path).resolve()
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open() as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(path)
    cfg.setdefault("_root", str(path.parent.parent))
    return cfg


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    """Return ``cfg['paths'][key]`` as an absolute path."""
    try:
        rel = cfg["paths"][key]
    except KeyError as exc:
        raise ConfigError(f"missing paths.{key} in config") from exc
    p = Path(rel)
    return p if p.is_absolute() else Path(cfg["_root"]) / p
