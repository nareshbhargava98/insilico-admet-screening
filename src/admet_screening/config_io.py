"""Configuration loading helpers.

JSON is the canonical on-disk format so that the project runs on the
standard library plus NumPy alone. YAML is supported opportunistically: if
:mod:`yaml` is importable, ``.yaml``/``.yml`` files are accepted as well.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:  # optional extra, see the "yaml" extra in pyproject.toml
    import yaml as _yaml
except ImportError:  # pragma: no cover - exercised only without PyYAML
    _yaml = None

YAML_AVAILABLE = _yaml is not None

__all__ = ["YAML_AVAILABLE", "load_config"]


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a mapping from a JSON (always) or YAML (optional) file.

    Parameters
    ----------
    path:
        Path to a ``.json``, ``.yaml`` or ``.yml`` document.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    RuntimeError
        If a YAML file is requested but PyYAML is not installed.
    ValueError
        If the document does not decode to a mapping.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"configuration file not found: {config_path}")

    text = config_path.read_text(encoding="utf-8")
    suffix = config_path.suffix.lower()

    if suffix in {".yaml", ".yml"}:
        if _yaml is None:
            raise RuntimeError(
                "PyYAML is not installed; convert the configuration to JSON or "
                "install the optional 'yaml' extra."
            )
        data = _yaml.safe_load(text)
    else:
        data = json.loads(text)

    if not isinstance(data, dict):
        raise ValueError(f"configuration root must be a mapping: {config_path}")
    return data
