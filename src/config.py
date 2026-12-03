"""Configuration loading and dataset-presence checks (C10).

All paths and thresholds live in ``configs/config.yaml``; code reads them
through :func:`load_config` instead of hard-coding values.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"


class DatasetMissingError(RuntimeError):
    """Raised when a required dataset is absent; message tells the user how to get it."""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML config. Falls back to a minimal parser-free error if PyYAML is missing."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required: pip install -r requirements.txt") from exc
    with open(cfg_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def require_path(path: str | Path, dataset_name: str, instructions: str) -> Path:
    """Return ``path`` if it exists, else raise a clear, actionable error (never an obscure crash)."""
    p = Path(path)
    if not p.exists():
        raise DatasetMissingError(
            f"{dataset_name} not found at: {p}\nHow to get it: {instructions}\n"
            "Or run: python scripts/download_data.py --help"
        )
    return p


def fernet_key(cfg: dict[str, Any]) -> bytes:
    """Return the Fernet key for the embedding store.

    Priority: ``EMBEDDING_KEY`` environment variable, else the key file named
    by the ``EMBEDDING_KEY_FILE`` env var, else ``data_private/fernet.key``
    (created on first use by the store). The key is never committed to git.
    """
    env_key = os.environ.get("EMBEDDING_KEY")
    if env_key:
        return env_key.encode()
    key_file = Path(os.environ.get("EMBEDDING_KEY_FILE", "data_private/fernet.key"))
    if key_file.exists():
        return key_file.read_bytes().strip()
    return _missing_key(key_file)


def _missing_key(key_file: Path) -> bytes:
    raise FileNotFoundError(
        f"No Fernet key found. Set EMBEDDING_KEY, or let the store create one at {key_file} "
        "via EncryptedEmbeddingStore(..., create_key=True)."
    )
