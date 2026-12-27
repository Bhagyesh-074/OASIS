"""Configuration loader and schema for Configuration Memory (FR-21..FR-23, NFR-4).

Loads k-NN count ``k``, ``similarity_floor``, and ``write_quality_threshold``
from ``config/cm.yaml`` and exposes a CRLF-normalised SHA-256 hash for run
manifest reproducibility (NFR-4).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

REQUIRED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "k",
        "similarity_floor",
        "write_quality_threshold",
    }
)


def _validate_unit_float(name: str, value: Any) -> float:
    """Validate that *value* is a finite number in [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 1.0:
        raise ValueError(f"{name} must be finite and within [0.0, 1.0]; got {num!r}")
    return num


@dataclass(frozen=True)
class CMConfig:
    """Frozen, validated configuration for Configuration Memory (FR-21..FR-23).

    Parameters
    ----------
    k:
        Number of nearest neighbours returned by exact cosine search (FR-22).
        Must be an integer >= 1.
    similarity_floor:
        Minimum cosine similarity required to return a stored seed configuration
        (FR-22). Must be in [0.0, 1.0].
    write_quality_threshold:
        Minimum run quality required for completed runs to be written to memory
        (FR-21). Must be in [0.0, 1.0].
    sha256:
        Hex-encoded 64-character SHA-256 digest of ``config/cm.yaml`` (NFR-4).
    """

    k: int = 3
    similarity_floor: float = 0.75
    write_quality_threshold: float = 0.7
    sha256: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.k, bool) or not isinstance(self.k, int):
            raise TypeError(f"k must be an integer, got {type(self.k).__name__}")
        if self.k < 1:
            raise ValueError(f"k must be >= 1; got {self.k}")

        similarity_floor = _validate_unit_float(
            "similarity_floor", self.similarity_floor
        )
        write_quality_threshold = _validate_unit_float(
            "write_quality_threshold", self.write_quality_threshold
        )

        if not isinstance(self.sha256, str):
            raise TypeError(
                f"sha256 must be a string, got {type(self.sha256).__name__}"
            )

        object.__setattr__(self, "similarity_floor", similarity_floor)
        object.__setattr__(self, "write_quality_threshold", write_quality_threshold)


def _resolve_config_path(path: str | Path | None = None) -> Path:
    """Resolve the path to ``config/cm.yaml``."""
    if path is not None:
        return Path(path).resolve()
    cwd_path = Path("config/cm.yaml").resolve()
    if cwd_path.is_file():
        return cwd_path
    repo_root = Path(__file__).resolve().parents[3]
    return (repo_root / "config" / "cm.yaml").resolve()


def compute_cm_config_hash(path: str | Path | None = None) -> str:
    """Compute the CRLF-normalised SHA-256 digest of ``config/cm.yaml`` (NFR-4)."""
    config_path = _resolve_config_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"CM config not found at: {config_path}")
    raw_bytes = config_path.read_bytes()
    return hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()


def load_cm_config(path: str | Path | None = None) -> CMConfig:
    """Load and validate :class:`CMConfig` from YAML (FR-21..FR-23, NFR-4).

    Parameters
    ----------
    path:
        Optional path to ``cm.yaml``. Defaults to repository ``config/cm.yaml``.

    Returns
    -------
    CMConfig
        Validated frozen dataclass with ``sha256`` populated.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    TypeError
        If parsed YAML is not a mapping or field types are invalid.
    ValueError
        If YAML parsing fails, required keys are missing, or values violate ranges.
    """
    config_path = _resolve_config_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"CM config not found at: {config_path}")

    raw_bytes = config_path.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()

    try:
        data = yaml.safe_load(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse YAML from {config_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise TypeError(
            f"Expected top-level mapping in {config_path}, got {type(data).__name__}"
        )

    missing = REQUIRED_CONFIG_KEYS - set(data.keys())
    if missing:
        raise ValueError(
            f"Missing required configuration key(s) in {config_path}: {sorted(missing)}"
        )

    k_raw = data["k"]
    if isinstance(k_raw, bool) or not isinstance(k_raw, int):
        raise TypeError(f"k must be an integer, got {type(k_raw).__name__}")

    return CMConfig(
        k=k_raw,
        similarity_floor=_validate_unit_float(
            "similarity_floor", data["similarity_floor"]
        ),
        write_quality_threshold=_validate_unit_float(
            "write_quality_threshold", data["write_quality_threshold"]
        ),
        sha256=file_sha256,
    )
