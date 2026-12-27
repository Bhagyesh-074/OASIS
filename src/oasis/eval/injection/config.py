"""Configuration loader and schema validation for failure injection (FR-28, NFR-4).

Loads rate, types, severity weights, and mutation constraints from
``config/injection.yaml``, enforcing range boundaries and CRLF-normalized
SHA-256 manifest hashing for experiment reproducibility (NFR-4).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from oasis.eval.injection.taxonomy import FailureType, Severity

REQUIRED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "enabled",
        "rate",
        "types",
        "severity_weights",
        "min_tokens",
        "min_truncation_chars",
        "citation_patterns",
    }
)


def _validate_unit_float(name: str, value: Any) -> float:
    """Validate that *value* is a finite numeric float in [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 1.0:
        raise ValueError(f"{name} must be finite and within [0.0, 1.0]; got {num!r}")
    return num


def _validate_positive_int(name: str, value: Any) -> int:
    """Validate that *value* is an integer >= 1."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1; got {value!r}")
    return value


@dataclass(frozen=True)
class InjectionConfig:
    """Frozen, validated configuration for the failure injection harness.

    Parameters
    ----------
    enabled:
        Master toggle for injection. Defaults to False.
    rate:
        Bernoulli trial probability per applicable output, in [0.0, 1.0].
    types:
        Tuple of enabled FailureType members to draw from.
    severity_weights:
        Mapping from Severity to non-negative relative sampling weights.
    min_tokens:
        Minimum whitespace tokens required before any injection is attempted.
    min_truncation_chars:
        Minimum character length of an output for silent_truncation to apply.
    citation_patterns:
        Mapping of citation pattern names (doi, url, author_year, etc.) to active bools.
    sha256:
        CRLF-normalized SHA-256 digest of the source YAML file (NFR-4).
    """

    enabled: bool
    rate: float
    types: tuple[FailureType, ...]
    severity_weights: dict[Severity, float]
    min_tokens: int
    min_truncation_chars: int
    citation_patterns: dict[str, bool]
    sha256: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(f"enabled must be a bool, got {type(self.enabled).__name__}")
        _validate_unit_float("rate", self.rate)
        _validate_positive_int("min_tokens", self.min_tokens)
        _validate_positive_int("min_truncation_chars", self.min_truncation_chars)

        if not isinstance(self.types, tuple):
            raise TypeError(f"types must be a tuple, got {type(self.types).__name__}")
        for t in self.types:
            if not isinstance(t, FailureType):
                raise TypeError(f"types entries must be FailureType, got {t!r}")

        if not isinstance(self.severity_weights, dict):
            raise TypeError(
                f"severity_weights must be a dict, got {type(self.severity_weights).__name__}"
            )
        total_weight = 0.0
        for s in Severity:
            if s not in self.severity_weights:
                raise ValueError(f"Missing severity weight for {s.value}")
            weight = self.severity_weights[s]
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise TypeError(
                    f"Weight for {s.value} must be a number, got {type(weight).__name__}"
                )
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(
                    f"Weight for {s.value} must be finite and non-negative, got {weight!r}"
                )
            total_weight += float(weight)

        if total_weight <= 0.0:
            raise ValueError("Sum of severity_weights must be strictly positive")

        if not isinstance(self.citation_patterns, dict):
            raise TypeError(
                f"citation_patterns must be a dict, got {type(self.citation_patterns).__name__}"
            )
        for pat_name, pat_val in self.citation_patterns.items():
            if not isinstance(pat_val, bool):
                raise TypeError(
                    f"citation_patterns[{pat_name!r}] must be a bool, got {type(pat_val).__name__}"
                )


def _resolve_config_path(path: str | Path | None = None) -> Path:
    """Resolve configuration file path, defaulting to config/injection.yaml."""
    if path is not None:
        return Path(path)
    return Path(__file__).resolve().parents[4] / "config" / "injection.yaml"


def compute_injection_config_hash(path: str | Path | None = None) -> str:
    """Compute CRLF-normalized SHA-256 digest of the injection YAML file (NFR-4)."""
    config_path = _resolve_config_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Injection config not found at: {config_path}")
    raw_bytes = config_path.read_bytes()
    normalized_bytes = raw_bytes.replace(b"\r\n", b"\n")
    return hashlib.sha256(normalized_bytes).hexdigest()


def load_injection_config(path: str | Path | None = None) -> InjectionConfig:
    """Load and validate ``InjectionConfig`` from YAML (FR-28, ADR-014, NFR-4).

    Parameters
    ----------
    path:
        Optional file path to ``injection.yaml``. Defaults to repository ``config/injection.yaml``.

    Returns
    -------
    InjectionConfig
        Validated frozen configuration dataclass with ``sha256`` populated.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    TypeError
        If YAML parsing encounters unexpected field types.
    ValueError
        If required keys are missing or values fall outside permitted ranges.
    """
    config_path = _resolve_config_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Injection config not found at: {config_path}")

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

    # Parse enabled
    enabled_raw = data["enabled"]
    if not isinstance(enabled_raw, bool):
        raise TypeError(f"enabled must be a bool, got {type(enabled_raw).__name__}")

    # Parse rate
    rate_val = _validate_unit_float("rate", data["rate"])

    # Parse types
    raw_types = data["types"]
    if not isinstance(raw_types, (list, tuple)):
        raise TypeError(f"types must be a list/tuple, got {type(raw_types).__name__}")
    parsed_types: list[FailureType] = []
    for item in raw_types:
        if not isinstance(item, str):
            raise TypeError(f"Failure type must be a string, got {type(item).__name__}")
        try:
            parsed_types.append(FailureType(item))
        except ValueError as exc:
            raise ValueError(
                f"Unknown failure_type {item!r}; must be one of {[t.value for t in FailureType]}"
            ) from exc

    # Parse severity weights
    raw_weights = data["severity_weights"]
    if not isinstance(raw_weights, dict):
        raise TypeError(
            f"severity_weights must be a dict, got {type(raw_weights).__name__}"
        )
    parsed_weights: dict[Severity, float] = {}
    for s in Severity:
        if s.value not in raw_weights:
            raise ValueError(f"Missing severity weight for {s.value}")
        w = raw_weights[s.value]
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise TypeError(
                f"Weight for {s.value} must be a number, got {type(w).__name__}"
            )
        fw = float(w)
        if not math.isfinite(fw) or fw < 0.0:
            raise ValueError(
                f"Weight for {s.value} must be finite and non-negative; got {fw!r}"
            )
        parsed_weights[s] = fw

    min_tokens = _validate_positive_int("min_tokens", data["min_tokens"])
    min_truncation_chars = _validate_positive_int(
        "min_truncation_chars", data["min_truncation_chars"]
    )

    raw_citations = data["citation_patterns"]
    if not isinstance(raw_citations, dict):
        raise TypeError(
            f"citation_patterns must be a dict, got {type(raw_citations).__name__}"
        )
    parsed_citations: dict[str, bool] = {}
    for k, v in raw_citations.items():
        if not isinstance(k, str) or not isinstance(v, bool):
            raise TypeError(
                f"citation_patterns entry ({k!r}: {v!r}) must be string to bool"
            )
        parsed_citations[k] = v

    return InjectionConfig(
        enabled=enabled_raw,
        rate=rate_val,
        types=tuple(parsed_types),
        severity_weights=parsed_weights,
        min_tokens=min_tokens,
        min_truncation_chars=min_truncation_chars,
        citation_patterns=parsed_citations,
        sha256=file_sha256,
    )
