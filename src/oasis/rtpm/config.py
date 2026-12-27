"""Configuration loader and composite policy for RTPM (FR-11, FR-12, FR-14, NFR-4).

Loads rolling-window size, flag threshold, L1 escalation floor, audit sampling
fraction, task/role weighting, and composite combination policy from
``config/rtpm.yaml``. Exposes CRLF-normalized SHA-256 config hashing for run
manifest reproducibility (NFR-4).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]

CompositePolicy = Literal["mean", "min"]

VALID_COMPOSITE_POLICIES: frozenset[str] = frozenset({"mean", "min"})

REQUIRED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "window_size",
        "flag_threshold",
        "escalation_floor",
        "audit_fraction",
        "task_weight",
        "composite_policy",
    }
)


def _validate_unit_float(name: str, value: float) -> float:
    """Validate that *value* is a finite float in [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 1.0:
        raise ValueError(f"{name} must be finite and within [0.0, 1.0]; got {num!r}")
    return num


def _validate_unit_float_raw(name: str, value: Any) -> float:
    """Parse and validate a numeric config value in [0.0, 1.0] from YAML."""
    return _validate_unit_float(name, value)


@dataclass(frozen=True)
class RTPMConfig:
    """Frozen, validated configuration for Runtime Performance Monitoring (RTPM).

    Parameters
    ----------
    window_size:
        Number of consecutive recent outputs inspected by the rolling window (FR-14).
        Must be an integer >= 1.
    flag_threshold:
        Composite score boundary strictly below which a sustained window triggers
        an agent flag (FR-14). Must be in [0.0, 1.0].
    escalation_floor:
        L1 embedding-drift floor strictly below which outputs escalate to L2 judge
        (FR-12). Must be in [0.0, 1.0].
    audit_fraction:
        Random audit sampling probability in [0.0, 1.0] for outputs at or above
        ``escalation_floor`` (FR-12).
    task_weight:
        Weight assigned to task-context cosine similarity in L1 scoring; role-context
        receives ``1.0 - task_weight`` (FR-11). Must be in [0.0, 1.0].
    composite_policy:
        Rule for combining available layer scores into the composite value passed
        to the rolling window (``"mean"`` or ``"min"``).
    sha256:
        Hex-encoded 64-character SHA-256 digest of the source YAML config file (NFR-4).
    """

    window_size: int = 3
    flag_threshold: float = 0.5
    escalation_floor: float = 0.5
    audit_fraction: float = 0.1
    task_weight: float = 0.5
    composite_policy: str = "mean"
    sha256: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.window_size, bool) or not isinstance(self.window_size, int):
            raise TypeError(
                f"window_size must be an integer, got {type(self.window_size).__name__}"
            )
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1; got {self.window_size}")

        flag_threshold = _validate_unit_float("flag_threshold", self.flag_threshold)
        escalation_floor = _validate_unit_float(
            "escalation_floor", self.escalation_floor
        )
        audit_fraction = _validate_unit_float("audit_fraction", self.audit_fraction)
        task_weight = _validate_unit_float("task_weight", self.task_weight)

        if not isinstance(self.composite_policy, str) or (
            self.composite_policy not in VALID_COMPOSITE_POLICIES
        ):
            raise ValueError(
                f"composite_policy must be one of {sorted(VALID_COMPOSITE_POLICIES)}; "
                f"got {self.composite_policy!r}"
            )

        if not isinstance(self.sha256, str):
            raise TypeError(
                f"sha256 must be a string, got {type(self.sha256).__name__}"
            )

        object.__setattr__(self, "flag_threshold", flag_threshold)
        object.__setattr__(self, "escalation_floor", escalation_floor)
        object.__setattr__(self, "audit_fraction", audit_fraction)
        object.__setattr__(self, "task_weight", task_weight)


def _resolve_config_path(path: str | Path | None = None) -> Path:
    """Resolve the path to ``config/rtpm.yaml``."""
    if path is not None:
        return Path(path).resolve()
    cwd_path = Path("config/rtpm.yaml").resolve()
    if cwd_path.is_file():
        return cwd_path
    repo_root = Path(__file__).resolve().parents[3]
    return (repo_root / "config" / "rtpm.yaml").resolve()


def compute_rtpm_config_hash(path: str | Path | None = None) -> str:
    """Compute the CRLF-normalized SHA-256 digest of the RTPM config file (NFR-4).

    Parameters
    ----------
    path:
        Optional file path to ``rtpm.yaml``. Defaults to repository ``config/rtpm.yaml``.

    Returns
    -------
    str
        Hex-encoded 64-character SHA-256 digest string.

    Raises
    ------
    FileNotFoundError
        If the configuration file cannot be found.
    """
    config_path = _resolve_config_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"RTPM config not found at: {config_path}")
    raw_bytes = config_path.read_bytes()
    normalized_bytes = raw_bytes.replace(b"\r\n", b"\n")
    return hashlib.sha256(normalized_bytes).hexdigest()


def load_rtpm_config(path: str | Path | None = None) -> RTPMConfig:
    """Load and validate ``RTPMConfig`` from YAML (FR-11, FR-12, FR-14, NFR-4).

    Parameters
    ----------
    path:
        Optional file path to ``rtpm.yaml``. Defaults to repository ``config/rtpm.yaml``.

    Returns
    -------
    RTPMConfig
        Validated frozen configuration dataclass with ``sha256`` populated.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    TypeError
        If the parsed YAML top level is not a mapping or field types are invalid.
    ValueError
        If YAML parsing fails, required keys are missing, or field values fall
        outside valid ranges.
    """
    config_path = _resolve_config_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"RTPM config not found at: {config_path}")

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

    window_size_raw = data["window_size"]
    if isinstance(window_size_raw, bool) or not isinstance(window_size_raw, int):
        raise TypeError(
            f"window_size must be an integer, got {type(window_size_raw).__name__}"
        )

    return RTPMConfig(
        window_size=window_size_raw,
        flag_threshold=_validate_unit_float_raw("flag_threshold", data["flag_threshold"]),
        escalation_floor=_validate_unit_float_raw(
            "escalation_floor", data["escalation_floor"]
        ),
        audit_fraction=_validate_unit_float_raw("audit_fraction", data["audit_fraction"]),
        task_weight=_validate_unit_float_raw("task_weight", data["task_weight"]),
        composite_policy=str(data["composite_policy"])
        if isinstance(data["composite_policy"], str)
        else _invalid_policy_type(data["composite_policy"]),
        sha256=file_sha256,
    )


def _invalid_policy_type(raw: Any) -> str:
    """Raise ValueError for non-string composite_policy values."""
    raise ValueError(
        f"composite_policy must be a string in {sorted(VALID_COMPOSITE_POLICIES)}; "
        f"got {type(raw).__name__}"
    )


def composite(
    layer_scores: Mapping[str, float | None] | Sequence[float],
    policy: str = "mean",
) -> float:
    """Combine present layer scores into a composite scalar without mutating storage.

    Only non-``None`` scores present in ``layer_scores`` are combined; stored layer
    rows remain separate per FR-15.

    Parameters
    ----------
    layer_scores:
        Mapping of layer name (e.g. ``{"l1_embed": 0.8, "l2_judge": None}``) or
        a sequence of numeric scores for present layers.
    policy:
        Aggregation policy: ``"mean"`` (arithmetic mean) or ``"min"`` (minimum).

    Returns
    -------
    float
        Combined composite score over present layers.

    Raises
    ------
    TypeError
        If *layer_scores* is a string/bytes, invalid container, or contains non-numeric
        entries.
    ValueError
        If *policy* is unknown, no non-``None`` layer scores are present, or any score
        is non-finite.
    """
    if policy not in VALID_COMPOSITE_POLICIES:
        raise ValueError(
            f"Unknown composite policy {policy!r}; "
            f"must be one of {sorted(VALID_COMPOSITE_POLICIES)}"
        )

    raw_values: Iterable[float | None]
    if isinstance(layer_scores, Mapping):
        raw_values = layer_scores.values()
    elif isinstance(layer_scores, Sequence) and not isinstance(
        layer_scores, (str, bytes, bytearray)
    ):
        raw_values = layer_scores
    else:
        raise TypeError(
            f"layer_scores must be a Mapping or Sequence of floats, "
            f"got {type(layer_scores).__name__}"
        )

    present: list[float] = []
    for val in raw_values:
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(
                f"Layer score values must be numeric, got {type(val).__name__}"
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Layer score must be finite; got {fval!r}")
        present.append(fval)

    if not present:
        raise ValueError("Cannot compute composite score from empty layer_scores")

    if policy == "mean":
        return sum(present) / len(present)
    return min(present)
