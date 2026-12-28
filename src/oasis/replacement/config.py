"""Configuration loader and schema for Replacement Engine (FR-16, FR-20, NFR-4).

Loads ``max_replacements_per_run`` and ordered ``dimension_to_templates`` from
``config/replacement.yaml``. Validates every referenced template ID against
``config/templates.yaml`` and computes a CRLF-normalised SHA-256 hash (NFR-4).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from oasis.replacement.templates import TemplateLibrary, load_template_library

REQUIRED_DIMENSIONS: frozenset[str] = frozenset(
    {
        "relevance",
        "factuality",
        "adherence",
        "completeness",
        "efficiency",
        "composite",
    }
)

REQUIRED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "max_replacements_per_run",
        "dimension_to_templates",
    }
)


def _default_dimension_mapping() -> dict[str, tuple[str, ...]]:
    """Return uncalibrated default ordered template lists per score dimension."""
    return {
        "relevance": ("accurate_slow", "fast_cheap"),
        "factuality": ("accurate_slow",),
        "adherence": ("accurate_slow",),
        "completeness": ("accurate_slow",),
        "efficiency": ("fast_cheap",),
        "composite": ("accurate_slow", "fast_cheap"),
    }


@dataclass(frozen=True)
class ReplacementConfig:
    """Frozen, validated configuration for Replacement Engine (FR-16, FR-20, NFR-4).

    Parameters
    ----------
    max_replacements_per_run:
        Maximum total executed swaps permitted in a single run (FR-20). Must be >= 0.
    dimension_to_templates:
        Mapping from score dimension (``relevance``, ``factuality``, ``adherence``,
        ``completeness``, ``efficiency``, plus fallback ``composite``) to an ordered
        sequence of template IDs.
    sha256:
        Hex-encoded 64-character SHA-256 digest of ``config/replacement.yaml`` (NFR-4).
    """

    max_replacements_per_run: int = 2
    dimension_to_templates: Mapping[str, tuple[str, ...]] = field(
        default_factory=_default_dimension_mapping
    )
    sha256: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.max_replacements_per_run, bool) or not isinstance(
            self.max_replacements_per_run, int
        ):
            raise TypeError(
                "max_replacements_per_run must be an integer, "
                f"got {type(self.max_replacements_per_run).__name__}"
            )
        if self.max_replacements_per_run < 0:
            raise ValueError(
                f"max_replacements_per_run must be >= 0; "
                f"got {self.max_replacements_per_run}"
            )

        if not isinstance(self.dimension_to_templates, Mapping):
            raise TypeError(
                "dimension_to_templates must be a mapping, "
                f"got {type(self.dimension_to_templates).__name__}"
            )

        missing_dims = REQUIRED_DIMENSIONS - set(self.dimension_to_templates.keys())
        if missing_dims:
            raise ValueError(
                f"Missing required dimension mapping key(s): {sorted(missing_dims)}"
            )

        normalized: dict[str, tuple[str, ...]] = {}
        for dim, raw_seq in self.dimension_to_templates.items():
            if not isinstance(dim, str) or not dim.strip():
                raise ValueError("Dimension key must be a non-empty string")
            if isinstance(raw_seq, (str, bytes, bytearray)) or not isinstance(
                raw_seq, Sequence
            ):
                raise TypeError(
                    f"dimension_to_templates[{dim!r}] must be an ordered sequence "
                    f"of template IDs, got {type(raw_seq).__name__}"
                )
            tids: list[str] = []
            for tid in raw_seq:
                if not isinstance(tid, str) or not tid.strip():
                    raise ValueError(
                        f"Template ID in dimension_to_templates[{dim!r}] must be non-empty"
                    )
                if tid.strip() in tids:
                    raise ValueError(f"Duplicate template {tid!r} in dimension {dim!r}")
                tids.append(tid.strip())
            if not tids:
                raise ValueError(
                    f"dimension_to_templates[{dim!r}] must contain at least one template ID"
                )
            normalized[dim] = tuple(tids)

        if not isinstance(self.sha256, str):
            raise TypeError(
                f"sha256 must be a string, got {type(self.sha256).__name__}"
            )

        object.__setattr__(self, "dimension_to_templates", normalized)


def validate_templates_exist(
    cfg: ReplacementConfig, library: TemplateLibrary
) -> None:
    """Validate every template ID referenced in *cfg* exists in *library*.

    Raises
    ------
    ValueError
        If any template ID in ``cfg.dimension_to_templates`` is missing from *library*.
    """
    available = set(library.ids)
    unknown: list[str] = []
    for dim, tids in cfg.dimension_to_templates.items():
        for tid in tids:
            if tid not in available:
                unknown.append(f"{dim}:{tid}")
    if unknown:
        raise ValueError(
            f"Unknown template ID(s) referenced in replacement config: "
            f"{sorted(unknown)}; available templates: {sorted(available)}"
        )


def _resolve_config_path(path: str | Path | None = None) -> Path:
    """Resolve the path to ``config/replacement.yaml``."""
    if path is not None:
        return Path(path).resolve()
    cwd_path = Path("config/replacement.yaml").resolve()
    if cwd_path.is_file():
        return cwd_path
    repo_root = Path(__file__).resolve().parents[3]
    return (repo_root / "config" / "replacement.yaml").resolve()


def compute_replacement_config_hash(path: str | Path | None = None) -> str:
    """Compute CRLF-normalised SHA-256 digest of ``replacement.yaml`` (NFR-4)."""
    config_path = _resolve_config_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Replacement config not found at: {config_path}")
    raw_bytes = config_path.read_bytes()
    return hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()


def load_replacement_config(
    path: str | Path | None = None,
    *,
    library: TemplateLibrary | None = None,
    templates_path: str | Path | None = None,
) -> ReplacementConfig:
    """Load and validate ``ReplacementConfig`` from YAML and verify template IDs.

    Parameters
    ----------
    path:
        Optional path to ``replacement.yaml``. Defaults to repository
        ``config/replacement.yaml``.
    library:
        Optional pre-loaded :class:`TemplateLibrary` to validate template references
        against. If omitted, loads ``config/templates.yaml``.
    templates_path:
        Optional override path to ``templates.yaml`` used when *library* is ``None``.

    Returns
    -------
    ReplacementConfig
        Validated frozen configuration dataclass with ``sha256`` populated.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    TypeError
        If the parsed YAML structure or field types are invalid.
    ValueError
        If YAML parsing fails, required keys are missing, constraints are violated,
        or any referenced template ID is absent from the template library.
    """
    config_path = _resolve_config_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Replacement config not found at: {config_path}")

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

    raw_mapping = data["dimension_to_templates"]
    if not isinstance(raw_mapping, Mapping):
        raise TypeError(
            "dimension_to_templates must be a mapping, "
            f"got {type(raw_mapping).__name__}"
        )

    coerced_mapping: dict[str, tuple[str, ...]] = {}
    for dim_key, entry in raw_mapping.items():
        if isinstance(entry, str):
            coerced_mapping[str(dim_key)] = (entry,)
        elif isinstance(entry, Sequence) and not isinstance(entry, (bytes, bytearray)):
            coerced_mapping[str(dim_key)] = tuple(entry)
        else:
            raise TypeError(
                f"dimension_to_templates[{dim_key!r}] must be a list of template IDs, "
                f"got {type(entry).__name__}"
            )

    cfg = ReplacementConfig(
        max_replacements_per_run=data["max_replacements_per_run"],
        dimension_to_templates=coerced_mapping,
        sha256=file_sha256,
    )
    resolved_lib = (
        library if library is not None else load_template_library(templates_path)
    )
    validate_templates_exist(cfg, resolved_lib)
    return cfg
