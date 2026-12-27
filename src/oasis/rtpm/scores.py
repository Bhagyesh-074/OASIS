"""Layer-separated score schema and sink protocol (FR-15, docs/DATABASE.md)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

ScoreLayer = Literal["l1_embed", "l2_judge", "l3_verifier"]

VALID_SCORE_LAYERS: frozenset[str] = frozenset(
    {"l1_embed", "l2_judge", "l3_verifier"}
)


def _check_optional_finite(name: str, value: float | None) -> float | None:
    """Validate optional score metric is finite (not bool, nan, or inf)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric or None, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite; got {num!r}")
    return num


class DuplicateLayerScoreError(ValueError):
    """Raised when writing a second score row for the same ``(output_id, layer)``."""


@dataclass(frozen=True)
class ScoreRecord:
    """Immutable score record mirroring the ``score`` table in ``docs/DATABASE.md``.

    L1, L2, and L3 scores are persisted as separate rows keyed by
    ``(output_id, layer)`` and are never collapsed before storage (FR-15).
    """

    score_id: str
    output_id: str
    layer: str
    relevance: float | None = None
    factuality: float | None = None
    adherence: float | None = None
    completeness: float | None = None
    efficiency: float | None = None
    composite: float | None = None
    scorer_model: str | None = None
    rubric_version: str | None = None
    cost_usd: float = 0.0
    details_json: dict[str, Any] | None = None
    computed_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self) -> None:
        if not isinstance(self.score_id, str) or not self.score_id.strip():
            raise ValueError("score_id must not be blank")
        if not isinstance(self.output_id, str) or not self.output_id.strip():
            raise ValueError("output_id must not be blank")
        if self.layer not in VALID_SCORE_LAYERS:
            raise ValueError(
                f"Unknown layer {self.layer!r}; "
                f"must be one of {sorted(VALID_SCORE_LAYERS)}"
            )
        if self.details_json is not None and self.layer != "l3_verifier":
            raise ValueError("Verifier details require the L3 layer")
        if not isinstance(self.computed_at, str) or not self.computed_at.strip():
            raise ValueError("computed_at must not be blank")

        for metric_name in (
            "relevance",
            "factuality",
            "adherence",
            "completeness",
            "efficiency",
            "composite",
        ):
            checked = _check_optional_finite(
                metric_name, getattr(self, metric_name)
            )
            object.__setattr__(self, metric_name, checked)

        cost = _check_optional_finite("cost_usd", self.cost_usd)
        assert cost is not None  # cost_usd defaults to 0.0
        if cost < 0.0:
            raise ValueError(f"cost_usd must be non-negative; got {cost!r}")
        object.__setattr__(self, "cost_usd", cost)


@runtime_checkable
class ScoreSink(Protocol):
    """Protocol for persisting layer-separated :class:`ScoreRecord` rows (FR-15)."""

    def write(self, record: ScoreRecord) -> None:
        """Persist a single layer score record.

        Implementations must enforce ``UNIQUE(output_id, layer)`` and must not
        merge or overwrite existing layers.
        """
        ...  # pragma: no cover


# TODO: Add SqliteScoreSink implementing ScoreSink against oasis.db once db/
#       schema writers are available (kept decoupled per FR-15 and module boundaries).


class InMemoryScoreSink:
    """In-memory :class:`ScoreSink` preserving per-layer rows and uniqueness.

    Mirrors ``UNIQUE (output_id, layer)`` on the SQLite ``score`` table: attempting
    to write a second record for the same ``(output_id, layer)`` raises
    :class:`DuplicateLayerScoreError` without modifying stored rows.
    """

    def __init__(self) -> None:
        self._records: list[ScoreRecord] = []
        self._by_key: dict[tuple[str, str], ScoreRecord] = {}

    def write(self, record: ScoreRecord) -> None:
        """Store *record*, enforcing uniqueness on ``(output_id, layer)``.

        Parameters
        ----------
        record:
            Layer score record to persist.

        Raises
        ------
        DuplicateLayerScoreError
            If a score for ``(record.output_id, record.layer)`` already exists.
        """
        key = (record.output_id, record.layer)
        if key in self._by_key:
            raise DuplicateLayerScoreError(
                f"Duplicate score for (output_id={record.output_id!r}, "
                f"layer={record.layer!r}); UNIQUE(output_id, layer) violated"
            )
        self._by_key[key] = record
        self._records.append(record)

    @property
    def records(self) -> list[ScoreRecord]:
        """Return a shallow copy of all stored score records in write order."""
        return list(self._records)

    def for_output(self, output_id: str) -> dict[str, ScoreRecord]:
        """Return stored layer rows for *output_id* keyed by layer name."""
        return {
            layer: rec
            for (oid, layer), rec in self._by_key.items()
            if oid == output_id
        }

    def clear(self) -> None:
        """Clear all stored score records."""
        self._records.clear()
        self._by_key.clear()
