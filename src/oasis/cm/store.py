"""MemoryEntry schema and MemoryStore protocol mirroring DATABASE.md (FR-21, FR-23)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable


def _require_non_blank(name: str, value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must not be blank")
    return value


def _require_pinned_model(name: str, value: str) -> str:
    checked = _require_non_blank(name, value)
    if "latest" in checked.strip().lower():
        raise ValueError(
            f"{name} identifier {checked!r} rejected under NFR-5 "
            "(aliases containing 'latest' are prohibited)"
        )
    return checked.strip()


def _require_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite; got {num!r}")
    return num


def _require_json_dict(name: str, value: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dict, got {type(value).__name__}")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be JSON-serialisable: {exc}") from exc
    return dict(value)


@dataclass(frozen=True)
class MemoryEntry:
    """Immutable stored run configuration mirroring ``config_memory`` (FR-21).

    Note on schema
    --------------
    ``task_id`` is an extra field NOT present in ``docs/DATABASE.md``'s
    ``config_memory`` DDL; it is carried explicitly here so H5 retrieval-side
    exclusion (``exclude_task_ids``) prevents same-task leakage. The ``db/``
    owner must add a ``task_id TEXT NOT NULL`` column to ``config_memory``
    before wiring SQLite persistence.
    """

    mem_id: str
    source_run_id: str
    task_id: str  # EXTRA FIELD (not in docs/DATABASE.md yet): required for H5 task exclusion
    domain: str
    statement: str
    embedding: list[float]
    embed_model: str
    complexity_profile: dict[str, Any]
    budget: dict[str, Any]
    config: dict[str, Any]
    quality: float
    cost_usd: float
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self) -> None:
        _require_non_blank("mem_id", self.mem_id)
        _require_non_blank("source_run_id", self.source_run_id)
        _require_non_blank("task_id", self.task_id)
        _require_non_blank("domain", self.domain)
        _require_non_blank("statement", self.statement)
        embed_model = _require_pinned_model("embed_model", self.embed_model)
        _require_non_blank("created_at", self.created_at)

        if not self.embedding:
            raise ValueError("embedding must not be empty")
        clean_emb: list[float] = []
        for idx, val in enumerate(self.embedding):
            clean_emb.append(_require_finite_float(f"embedding[{idx}]", val))

        quality = _require_finite_float("quality", self.quality)
        cost_usd = _require_finite_float("cost_usd", self.cost_usd)
        if cost_usd < 0.0:
            raise ValueError(f"cost_usd must be non-negative; got {cost_usd!r}")

        complexity_profile = _require_json_dict(
            "complexity_profile", self.complexity_profile
        )
        budget = _require_json_dict("budget", self.budget)
        config = _require_json_dict("config", self.config)

        object.__setattr__(self, "embed_model", embed_model)
        object.__setattr__(self, "embedding", clean_emb)
        object.__setattr__(self, "quality", quality)
        object.__setattr__(self, "cost_usd", cost_usd)
        object.__setattr__(self, "complexity_profile", complexity_profile)
        object.__setattr__(self, "budget", budget)
        object.__setattr__(self, "config", config)


@runtime_checkable
class MemoryStore(Protocol):
    """Protocol for Configuration Memory persistence (FR-21, FR-23)."""

    def add(self, entry: MemoryEntry) -> None:
        """Persist a new :class:`MemoryEntry`."""
        ...  # pragma: no cover

    def all(self) -> list[MemoryEntry]:
        """Return all stored memory entries."""
        ...  # pragma: no cover

    def clear(self) -> None:
        """Clear all stored entries (reset between ablation arms)."""
        ...  # pragma: no cover


# TODO: Add SqliteMemoryStore implementing MemoryStore against oasis.db once
#       db/ schema writers expose config_memory (with task_id column) persistence.


class InMemoryMemoryStore:
    """In-memory :class:`MemoryStore` preserving single-model and uniform vector length."""

    def __init__(self) -> None:
        self._entries: list[MemoryEntry] = []
        self._seen_ids: set[str] = set()
        self._expected_model: str | None = None
        self._expected_dim: int | None = None

    def add(self, entry: MemoryEntry) -> None:
        """Append *entry*, enforcing unique ``mem_id``, single ``embed_model``, and fixed dimension.

        Raises
        ------
        ValueError
            If ``mem_id`` already exists, or if ``entry.embed_model`` or
            ``len(entry.embedding)`` differs from entries already stored.
        """
        if entry.mem_id in self._seen_ids:
            raise ValueError(f"Duplicate mem_id in MemoryStore: {entry.mem_id!r}")

        if self._expected_model is None:
            self._expected_model = entry.embed_model
            self._expected_dim = len(entry.embedding)
        else:
            if entry.embed_model != self._expected_model:
                raise ValueError(
                    f"Cannot mix embed_model values in MemoryStore: "
                    f"existing={self._expected_model!r}, new={entry.embed_model!r}"
                )
            if len(entry.embedding) != self._expected_dim:
                raise ValueError(
                    f"Embedding dimension mismatch in MemoryStore: "
                    f"expected {self._expected_dim}, got {len(entry.embedding)}"
                )

        self._seen_ids.add(entry.mem_id)
        self._entries.append(entry)

    def all(self) -> list[MemoryEntry]:
        """Return a shallow copy of all stored entries in insertion order."""
        return list(self._entries)

    def clear(self) -> None:
        """Empty the store and reset model/dimension expectations."""
        self._entries.clear()
        self._seen_ids.clear()
        self._expected_model = None
        self._expected_dim = None
