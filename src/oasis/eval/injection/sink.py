"""Ground-truth persistence sinks for failure injection (FR-28, ADR-014).

Provides the protocol and an in-memory implementation for storing
InjectedFailure records independently from any supervisory decision log.
"""

from __future__ import annotations

from typing import Protocol

from oasis.eval.injection.taxonomy import InjectedFailure


class InjectionSink(Protocol):
    """Protocol for recording ground-truth injected failures."""

    def write(self, record: InjectedFailure) -> None:
        """Write an injected failure record to persistent or in-memory sink."""
        ...


class InMemoryInjectionSink:
    """Thread-safe, append-only in-memory sink for injected failures."""

    def __init__(self) -> None:
        self._records: list[InjectedFailure] = []

    def write(self, record: InjectedFailure) -> None:
        """Append an InjectedFailure record."""
        self._records.append(record)

    def get_records(self) -> list[InjectedFailure]:
        """Return a shallow copy of all recorded failures."""
        return list(self._records)

    def clear(self) -> None:
        """Clear all stored failure records."""
        self._records.clear()

    def __len__(self) -> int:
        return len(self._records)
