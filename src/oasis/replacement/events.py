"""Replacement event schema mirroring replacement_event in DATABASE.md (FR-16, FR-17)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Literal, Protocol, runtime_checkable

Outcome = Literal[
    "executed", "pending", "cancelled", "denied_budget", "denied_cap", "denied_exhausted", "unsupported_adapter",
]
SwapMode = Literal["immediate", "boundary"]

VALID_OUTCOMES: frozenset[str] = frozenset(
    {"executed", "pending", "cancelled", "denied_budget", "denied_cap", "denied_exhausted", "unsupported_adapter"}
)
VALID_SWAP_MODES: frozenset[str] = frozenset({"immediate", "boundary"})

# NOTE (ADR-007): Interference denials MUST be counted from
# ReplacementEvent.outcome ('denied_budget', 'denied_cap', 'denied_exhausted', 'unsupported_adapter'),
# NEVER by counting DecisionLog decision names across RBE and RE.


def _check_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite; got {num!r}")
    return num


def _check_optional_finite_float(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    return _check_finite_float(name, value)


@dataclass(frozen=True)
class ReplacementEvent:
    """Immutable record mirroring ``replacement_event`` in ``docs/DATABASE.md``.

    Parameters
    ----------
    event_id:
        Unique event identifier.
    run_id:
        Identifier of the owning run.
    step:
        Execution step at which the flag was handled (must be >= 0).
    out_agent_id:
        Identifier of the failing agent targeted for replacement.
    in_agent_id:
        Identifier of the replacement agent, or ``None`` on denial/unsupported.
    outcome:
        One of ``pending``, ``executed``, ``cancelled``, ``denied_budget``, ``denied_cap``, ``denied_exhausted``, ``unsupported_adapter``.
    trigger_dimension:
        Breached score dimension that triggered the flag (FR-16).
    trigger_value:
        Rolling-window mean composite score that triggered the flag.
    threshold:
        Configured flag threshold breached.
    window_size:
        Rolling-window length across which ``trigger_value`` was measured.
    handoff_tokens:
        Estimated token count passed to RBE handoff budget negotiation (or ``None``).
    handoff_cost_usd:
        Estimated USD cost passed to RBE handoff budget negotiation (or ``None``).
    quality_before:
        Windowed mean quality prior to swap (equal to ``trigger_value`` for H4).
    quality_after:
        Windowed mean quality after replacement once ``window_size`` post-swap
        outputs exist, initially ``None``.
    justification:
        Non-empty human-readable explanation of the outcome (FR-24).
    template_id:
        Selected substitute template ID from ``config/templates.yaml`` when
        selection occurred (FR-16), or ``None`` when the cap or template history prevents selection.
    swap_mode:
        ``"immediate"`` or ``"boundary"`` for an applied swap. Pending swaps use
        boundary mode, including requests cancelled at teardown. Denials use None.
    created_at:
        ISO-8601 UTC timestamp of event creation.
    """

    event_id: str
    run_id: str
    step: int
    out_agent_id: str
    in_agent_id: str | None
    outcome: str
    trigger_dimension: str
    trigger_value: float
    threshold: float
    window_size: int
    handoff_tokens: int | None
    handoff_cost_usd: float | None
    quality_before: float | None
    justification: str
    quality_after: float | None = None
    template_id: str | None = None
    swap_mode: SwapMode | None = None
    output_id: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("event_id must not be blank")
        if not isinstance(self.run_id, str):
            raise TypeError(f"run_id must be a str, got {type(self.run_id).__name__}")
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 0:
            raise ValueError(f"step must be an int >= 0; got {self.step!r}")
        if not isinstance(self.out_agent_id, str) or not self.out_agent_id.strip():
            raise ValueError("out_agent_id must not be blank")
        if self.outcome not in VALID_OUTCOMES:
            raise ValueError(
                f"Unknown outcome {self.outcome!r}; "
                f"must be one of {sorted(VALID_OUTCOMES)}"
            )
        if not isinstance(self.trigger_dimension, str) or not self.trigger_dimension.strip():
            raise ValueError("trigger_dimension must not be blank")
        if (
            isinstance(self.window_size, bool)
            or not isinstance(self.window_size, int)
            or self.window_size < 1
        ):
            raise ValueError(f"window_size must be an int >= 1; got {self.window_size!r}")
        if not isinstance(self.justification, str) or not self.justification.strip():
            raise ValueError("justification must not be blank")
        if not isinstance(self.created_at, str) or not self.created_at.strip():
            raise ValueError("created_at must not be blank")

        if self.outcome == "cancelled":
            if self.swap_mode != "boundary" or self.in_agent_id is not None:
                raise ValueError("Cancelled requests require boundary mode and no active successor")
        elif self.outcome in ("executed", "pending"):
            if self.outcome == "pending" and self.swap_mode != "boundary":
                raise ValueError("Pending swaps require boundary mode")
            if not isinstance(self.in_agent_id, str) or not self.in_agent_id.strip():
                raise ValueError("pending or executed outcome requires non-blank in_agent_id")
            if self.swap_mode not in VALID_SWAP_MODES:
                raise ValueError(
                    f"pending or executed outcome requires swap_mode in {sorted(VALID_SWAP_MODES)}; "
                    f"got {self.swap_mode!r}"
                )
        else:
            if self.swap_mode is not None:
                raise ValueError(
                    f"denied outcome {self.outcome!r} must have swap_mode=None; "
                    f"got {self.swap_mode!r}"
                )

        if self.handoff_tokens is not None and (
            isinstance(self.handoff_tokens, bool)
            or not isinstance(self.handoff_tokens, int)
            or self.handoff_tokens < 0
        ):
            raise ValueError(
                f"handoff_tokens must be a non-negative int or None; got {self.handoff_tokens!r}"
            )

        trigger_value = _check_finite_float("trigger_value", self.trigger_value)
        threshold = _check_finite_float("threshold", self.threshold)
        handoff_cost_usd = _check_optional_finite_float(
            "handoff_cost_usd", self.handoff_cost_usd
        )
        if handoff_cost_usd is not None and handoff_cost_usd < 0.0:
            raise ValueError(
                f"handoff_cost_usd must be non-negative; got {handoff_cost_usd!r}"
            )
        quality_before = _check_optional_finite_float(
            "quality_before", self.quality_before
        )
        quality_after = _check_optional_finite_float(
            "quality_after", self.quality_after
        )

        object.__setattr__(self, "trigger_value", trigger_value)
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "handoff_cost_usd", handoff_cost_usd)
        object.__setattr__(self, "quality_before", quality_before)
        object.__setattr__(self, "quality_after", quality_after)


@runtime_checkable
class ReplacementEventSink(Protocol):
    """Protocol for persisting and finalizing :class:`ReplacementEvent` rows."""

    def write(self, event: ReplacementEvent) -> None:
        """Persist a new replacement event."""
        ...  # pragma: no cover

    def confirm(self, event_id: str) -> None:
        """Mark a pending boundary swap as executed."""
        ...

    def cancel(self, event_id: str) -> None:
        """Expire an unapplied boundary request."""
        ...

    def set_quality_after(self, event_id: str, value: float) -> None:
        """Populate ``quality_after`` for a previously written event (H4)."""
        ...  # pragma: no cover


class InMemoryReplacementEventSink:
    """In-memory :class:`ReplacementEventSink` for unit and integration testing."""

    def __init__(self) -> None:
        self._events: list[ReplacementEvent] = []
        self._index_by_id: dict[str, int] = {}

    def write(self, event: ReplacementEvent) -> None:
        """Append *event*, rejecting duplicate ``event_id`` values."""
        if event.event_id in self._index_by_id:
            raise ValueError(f"Duplicate replacement event_id: {event.event_id!r}")
        self._index_by_id[event.event_id] = len(self._events)
        self._events.append(event)

    def confirm(self, event_id: str) -> None:
        event = self.get(event_id)
        if event.outcome != "pending":
            raise ValueError("Expected a pending replacement")
        self._events[self._index_by_id[event_id]] = replace(event, outcome="executed")

    def cancel(self, event_id: str) -> None:
        event = self.get(event_id)
        if event.outcome != "pending":
            raise ValueError("Expected a pending replacement")
        self._events[self._index_by_id[event_id]] = replace(
            event, outcome="cancelled", in_agent_id=None,
            justification="The run ended before the queued replacement was confirmed.",
        )

    def set_quality_after(self, event_id: str, value: float) -> None:
        """Set ``quality_after`` on the stored event identified by *event_id*."""
        checked = _check_finite_float("quality_after", value)
        idx = self._index_by_id.get(event_id)
        if idx is None:
            raise KeyError(f"Unknown replacement event_id: {event_id!r}")
        if self._events[idx].outcome != "executed" or self._events[idx].quality_after is not None:
            raise ValueError("Expected an applied swap without a follow-up score")
        updated = replace(self._events[idx], quality_after=checked)
        self._events[idx] = updated

    def get(self, event_id: str) -> ReplacementEvent:
        """Return the stored event for *event_id*."""
        idx = self._index_by_id.get(event_id)
        if idx is None:
            raise KeyError(f"Unknown replacement event_id: {event_id!r}")
        return self._events[idx]

    @property
    def events(self) -> list[ReplacementEvent]:
        """Return a shallow copy of all stored replacement events."""
        return list(self._events)

    def clear(self) -> None:
        """Clear all buffered events."""
        self._events.clear()
        self._index_by_id.clear()
