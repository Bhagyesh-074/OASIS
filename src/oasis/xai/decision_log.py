"""Decision-log writer — every automated decision, never-empty justification (FR-24).

FR-24: Every automated decision — sizing, reduction, escalation, flag, swap,
denial, halt — shall write a decision-log record with component, decision,
inputs, and a human-readable justification string.

Schema matching docs/DATABASE.md::

    decision_log(
        decision_id   TEXT PRIMARY KEY,
        run_id        TEXT REFERENCES run(run_id) ON DELETE CASCADE,
        component     TEXT NOT NULL CHECK (component IN
                        ('CM','TCE','RBE','ASL','RTPM','RE')),
        decision      TEXT NOT NULL,
        inputs_json   TEXT NOT NULL,
        justification TEXT NOT NULL,  -- FR-24: never NULL, never empty
        created_at    TEXT NOT NULL
    )

Persistence is delegated to a :class:`DecisionSink` protocol so that the
runner can use ``oasis.db.sinks.SQLiteDecisionSink`` and tests can use an in-memory sink.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Lock
from typing import Any, Protocol, runtime_checkable

# Valid components per DATABASE.md CHECK constraint.
# 'ASL' is included verbatim from the schema; its expansion is not
# documented and we do not guess.
VALID_COMPONENTS: frozenset[str] = frozenset(
    {"CM", "TCE", "RBE", "ASL", "RTPM", "RE"}
)


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DecisionRecord:
    """A single decision-log entry mirroring the ``decision_log`` table (FR-24).

    Attributes
    ----------
    decision_id : str
        Unique identifier for this record.
    run_id : str
        Run identifier linking to the ``run`` table.
    component : str
        Component that made the decision.  Must be one of
        ``CM``, ``TCE``, ``RBE``, ``ASL``, ``RTPM``, ``RE``.
    decision : str
        Free-form decision name (e.g. ``reduce_merge``, ``escalate_l2``).
    inputs : dict[str, Any]
        Context / inputs dictionary.  Must be JSON-serialisable.
    justification : str
        Human-readable explanation.  Must never be empty or whitespace-only.
    created_at : str
        ISO-8601 timestamp of when the decision was recorded.
    """

    decision_id: str
    run_id: str
    component: str
    decision: str
    inputs: dict[str, Any] = field(default_factory=dict)
    justification: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(),
    )

    @property
    def inputs_json(self) -> str:
        """Serialize *inputs* to JSON matching the SQLite ``inputs_json`` column."""
        return json.dumps(self.inputs, sort_keys=True)


# ---------------------------------------------------------------------------
# Sink protocol + in-memory implementation
# ---------------------------------------------------------------------------
@runtime_checkable
class DecisionSink(Protocol):
    """Protocol for persisting decision-log records (FR-24).

    Implementations must accept a :class:`DecisionRecord` and persist it
    durably or buffer it for later flush.
    """

    def write(self, record: DecisionRecord) -> None:
        """Persist a single decision record."""
        ...  # pragma: no cover


class InMemorySink:
    """In-memory decision sink for testing and development.

    Stores records in an ordered list.  Not durable across process restarts.
    """

    def __init__(self) -> None:
        self._records: list[DecisionRecord] = []

    def write(self, record: DecisionRecord) -> None:
        """Append *record* to the in-memory buffer.

        Parameters
        ----------
        record : DecisionRecord
            Validated decision record.
        """
        self._records.append(deepcopy(record))

    @property
    def records(self) -> list[DecisionRecord]:
        """Return independent snapshots of all buffered records."""
        return deepcopy(self._records)

    def clear(self) -> None:
        """Clear the in-memory buffer."""
        self._records.clear()



# ---------------------------------------------------------------------------
# DecisionLog facade
# ---------------------------------------------------------------------------
class DecisionLog:
    """Run-scoped facade for recording automated decisions (FR-24).

    Parameters
    ----------
    run_id : str
        Run identifier for every record written through this instance.
    sink : DecisionSink
        Persistence backend.
    clock : Callable[[], str] | None
        Zero-argument callable returning an ISO-8601 timestamp string.
        Defaults to ``datetime.now(UTC).isoformat``.
    id_factory : Callable[[], str] | None
        Zero-argument callable returning a unique ``decision_id`` string.
        Defaults to ``lambda: str(uuid.uuid4())``.
    """

    def __init__(
        self,
        run_id: str,
        sink: DecisionSink,
        clock: Callable[[], str] | None = None,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("DecisionLog requires a non-blank run ID")
        self._lock = Lock()
        self._run_id = run_id
        self._sink = sink
        self._clock: Callable[[], str] = clock or (
            lambda: datetime.now(UTC).isoformat()
        )
        self._id_factory: Callable[[], str] = id_factory or (
            lambda: str(uuid.uuid4())
        )
        self._sealed = False

    @property
    def run_id(self) -> str:
        return self._run_id

    def require_run(self, run_id: str | None) -> str:
        """Use the log identity and reject conflicting explicit identifiers."""
        if run_id is not None and run_id != self.run_id:
            raise ValueError("Run ID does not match the decision log")
        return self.run_id

    def require_open(self) -> None:
        if self._sealed:
            raise RuntimeError("Decision log is sealed; no further records may be written")

    def record(
        self,
        component: str,
        decision: str,
        inputs: dict[str, Any],
        justification: str,
    ) -> DecisionRecord:
        """Record an automated decision (FR-24).

        Validates all arguments *before* writing.  On any validation failure
        the sink is not touched, so a rejected call never creates a partial
        record.

        Parameters
        ----------
        component : str
            Component name — must be one of the DATABASE.md CHECK values.
        decision : str
            Free-form decision name.  Must not be blank.
        inputs : dict[str, Any]
            Context / inputs dictionary.  Must be JSON-serialisable.
        justification : str
            Human-readable explanation.  Must not be blank or whitespace-only.

        Returns
        -------
        DecisionRecord
            The validated record written to the sink.

        Raises
        ------
        RuntimeError
            If the log has been sealed via :meth:`seal`.
        ValueError
            If *component* is unknown, *decision* is blank, or
            *justification* is blank / whitespace-only.
        TypeError
            If *inputs* cannot be serialised to JSON.
        """
        self.require_open()

        # --- validate component ---
        if component not in VALID_COMPONENTS:
            raise ValueError(
                f"Unknown component {component!r}; "
                f"must be one of {sorted(VALID_COMPONENTS)}"
            )

        # --- validate decision name (free string, but never blank) ---
        if not isinstance(decision, str) or not decision.strip():
            raise ValueError("Decision name must not be blank")

        # --- validate justification (FR-24: never NULL, never empty) ---
        if not isinstance(justification, str) or not justification.strip():
            raise ValueError(
                "FR-24 violation: justification must not be blank "
                "or whitespace-only"
            )

        # --- validate inputs are JSON-serialisable ---
        # allow_nan=False rejects float('inf') / float('nan') which are not
        # valid JSON per RFC 8259, even though Python's encoder accepts them
        # by default.
        try:
            snapshot = json.loads(json.dumps(inputs, allow_nan=False))
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(
                f"Inputs must be JSON-serialisable: {exc}"
            ) from exc

        if not isinstance(snapshot, dict):
            raise TypeError("Decision inputs must be a JSON object")
        with self._lock:
            self.require_open()
            rec = DecisionRecord(
                decision_id=self._id_factory(),
                run_id=self._run_id,
                component=component,
                decision=decision,
                inputs=snapshot,
                justification=justification,
                created_at=self._clock(),
            )
            self._sink.write(rec)
        # A buffering sink may retain rec until a later flush. The caller
        # must never share its nested containers, even after sealing.
        return deepcopy(rec)

    def seal(self) -> None:
        """Seal the log at run completion.

        After sealing, any call to :meth:`record` raises ``RuntimeError``.
        Sealing is idempotent — calling ``seal()`` on an already-sealed log
        is a no-op.
        """
        with self._lock:
            self._sealed = True

    @property
    def sealed(self) -> bool:
        """Whether the log has been sealed."""
        return self._sealed


# ---------------------------------------------------------------------------
# FR-24 invariant helper
# ---------------------------------------------------------------------------
def assert_all_justified(records: Sequence[DecisionRecord]) -> None:
    """Assert that every record carries a non-empty justification (FR-24).

    Intended for use in the invariant test suite
    (``tests/invariant/…/test_decision_log_completeness.py``).

    Parameters
    ----------
    records : Sequence[DecisionRecord]
        Decision records to validate.

    Raises
    ------
    AssertionError
        If any record has an empty or whitespace-only justification.
    """
    for rec in records:
        if not rec.justification or not rec.justification.strip():
            raise AssertionError(
                f"FR-24 violation: decision {rec.decision_id!r} "
                f"(component={rec.component!r}, decision={rec.decision!r}) "
                f"has empty justification"
            )
