"""Explainability and audit trail (FR-24).

Public API
----------
DecisionRecord
    Frozen dataclass mirroring the ``decision_log`` table.
DecisionSink
    Protocol for persistence backends.
InMemorySink
    In-memory sink for testing and development.
DecisionLog
    Run-scoped facade for recording decisions.
assert_all_justified
    Invariant helper asserting non-empty justifications.
VALID_COMPONENTS
    Frozenset of valid component names from DATABASE.md.
"""

from oasis.xai.decision_log import (
    VALID_COMPONENTS,
    DecisionLog,
    DecisionRecord,
    DecisionSink,
    InMemorySink,
    assert_all_justified,
)

__all__ = [
    "VALID_COMPONENTS",
    "DecisionLog",
    "DecisionRecord",
    "DecisionSink",
    "InMemorySink",
    "assert_all_justified",
]
