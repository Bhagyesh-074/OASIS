"""Six-type failure taxonomy at subtle/moderate/gross severity (FR-28, ADR-014).

Defines the failure taxonomy enum, severity scale, and the InjectedFailure
record structure corresponding to the SQLite injected_failure schema in
docs/DATABASE.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FailureType(str, Enum):
    """Six-type failure taxonomy matching SQLite CHECK constraint in docs/DATABASE.md."""

    NUMERIC_PERTURB = "numeric_perturb"
    FABRICATED_CITATION = "fabricated_citation"
    SILENT_TRUNCATION = "silent_truncation"
    SUBTASK_SUBSTITUTION = "subtask_substitution"
    TOPICAL_DRIFT = "topical_drift"
    CONFIDENT_CONTRADICTION = "confident_contradiction"


class Severity(str, Enum):
    """Three-level failure severity matching SQLite CHECK constraint in docs/DATABASE.md."""

    SUBTLE = "subtle"
    MODERATE = "moderate"
    GROSS = "gross"


@dataclass(frozen=True)
class InjectedFailure:
    """Record of an injected failure event.

    Mirrors the columns of the `injected_failure` table in docs/DATABASE.md
    while retaining in-memory execution fields for provenance, auditability,
    and subtlety verification.

    Parameters
    ----------
    inj_id:
        Deterministic primary key ("inj_" + sha256([run_id, scope_key, agent_id, step])[:16]).
    run_id:
        Identifier of the active run.
    output_id:
        Optional identifier of the agent output being corrupted.
    agent_id:
        Identifier of the agent whose output is being corrupted.
    step:
        Execution step count within the run.
    failure_type:
        Failure type from the six-type taxonomy.
    severity:
        Severity level (subtle, moderate, gross).
    detected:
        Whether any supervisory layer detected this injection (defaults to False).
    detected_at_step:
        Step index at which detection occurred, if any.
    detected_by_layer:
        Name of the first supervisory layer that flagged/detected the failure, if any.
    scope_key:
        IN-MEMORY ONLY (not in DB schema). Task/seed scope key shared across arms.
    original_sha256:
        IN-MEMORY ONLY (not in DB schema). SHA-256 hex digest of original text.
    corrupted_sha256:
        IN-MEMORY ONLY (not in DB schema). SHA-256 hex digest of corrupted text.
    mutation_detail:
        IN-MEMORY ONLY (not in DB schema). Metadata about mutation spans/values.
    token_overlap:
        IN-MEMORY ONLY (not in DB schema). SequenceMatcher ratio of whitespace tokens.
    """

    # --- Database Schema Columns (docs/DATABASE.md) ---
    inj_id: str
    run_id: str
    agent_id: str
    step: int
    failure_type: FailureType
    severity: Severity
    output_id: str | None = None
    detected: bool = False
    detected_at_step: int | None = None
    detected_by_layer: str | None = None

    # Mutation provenance persisted by the SQLite injection sink.
    scope_key: str = ""
    original_sha256: str = ""
    corrupted_sha256: str = ""
    mutation_detail: dict[str, Any] = field(default_factory=dict)
    token_overlap: float = 1.0
