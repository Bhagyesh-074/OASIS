"""Per-output monitoring with the provisional judge rubric."""

from __future__ import annotations

from collections.abc import Sequence
from math import isclose
from typing import TYPE_CHECKING

from oasis.rtpm.config import composite
from oasis.rtpm.escalation import EscalationDecision
from oasis.rtpm.l2_judge import RUBRIC_VERSION, JudgeGrades
from oasis.rtpm.scores import ScoreRecord

if TYPE_CHECKING:
    from oasis.db.models import ScoreRecord as StoredScore


def monitor_composite(
    rows: Sequence[ScoreRecord | StoredScore], *, escalation: EscalationDecision, policy: str,
    verifier_required: bool = False,
) -> float:
    """Combine only the required layers of one output after storage."""
    layers = {row.layer: row for row in rows}
    expected = {"l1_embed", "l2_judge"} if escalation.escalate else {"l1_embed"}
    if verifier_required:
        expected.add("l3_verifier")
    if layers.keys() != expected or len(layers) != len(rows):
        raise ValueError("Missing, duplicate or unexpected score layer")
    l1 = layers["l1_embed"]
    relevance = l1.relevance
    if relevance is None or not 0 <= relevance <= 1 or relevance != escalation.l1_score:
        raise ValueError("Missing or inconsistent L1 relevance")
    scores = [relevance]
    if escalation.escalate:
        judge = layers["l2_judge"]
        if judge.output_id != l1.output_id or judge.rubric_version != RUBRIC_VERSION:
            raise ValueError("L2 output or rubric mismatch")
        if judge.factuality is None or judge.adherence is None or judge.completeness is None:
            raise ValueError("Missing L2 grade")
        grades = JudgeGrades(judge.factuality, judge.adherence, judge.completeness)
        if judge.composite is None or not isclose(judge.composite, grades.composite):
            raise ValueError("Missing or inconsistent L2 composite")
        scores.append(grades.composite)
    if verifier_required:
        verifier = layers["l3_verifier"]
        if verifier.output_id != l1.output_id or verifier.composite is None or not 0 <= verifier.composite <= 1:
            raise ValueError("Missing or invalid L3 result")
        scores.append(verifier.composite)
    return composite(scores, policy)
