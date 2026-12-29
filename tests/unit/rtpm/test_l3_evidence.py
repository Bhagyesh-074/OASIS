"""Typed L3 scoring contract, including non-gradable evidence."""

from dataclasses import replace

import pytest

from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.rtpm.escalation import EscalationDecision
from oasis.rtpm.l3_verifiers.evidence import (
    UnavailableEvidence,
    prepare_l3,
    validate_l3,
)
from oasis.rtpm.l3_verifiers.numeric_consistency import verify_numeric_consistency
from oasis.rtpm.scores import ScoreRecord
from oasis.rtpm.scoring import monitor_composite


def numeric() -> tuple[TaskRecord, ScoreRecord]:
    task = TaskRecord(
        task_id="quant", domain="quant_analysis", source="gsm8k", split="eval",
        statement="What is two plus two?", reference_answer="#### 4", verifier_type="numeric_consistency",
        verifier_spec={"expected_value": 4, "tolerance": 0},
    )
    output = AgentOutputRecord(
        output_id="o", run_id="r", agent_id="a", step=1, content="2+2=4",
        content_sha="content", prompt_sha="prompt",
    )
    return task, verify_numeric_consistency(task, output)


@pytest.mark.parametrize("change", [
    {"task_id": "different"}, {"verifier": "pytest"}, {"version": "unknown"},
    {"applicable": False}, {"valid": False}, {"reason": " "}, {"outcome": "wrong"},
    {"expected_value": "3"}, {"absolute_error": "1"}, {"matches_expected": False},
    {"arithmetic_consistent": False}, {"final_matches_calculation": False},
    {"equations": [{"expression": "2+2", "claimed": "4", "computed": "3", "consistent": True}]},
])
def test_typed_evidence_cannot_contradict_the_record(change: dict) -> None:
    task, row = numeric()
    assert row.details_json is not None
    bad = replace(row, details_json={**row.details_json, **change})
    with pytest.raises(ValueError):
        prepare_l3(bad, task, "o")


@pytest.mark.parametrize("change", [
    {"output_id": "other"}, {"composite": 0.0}, {"composite": 1.1}, {"composite": None},
    {"rubric_version": "unknown"}, {"details_json": None}, {"factuality": 1.0},
])
def test_identity_and_grade_checked_before_storage(change: dict) -> None:
    task, row = numeric()
    with pytest.raises(ValueError):
        prepare_l3(replace(row, **change), task, "o")


def test_composite_requires_complete_consistent_evidence() -> None:
    task, row = numeric()
    decision = EscalationDecision(False, "none", 0.8, 0.5, 0.1, 0.5)
    l1 = ScoreRecord("s1", "o", "l1_embed", relevance=0.8, composite=0.8)
    assert monitor_composite([l1, row], escalation=decision, policy="mean", task=task) == pytest.approx(0.9)
    assert monitor_composite([l1, row], escalation=decision, policy="min", task=task) == 0.8
    unavailable = UnavailableEvidence(
        task_id=task.task_id, verifier="numeric_consistency", reason="Missing implementation",
    ).record("o")
    assert validate_l3(unavailable, task).grade is None
    for rows in (
        [l1], [l1, unavailable], [l1, replace(row, composite=0)], [l1, replace(row, output_id="other")],
        [l1, replace(row, details_json=None)], [replace(l1, composite=0.1), row], [l1, row, row],
    ):
        with pytest.raises(ValueError):
            monitor_composite(rows, escalation=decision, policy="mean", task=task)
    with pytest.raises(ValueError, match="unexpected"):
        monitor_composite([l1, row], escalation=decision, policy="mean", task=task.model_copy(
            update={"verifier_type": None},
        ))
