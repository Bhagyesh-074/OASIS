"""Unit tests for TCE decision log shim (FR-24)."""

from __future__ import annotations

import pytest

from oasis.tce._log import log_tce_decision
from oasis.xai.decision_log import DecisionLog, InMemorySink


def test_log_tce_decision_component_tce() -> None:
    """FR-24: log_tce_decision logs a decision with component='TCE'."""
    inputs = {
        "statement": "Analyze benchmark results",
        "subscores": {"subtask_count": 3, "skill_clusters": 2, "dep_density": 0.25},
        "mvts": 2,
    }
    justification = "MVTS=2 based on subtask count 3, skill clusters 2, dep density 0.25"

    sink = InMemorySink()
    record = log_tce_decision(
        decision="estimate_mvts",
        inputs=inputs,
        justification=justification,
        decision_log=DecisionLog("run_001", sink),
    )

    assert record.component == "TCE"
    assert record.decision == "estimate_mvts"
    assert record.inputs == inputs
    assert record.justification == justification
    assert record.run_id == "run_001"

    # Verify present in injected log
    all_records = sink.records
    assert len(all_records) == 1
    assert all_records[0].decision_id == record.decision_id
    assert all_records[0].component == "TCE"


def test_log_tce_decision_empty_justification_rejected() -> None:
    """FR-24: Empty or whitespace justification is rejected."""
    with pytest.raises(ValueError, match="FR-24 violation: justification must not be blank"):
        log_tce_decision(
            decision="estimate_mvts",
            inputs={"statement": "Test"},
            decision_log=DecisionLog("run_001", InMemorySink()),
            justification="",
        )

    with pytest.raises(ValueError, match="FR-24 violation: justification must not be blank"):
        log_tce_decision(
            decision="estimate_mvts",
            inputs={"statement": "Test"},
            decision_log=DecisionLog("run_001", InMemorySink()),
            justification="   ",
        )
