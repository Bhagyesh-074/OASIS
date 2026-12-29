"""FR-13 quantitative verifier cases, independent of model behavior."""

import json
from typing import Any

import pytest

from oasis.bench.population import frozen_manifest
from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.rtpm.l3_verifiers.numeric_consistency import (
    GSM8K_UNITS,
    VERSION,
    verify_numeric_consistency,
)


def verify(text: str, spec: dict[str, Any] | str, reference: str | None = None) -> dict[str, Any]:
    task = TaskRecord(
        task_id="example", domain="quant_analysis", split="eval", source="gsm8k",
        statement="Calculate the total.", verifier_type="numeric_consistency",
        verifier_spec=spec, reference_answer=reference,
    )
    output = AgentOutputRecord(
        output_id="output", run_id="run", agent_id="agent", step=1,
        content=text, content_sha="content", prompt_sha="prompt",
    )
    score = verify_numeric_consistency(task, output)
    assert score.output_id == output.output_id and score.layer == "l3_verifier"
    assert score.rubric_version == VERSION and score.cost_usd == 0
    details = score.details_json
    assert details is not None and details["version"] == VERSION and details["reason"]
    assert details["valid"] == (score.composite is not None)
    assert score.composite == {"correct": 1.0, "wrong": 0.0}.get(details["outcome"])
    json.dumps(details, allow_nan=False)
    return details


def test_frozen_units_cover_every_quantitative_identity() -> None:
    tasks = [row for row in frozen_manifest().tasks if row.domain == "quant_analysis"]
    assert len(tasks) == 20
    assert {row.task_id for row in tasks} == set(GSM8K_UNITS)


@pytest.mark.parametrize(("answer", "expected", "unit"), [
    ("Final answer: $1,250.50", 1250.5, "usd"),
    ("The answer is 35%.", 35, "percent"),
    ("#### 12 inches", 12, "inches"),
    ("Answer: -3/4", -0.75, None),
    (r"\boxed{.5}", 0.5, None),
    ("2 hours", 2, "hours"),
    ("3 people × 5 = 15 people. Answer: 15 people", 15, "people"),
    ("220(.40)=88. Answer: 88", 88, None),
    ("$20/vaccine * 3 vaccines = $60. Answer: $60", 60, "usd"),
    ("2", 2, "hours"),
    ("Work: 4 × 3 = 12.\nAnswer: 12", 12, None),
    ("7 / 2 = 3.5", 3.5, None),
    ("#### -3.5", -3.5, None),
])
def test_explicit_and_implicit_units(answer: str, expected: float, unit: str | None) -> None:
    result = verify(answer, {"expected_value": expected, "tolerance": 0, "unit": unit})
    assert result["outcome"] == "correct"
    assert result["matches_expected"] is True
    assert result["expected_unit"] == unit


@pytest.mark.parametrize(("answer", "outcome"), [
    ("", "malformed"), ("NaN", "malformed"), ("1,2,3", "malformed"), ("1/0", "malformed"),
    ("1.1.2", "malformed"), ("4 � 2 = 2", "unsupported"), ("Answer: 2 or 3", "ambiguous"), ("2\n3", "ambiguous"),
    ("Answer: 2\n#### 3", "ambiguous"), ("2, 3", "ambiguous"),
    ("2 kg", "unsupported"), ("2 minutes", "unsupported"), ("2^3", "unsupported"),
    ("3**2 = 9", "unsupported"), ("2 + 3 = 5\nAnswer: 2 hours", "wrong"),
    ("1/0 = 2", "malformed"), ("unknown", "abstained"), ("Insufficient information.", "abstained"),
    ("I don't know", "abstained"), ("2" * 8193, "unsupported"),
    ("__import__('os').system('x') = 2", "unsupported"),
])
def test_unscorable_answers_are_not_negative_grades(answer: str, outcome: str) -> None:
    result = verify(answer, {"expected_value": 2, "tolerance": 0, "unit": "hours"})
    assert result["outcome"] == outcome


@pytest.mark.parametrize(("answer", "outcome"), [
    ("2.0001", "correct"), ("1.9999", "correct"), ("2.00010001", "wrong"), ("1.999899", "wrong"),
])
def test_exact_absolute_tolerance_boundary(answer: str, outcome: str) -> None:
    result = verify(answer, '{"expected_value":2,"tolerance":0.0001}', "First calculate the total.\n#### 2")
    assert result["outcome"] == outcome
    assert result["tolerance"] == "1/10000"
    assert result["arithmetic_consistent"] is None


@pytest.mark.parametrize(("text", "agreement", "consistent", "final_matches", "outcome"), [
    ("2 + 2 = 4. Answer: 4", True, True, True, "correct"),
    ("2 + 2 = 5. Answer: 5", False, False, True, "wrong"),
    ("2 + 2 = 5. Answer: 4", True, False, False, "wrong"),
    ("2 + 3 = 5. Answer: 5", False, True, True, "wrong"),
    ("2 + 3 = 5. Answer: 4", True, True, False, "wrong"),
    ("3 + 1 = 5. 2 + 2 = 4. Answer: 4", True, False, True, "wrong"),
    ("(1 + 1) * 4 / 2 = 4", True, True, True, "correct"),
    ("<<2+2=4>>4\n#### 4", True, True, True, "correct"),
])
def test_reasoning_and_target_are_independent(
    text: str, agreement: bool, consistent: bool, final_matches: bool, outcome: str,
) -> None:
    details = verify(text, {"expected_value": 4, "tolerance": 0})
    assert details["outcome"] == outcome
    assert details["matches_expected"] is agreement
    assert details["arithmetic_consistent"] is consistent
    assert details["final_matches_calculation"] is final_matches
    assert details["equations"][-1]["computed"] in {"4", "5"}


@pytest.mark.parametrize("spec", [
    {}, {"expected_value": 2}, {"expected_value": True, "tolerance": 0},
    {"expected_value": 2, "tolerance": -1}, {"expected_value": float("inf"), "tolerance": 0},
    {"expected_value": 2, "tolerance": 0, "unit": "unrecognized"}, "{}", "invalid",
    '{"expected_value":3,"expected_value":2,"tolerance":0}',
])
def test_bad_reference_is_distinct_from_an_incorrect_answer(spec: dict[str, Any] | str) -> None:
    assert verify("2", spec)["outcome"] == "invalid_reference"
    assert verify("2", {"expected_value": 2, "tolerance": 0}, "#### 3")["outcome"] == "invalid_reference"
