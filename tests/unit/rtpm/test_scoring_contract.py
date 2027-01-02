"""Missing measurements and invalid responses under the offline scoring contract."""

import random
from dataclasses import replace

import pytest

from oasis.eval.fixture_quality import reference_quality
from oasis.rtpm.config import load_rtpm_config
from oasis.rtpm.escalation import should_escalate
from oasis.rtpm.l2_judge import JudgeGrades, parse_judgment
from oasis.rtpm.rubric_r3 import Grades, parse_research_judgment
from oasis.rtpm.scores import ScoreRecord
from oasis.rtpm.scoring import monitor_composite
from oasis.xai.decision_log import DecisionLog, InMemorySink

VALID = '{"factuality":0,"adherence":0.5,"completeness":1}'


@pytest.mark.parametrize("grade", [
    "null", "false", "true", '"0.5"', "NaN", "Infinity", "-Infinity", "-0.1", "1.1",
    "0.15", "0.50000000000000001", "1e-999", "[]", "{}",
])
def test_invalid_grades_are_rejected(grade: str) -> None:
    with pytest.raises(ValueError, match="factuality"):
        parse_judgment(VALID.replace(":0,", f":{grade},"))


@pytest.mark.parametrize("response", [
    None, "", " ", "null", "[]", "{}", "bad json", VALID + " text", VALID[:-1],
    '{"factuality":1,"adherence":0.5}', VALID.replace("{", '{"factuality":0,'),
    VALID.replace("{", '{"extra":0,'),
])
def test_missing_or_malformed_judgments_fail(response: str | None) -> None:
    with pytest.raises(ValueError):
        parse_judgment(response)


def test_distinct_grades_and_zero_are_valid_measurements() -> None:
    grades = parse_judgment(VALID)
    assert grades == JudgeGrades(0, 0.5, 1)
    assert grades.composite == 0.5
    assert parse_judgment(VALID.replace("0.5", "0").replace(":1", ":0")).composite == 0
    with pytest.raises(ValueError):
        JudgeGrades(0, 0.15, 1)


def test_monitor_requires_matching_complete_rows() -> None:
    cfg = load_rtpm_config()
    log = DecisionLog("run", InMemorySink())
    decision = should_escalate(0.2, cfg, random.Random(1), log)
    l1 = ScoreRecord("s1", "o", "l1_embed", relevance=0.2, composite=0.2)
    l2 = parse_judgment(VALID).record(score_id="s2", output_id="o", model="gpt-4o-2024-11-20", cost_usd=0.01)
    assert monitor_composite([l2, l1], escalation=decision, policy="mean") == pytest.approx(0.35)
    assert monitor_composite([l1, l2], escalation=decision, policy="min") == 0.2
    for rows in (
        [], [l1], [l2], [l1, l1, l2], [l1, l2, ScoreRecord("s3", "o", "l3_verifier")],
        [replace(l1, relevance=None), l2], [replace(l1, relevance=0.3), l2],
        [l1, replace(l2, output_id="other")], [l1, replace(l2, rubric_version="r3")],
        [l1, replace(l2, factuality=None)], [l1, replace(l2, adherence=None)],
        [l1, replace(l2, completeness=None)], [l1, replace(l2, composite=None)],
        [l1, replace(l2, composite=0.9)],
    ):
        with pytest.raises(ValueError):
            monitor_composite(rows, escalation=decision, policy="mean")


def test_audited_output_requires_l2_even_above_floor() -> None:
    cfg = replace(load_rtpm_config(), audit_fraction=1.0)
    decision = should_escalate(0.9, cfg, random.Random(1), DecisionLog("run", InMemorySink()))
    assert decision.reason == "audit_sample"
    with pytest.raises(ValueError, match="layer"):
        monitor_composite([ScoreRecord("s", "o", "l1_embed", relevance=0.9)], escalation=decision, policy="mean")


@pytest.mark.parametrize("answer", [None, "", "   "])
def test_missing_final_answer_cannot_receive_quality(answer: str | None) -> None:
    with pytest.raises(ValueError, match="Missing final"):
        reference_quality(answer, reference="P1")
    with pytest.raises(ValueError, match="Missing reference"):
        reference_quality("P1", reference=" ")
    assert reference_quality(" p1  NOW ", reference="P1 now") == 1
    assert reference_quality("P1 later", reference="P1 now") == 0


def test_judge_parsers_accept_only_pure_json_code_fence() -> None:
    fenced_l2 = f"```json\n{VALID}\n```"
    assert parse_judgment(fenced_l2) == JudgeGrades(0, 0.5, 1)
    assert parse_judgment(f"```\n{VALID}\n```") == JudgeGrades(0, 0.5, 1)
    r3_json = '{"factuality":4,"adherence":3,"completeness":2}'
    assert parse_research_judgment(f"```json\n{r3_json}\n```") == Grades(
        factuality=4, adherence=3, completeness=2,
    )
    for bad in (
        f"Score:\n{fenced_l2}",
        f"{fenced_l2}\nDone.",
        "```json\n   \n```",
        '```json\n{"factuality":0.15,"adherence":0.5,"completeness":1}\n```',
        '```json\n{"factuality":0,"factuality":1,"adherence":0.5,"completeness":1}\n```',
        '```json\n{"factuality":0,"adherence":0.5}\n```',
    ):
        with pytest.raises(ValueError):
            parse_judgment(bad)
    with pytest.raises(ValueError):
        parse_research_judgment(f"Result:\n```json\n{r3_json}\n```")
