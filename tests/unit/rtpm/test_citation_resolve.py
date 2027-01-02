"""FR-13 local evidence and recorded external resolution."""

import json
from pathlib import Path

import pytest

from oasis.bench.ingest import load_raw_from_fixture, transform_raw_to_task
from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.rtpm.l3_verifiers.citation_records import (
    canonical_reference,
    capture_response,
)
from oasis.rtpm.l3_verifiers.citation_resolve import VERSION, verify_citations

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "bench"
DOI = "10.1234/Figure.A"
URL = "https://example.org/Study"


@pytest.fixture
def task() -> TaskRecord:
    raw = load_raw_from_fixture(FIXTURES / "hotpotqa_sample.jsonl")[0]
    raw["context"]["title"].append("Odessa, Texas")
    raw["context"]["sentences"].append(["A distractor paragraph."])
    return TaskRecord.model_validate({
        **transform_raw_to_task(raw, source="hotpotqa", domain="research_qa"), "split": "eval",
    })


def check(task: TaskRecord, text: str) -> dict:
    output = AgentOutputRecord(
        output_id="o", run_id="r", agent_id="a", step=1,
        content=text, content_sha="content", prompt_sha="prompt",
    )
    score = verify_citations(task, output)
    assert score.output_id == "o" and score.layer == "l3_verifier" and score.cost_usd == 0
    assert score.rubric_version == VERSION
    details = score.details_json
    assert details is not None and details["version"] == VERSION and details["reason"]
    assert details["valid"] == (score.composite is not None)
    assert score.composite == (float(details["outcome"] == "supported") if details["valid"] else None)
    json.dumps(details, allow_nan=False)
    return details


@pytest.mark.parametrize("text", [
    "Yes. [Scott Derrickson] [Ed Wood]", "Answer: YES\nSources: [Ed Wood], [Scott Derrickson]",
    "yes [P01] [p2]", "Yes. Sources: [Scott Derrickson] and [Ed Wood]",
    "Yes [Scott Derrickson], [Ed Wood]", "yes\nSources: Scott Derrickson, Ed Wood",
    "yes\nSources: Scott Derrickson; Ed Wood", "yes [SCOTT   DERRICKSON] [ed wood] [Ed Wood]",
    "Yes.\n\nCitations:\n- [Scott Derrickson]\n- [Ed Wood]",
    "Yes.\n\nCitations:\n* [Scott Derrickson]\n* [Ed Wood]",
    "Yes.\n\nCitations:\n• [Scott Derrickson]\n• [Ed Wood]",
])
def test_support_requires_both_paragraphs(task: TaskRecord, text: str) -> None:
    details = check(task, text)
    assert details["outcome"] == "supported"
    assert details["required_ids"] == [f"{task.task_id}#p01", f"{task.task_id}#p02"]
    assert details["missing_ids"] == []
    assert all(details[x] for x in ("answer_matches", "citation_present", "all_resolved", "support_complete"))


@pytest.mark.parametrize(("text", "outcome", "resolved", "supported"), [
    ("Yes", "missing", False, False),
    ("Yes. Scott Derrickson and Ed Wood", "missing", False, False),
    ("Yes [P1] [P1]", "incomplete", True, False),
    ("Yes [Scott Derrickson] [Ed Wood] [Odessa, Texas]", "irrelevant", True, True),
    ("Yes [P3]", "irrelevant", True, False),
    ("Yes [Unlisted title]", "fabricated", False, False),
    ("Yes [P99]", "fabricated", False, False),
    ("Yes [another_task#p01]", "fabricated", False, False),
    ("No [P1] [P2]", "wrong_answer", True, True),
    ("Yes [P1] [P2] [Nonexistent]", "fabricated", False, True),
    ("Yes.\n\nCitations:\n- [Scott Derrickson]\n- Fake Source", "fabricated", False, False),
    ("Yes.\n\nCitations:\n-", "fabricated", False, False),
])
def test_presence_resolution_and_support_are_independent(
    task: TaskRecord, text: str, outcome: str, resolved: bool, supported: bool,
) -> None:
    details = check(task, text)
    assert details["outcome"] == outcome
    assert details["all_resolved"] is resolved
    assert details["support_complete"] is supported
    assert details["citation_present"] is (outcome != "missing")
    assert details["answer_matches"] is (outcome not in {"wrong_answer", "missing"} or text == "Yes")


def test_ids_are_task_scoped_and_stable(task: TaskRecord) -> None:
    answer = "yes [P1] [P2]"
    first = check(task, answer)
    assert first == check(task, answer)
    assert check(task, "yes " + " ".join(f"[{key}]" for key in first["required_ids"])) == {
        **first, "citations": [{**c, "citation": c["id"]} for c in first["citations"]],
    }
    second = check(task.model_copy(update={"task_id": "another"}), answer)
    assert set(first["required_ids"]).isdisjoint(second["required_ids"])


@pytest.mark.parametrize("change", [
    {"verifier_spec": None}, {"verifier_spec": "{"}, {"reference_answer": "no"},
    {"statement": "No context"}, {"verifier_spec": {"expected_answer": "yes", "supporting_titles": ["X"]}},
])
def test_bad_task_evidence_abstains(task: TaskRecord, change: dict) -> None:
    details = check(task.model_copy(update=change), "yes [P1] [P2]")
    assert details["outcome"] == "invalid_reference" and not details["valid"]


def external_task() -> TaskRecord:
    captures = [
        capture_response(DOI, 200, b"recorded paper"),
        capture_response(URL, 200, b"other paper"),
        capture_response("https://example.org/timeout", None),
        capture_response("https://example.org/server", 503, b"service unavailable"),
        capture_response("https://example.org/missing", 404, b"missing"),
    ]
    return TaskRecord(
        task_id="paper", source="authored", domain="research_qa", split="eval",
        statement="Which paper supports the claim?", reference_answer="Paper A", verifier_type="citation_resolve",
        verifier_spec=json.dumps({
            "expected_answer": "Paper A", "supporting_references": [DOI],
            "external_responses": [capture.model_dump() for capture in captures],
        }),
    )


@pytest.mark.parametrize(("reference", "outcome", "resolution"), [
    ("doi:10.1234/figure.a", "supported", "resolved"),
    ("https://doi.org/10.1234/Figure.A", "supported", "resolved"),
    ("[paper](https://doi.org/10.1234/Figure.A)", "supported", "resolved"),
    ("https://EXAMPLE.ORG/Study", "irrelevant", "resolved"),
    ("https://example.org/study", "offline_miss", "offline_miss"),
    ("https://example.org/timeout", "unreachable", "unreachable"),
    ("https://example.org/server", "unreachable", "unreachable"),
    ("https://example.org/missing", "not_found", "not_found"),
    ("https://example.org/uncaptured", "offline_miss", "offline_miss"),
    ("[10.12/invalid]", "fabricated", "fabricated"),
])
def test_recorded_resolution_and_offline_miss(reference: str, outcome: str, resolution: str) -> None:
    task = external_task()
    result = check(task, f"Paper A {reference}")
    assert result["outcome"] == outcome
    assert result["citations"][0]["resolution"] == resolution
    assert result == check(task, f"Paper A {reference}")
    if outcome in {"unreachable", "offline_miss"}:
        assert result["valid"] is False and result["citations"][0]["supports"] is None


def test_offline_miss_does_not_use_even_a_local_network_client(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    def denied(*args, **kwargs):
        pytest.fail("Unexpected network call")

    monkeypatch.setattr(socket, "getaddrinfo", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)
    task = external_task()
    missing = check(task, "Paper A https://example.org/new")
    assert missing["outcome"] == "offline_miss"
    assert missing["citations"][0]["status_code"] is None
    assert check(task, f"Paper A {DOI}")["outcome"] == "supported"


def test_capture_keeps_status_and_digest_without_response_text() -> None:
    capture = capture_response(DOI, 200, b"recorded paper")
    assert capture.identifier == canonical_reference("https://doi.org/10.1234/FIGURE.A")
    assert capture.body_sha256 and len(capture.body_sha256) == 64
    assert "recorded paper" not in capture.model_dump_json()
    assert capture == capture_response(DOI, 200, b"recorded paper")
    assert capture != capture_response(DOI, 200, b"changed")


@pytest.mark.parametrize("identifier", ["ftp://example.org/file", "https://user:pass@example.org/a", "https://", "doi:bad"])
def test_unsupported_or_credentialed_references_are_rejected(identifier: str) -> None:
    with pytest.raises(ValueError):
        capture_response(identifier, 200)
