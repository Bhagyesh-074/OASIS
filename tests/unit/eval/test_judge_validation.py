"""Offline protocol rehearsal. No study outputs or human ratings are generated."""

import json
from collections import Counter
from pathlib import Path

import pytest

from oasis.bench.population import frozen_manifest
from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.eval.judge_agreement import (
    agreement,
    evaluate,
    interpretation,
    reviewer_packet,
)
from oasis.eval.judge_validation import Candidate, LabelForm, draw_sample
from oasis.rtpm.rubric_r3 import (
    DOMAINS,
    RUBRIC_SHA256,
    Grades,
    Roles,
    Stimulus,
    load_rubric,
    parse_research_judgment,
    research_messages,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "bench"
DEV = Stimulus(domain="quant_analysis", task="What is half of 12?", reference="6", answer="5")


def grade(value: int) -> Grades:
    return Grades(factuality=value, adherence=value, completeness=value)


def test_roles_and_anchors_are_frozen() -> None:
    rubric = load_rubric()
    assert len(rubric.anchors) == 3 and all(len(v) == 5 for v in rubric.anchors.values())
    assert set(rubric.domain_guidance) == set(DOMAINS)
    assert len(set(rubric.roles.model_dump().values())) == 4
    with pytest.raises(ValueError, match="distinct"):
        Roles.model_validate({**rubric.roles.model_dump(), "human_a": rubric.roles.judge_owner})


@pytest.mark.parametrize(("total", "category"), [(0, 0), (4, 0), (5, 1), (8, 1), (9, 2), (12, 2)])
def test_exact_grade_band_boundaries(total: int, category: int) -> None:
    result = Grades(factuality=min(total, 4), adherence=min(max(total - 4, 0), 4), completeness=max(total - 8, 0))
    assert result.total == total and result.normalized == total / 12
    assert result.category == category


@pytest.mark.parametrize("text", [
    "", "null", "{}", "[]", '{"factuality":4,"adherence":3,"completeness":5}',
    '{"factuality":4,"adherence":3,"completeness":-1}', '{"factuality":4,"adherence":3,"completeness":true}',
    '{"factuality":4,"adherence":3,"completeness":0.5}', '{"factuality":4,"adherence":3,"completeness":"2"}',
    '{"factuality":4,"adherence":3,"completeness":2,"factuality":0}',
    '{"factuality":4,"adherence":3,"completeness":2,"extra":0}',
])
def test_r3_rejects_malformed_judgments(text: str) -> None:
    with pytest.raises(ValueError):
        parse_research_judgment(text)


def test_research_messages_share_the_same_stimulus_and_anchors() -> None:
    system, user = research_messages(DEV)
    assert json.loads(user["content"]) == DEV.model_dump()
    assert all(text in system["content"] for row in load_rubric().anchors.values() for text in row)
    assert parse_research_judgment('{"factuality":0,"adherence":4,"completeness":2}').category == 1


def test_versioned_blinded_form() -> None:
    form = LabelForm.model_validate_json((FIXTURES / "r3_label_form.json").read_bytes())
    assert form.form_version == "r3-blind-v1" and form.rubric_version == "r3"
    assert form.stimulus == DEV and form.grades is None
    with pytest.raises(ValueError):
        LabelForm.model_validate({**form.model_dump(), "judge_score": 1.0})


def test_candidate_factory_rejects_unapproved_material() -> None:
    task = TaskRecord(task_id="not-frozen", source="gsm8k", domain="quant_analysis", split="calibration",
                      statement="What is half of 12?", reference_answer="6")
    output = AgentOutputRecord(output_id="o", agent_id="a", run_id="r", step=1, content="6",
                               content_sha="c", prompt_sha="p")
    with pytest.raises(ValueError, match="approved population"):
        Candidate.from_output(task, output, grade(4), "pinned")
    with pytest.raises(ValueError, match="calibration"):
        Candidate.from_output(task.model_copy(update={"split": "eval"}), output, grade(4), "pinned")


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> list[Candidate]:
    """A synthetic private inventory with 12 examples in each of 15 strata."""
    manifest = frozen_manifest()
    selected = [next(t for t in manifest.tasks if t.domain == domain and t.split == "calibration")
                for domain in DOMAINS]
    synthetic = {entry.task_id: f"Development-free fixture for {entry.domain}" for entry in selected}
    # Bind the synthetic prompts only to the test inventory, never the approved benchmark file.
    from oasis.bench.manifest import compute_statement_sha256

    entries = [entry.model_copy(update={"statement_sha256": compute_statement_sha256(synthetic[entry.task_id])})
               for entry in selected]
    monkeypatch.setattr("oasis.eval.judge_validation.frozen_manifest",
                        lambda: manifest.model_copy(update={"tasks": entries}))
    return [
        Candidate(
            task_id=entry.task_id, output_id=f"private-{entry.domain}-{value}-{i}",
            stimulus=Stimulus(domain=entry.domain, task=synthetic[entry.task_id],
                              reference="Synthetic reference", answer=f"Candidate {value} number {i}"),
            judge=grade(value), judge_model="gpt-4o-2024-11-20", rubric_sha256=RUBRIC_SHA256,
        )
        for entry in entries for value in (0, 2, 4) for i in range(12)
    ]


def draw(pool: list[Candidate]):
    return draw_sample(pool, development_ids={"dev-001"}, development_stimuli=[DEV])


def test_sample_has_all_strata_and_blinded_packets(pool: list[Candidate]) -> None:
    sample = draw(pool)
    assert len(sample.crosswalk) == len(sample.packet_a) == len(sample.packet_b) == 150
    assert Counter((item.stimulus.domain, item.judge.band) for item in sample.crosswalk.values()) == {
        (domain, band): 10 for domain in DOMAINS for band in ("low", "middle", "high")
    }
    assert {c.output_id for c in sample.crosswalk.values()} == {
        c.output_id for c in draw(list(reversed(pool))).crosswalk.values()
    }
    for packet in (sample.packet_a, sample.packet_b):
        assert {form.case_id for form in packet} == sample.crosswalk.keys()
        for form in packet:
            data = form.model_dump()
            assert set(data) == {"case_id", "form_version", "rubric_version", "stimulus", "grades", "note"}
            assert data["grades"] is None and not data["note"]
            assert set(data["stimulus"]) == {"domain", "task", "reference", "answer"}
            assert "private-" not in form.model_dump_json()
            assert "gpt-4o" not in form.model_dump_json()


def test_sampling_fails_closed_on_overlap_and_insufficient_stratum(pool: list[Candidate]) -> None:
    with pytest.raises(ValueError, match="disjoint"):
        draw_sample(pool, development_ids={pool[0].output_id}, development_stimuli=[])
    with pytest.raises(ValueError, match="disjoint"):
        draw_sample(pool, development_ids=set(), development_stimuli=[pool[0].stimulus])
    with pytest.raises(ValueError, match="Duplicate"):
        draw([*pool, pool[0]])
    with pytest.raises(ValueError, match="Insufficient"):
        draw(pool[3:])
    with pytest.raises(ValueError, match="approved calibration"):
        draw([pool[0].model_copy(update={"task_id": "eval"}), *pool[1:]])


def test_adjudication_keeps_independent_labels_and_gates(pool: list[Candidate]) -> None:
    sample = draw(pool)
    a = [f.model_copy(update={"grades": sample.crosswalk[f.case_id].judge}) for f in sample.packet_a]
    b = [f.model_copy(update={"grades": sample.crosswalk[f.case_id].judge}) for f in sample.packet_b]
    changed = b[0].case_id
    original = sample.crosswalk[changed].judge
    b[0] = b[0].model_copy(update={"grades": grade(4 if original.category == 0 else 0)})
    reviewer = reviewer_packet(sample, a, b)
    assert len(reviewer) == 1 and reviewer[0].case_id == changed and reviewer[0].grades is None
    first = evaluate(sample, a, b, [reviewer[0].model_copy(update={"grades": original})])
    second = evaluate(sample, a, b, [reviewer[0].model_copy(update={"grades": grade(2)})])
    assert first.human_human == second.human_human
    assert first.human_human.raw == pytest.approx(149 / 150)
    assert first.gate == second.gate == "supported"
    assert len(first.records) == 150 and all(r.label_type == "ordinal" for r in first.records)
    assert sum(len(d.examples) for d in first.domains.values()) == 1
    for domain in first.domains.values():
        assert domain.human_human.count == 30 and domain.judge_a.kappa == 1.0
    with pytest.raises(ValueError, match="incomplete"):
        evaluate(sample, a, b, [])
    with pytest.raises(ValueError, match="incomplete"):
        reviewer_packet(sample, a[:-1], b)


@pytest.mark.parametrize(("value", "gate"), [
    (0.6, "supported"), (0.599, "qualified"), (0.4, "qualified"), (0.399, "descriptive_only"),
    (None, "descriptive_only"), (-0.2, "descriptive_only"),
])
def test_gate_boundaries(value: float | None, gate: str) -> None:
    assert interpretation(value) == gate


def test_kappa_uses_chance_adjustment_and_undefined_fallback() -> None:
    result = agreement([(0, 0), (0, 1), (1, 1), (1, 1)])
    assert result.raw == 0.75 and result.kappa == 0.5
    assert agreement([(1, 1)] * 30).kappa is None


def test_each_domain_retains_disagreement_examples_and_weakest_gate(pool: list[Candidate]) -> None:
    sample = draw(pool)
    a = [f.model_copy(update={"grades": sample.crosswalk[f.case_id].judge}) for f in sample.packet_a]
    b = [
        f.model_copy(update={"grades": grade(4 - sample.crosswalk[f.case_id].judge.factuality)})
        for f in sample.packet_b
    ]
    review = [f.model_copy(update={"grades": grade(2)}) for f in reviewer_packet(sample, a, b)]
    report = evaluate(sample, a, b, review)
    assert report.gate == "descriptive_only"
    assert report.human_human.raw == pytest.approx(1 / 3)
    for domain, result in report.domains.items():
        assert result.gate == "descriptive_only"
        assert result.judge_a.kappa == 1 and result.judge_b.kappa == 0
        assert len(result.examples) == 20 and all(example.domain == domain for example in result.examples)
        assert all(example.adjudicated == grade(2) for example in result.examples)


def test_packet_rejects_altered_answers_and_unpinned_judges(pool: list[Candidate]) -> None:
    with pytest.raises(ValueError, match="pinned judge"):
        draw([item.model_copy(update={"judge_model": "gpt-4o"}) for item in pool])
    sample = draw(pool)
    labels = [form.model_copy(update={"grades": grade(2)}) for form in sample.packet_a]
    labels[0] = labels[0].model_copy(update={"stimulus": DEV})
    with pytest.raises(ValueError, match="changed"):
        reviewer_packet(sample, labels, labels)
