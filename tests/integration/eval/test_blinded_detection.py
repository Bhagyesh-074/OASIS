"""End-to-end blinding and post-hoc matching test through BenchmarkRunner (Step 41)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from oasis.db.migrate import apply_migrations
from oasis.db.models import AgentOutputRecord, Database, TaskRecord
from oasis.eval.injection.config import InjectionConfig
from oasis.eval.injection.denominators import (
    build_denominator_report,
    observations_from_match,
)
from oasis.eval.injection.detection import (
    capture_run_observations,
    evaluate_reference_detectors,
    load_detection_config,
    match_detections,
)
from oasis.eval.injection.taxonomy import FailureType, Severity
from oasis.eval.monitor import OutputMonitor
from oasis.eval.runner import BenchmarkRunner, InjectionPlan
from oasis.gateway.fake_llm import FakeLLM
from oasis.rbe.budget import Budget
from oasis.rtpm.l3_verifiers.evidence import NumericEvidence
from oasis.rtpm.scores import ScoreRecord

CLEAN_TEXT = (
    "In this incident report the observed service latency is 4.2 seconds across 12 nodes. "
    "Notify the on-call lead immediately and track recovery metrics until error rate returns below 0.5 percent."
)
OFF_TOPIC = ("Baking artisan sourdough bread requires hydration calculation and cold fermentation overnight.",)


class LongAnswerLLM(FakeLLM):
    def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        tool_schema: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        prompt = messages[0]["content"]
        if temperature:
            content = CLEAN_TEXT
        elif "support-triage-v0" in prompt:
            content = '{"factuality":0.2,"adherence":0.2,"completeness":0.2}'
        else:
            content = '{"mvts":1,"subtasks":["Triage"],"rationale":"One role."}'
        self.script(model=model, messages=messages, temperature=temperature, response={"content": content})
        return super().complete(model, messages, temperature, tool_schema)


@pytest.mark.asyncio
async def test_detector_is_blind_to_ground_truth_and_matches_persist_post_hoc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "blind.db"
    apply_migrations(db_path)
    db = Database(db_path)
    task = TaskRecord(
        task_id="blind_triage",
        domain="support_triage",
        split="eval",
        source="authored",
        statement="Triage checkout outage.",
        reference_answer=CLEAN_TEXT,
    )
    db.insert_task(task)

    # Guard: OutputMonitor.observe must never read ground-truth tables.
    orig_get_inj = db.get_injected_failures
    orig_get_det = db.get_detections
    orig_observe = OutputMonitor.observe

    async def guarded_observe(self: OutputMonitor, *args: Any, **kwargs: Any) -> Any:
        def forbid(*_a: Any, **_k: Any) -> Any:
            raise AssertionError("Detector must not read injection ground truth")

        with monkeypatch.context() as patch:
            patch.setattr(db, "get_injected_failures", forbid)
            patch.setattr(db, "get_detections", forbid)
            return await orig_observe(self, *args, **kwargs)

    monkeypatch.setattr(OutputMonitor, "observe", guarded_observe)
    monkeypatch.setattr("oasis.eval.monitor.score_l1", lambda *args: 0.25)

    inj_cfg = InjectionConfig(
        enabled=True,
        rate=1.0,
        types=(FailureType.NUMERIC_PERTURB,),
        severity_weights={Severity.SUBTLE: 1.0, Severity.MODERATE: 0.0, Severity.GROSS: 0.0},
        min_tokens=10,
        min_truncation_chars=50,
        citation_patterns={"doi": True, "url": True, "author_year": True},
    )
    plan = InjectionPlan(config=inj_cfg, off_topic_bank=OFF_TOPIC)
    runner = BenchmarkRunner(db, cache_dir=tmp_path / "cache", fake_llm=LongAnswerLLM())

    run = await runner.run_task(task, arm="monitor_only", seed=3, injection=plan)
    assert run.status == "completed", run.status_detail
    assert run.manifest["injection_enabled"] is True
    assert run.manifest["detection_version"] == "detection-v1"

    outputs = db.get_agent_outputs(run.run_id)
    injections = orig_get_inj(run.run_id)
    assert len(outputs) == 3
    assert len(injections) == 3

    by_output = {row.output_id: row for row in outputs}
    for inj in injections:
        assert inj.output_id in by_output
        visible = by_output[inj.output_id]
        assert visible.content != CLEAN_TEXT
        assert visible.content_sha == hashlib.sha256(visible.content.encode("utf-8")).hexdigest()
        assert inj.corrupted_sha256 == visible.content_sha
        assert inj.original_sha256 == hashlib.sha256(CLEAN_TEXT.encode("utf-8")).hexdigest()
        # Separate persisted per-layer detection rows for all three layers.
        dets = {d.layer: d for d in orig_get_det(inj.inj_id)}
        assert set(dets) == {"l1_embed", "l2_judge", "l3_verifier"}
        assert dets["l1_embed"].observation == "detected"
        assert dets["l2_judge"].observation == "detected"
        assert dets["l3_verifier"].observation == "inapplicable"

    # Blinded observation capture and reference detectors see the exact same output IDs.
    cfg = load_detection_config()
    observations, _, flagged = capture_run_observations(db, run.run_id, cfg)
    refs = evaluate_reference_detectors(observations, cfg)
    assert set(refs.random_flag) == set(refs.drift_only) == set(by_output)
    matched = match_detections(injections, observations, cfg, flagged_outputs=flagged, references=refs)
    report = build_denominator_report(observations_from_match(injections, matched, job_id="blind_job"))
    assert report.overall_by_stratum[("blind_job", "oasis", "l1_embed")].detected == 3
    assert report.overall_by_stratum[("blind_job", "oasis", "l2_judge")].detected == 3
    assert report.overall_by_stratum[("blind_job", "oasis", "l3_verifier")].inapplicable == 3
    assert report.overall_by_stratum[("blind_job", "drift_only", "l1_embed")].detected == 3
    assert ("blind_job", "random_flag", "reference") in report.overall_by_stratum

    # Decision log carries no injection ground truth records.
    assert all("inj_" not in row.decision for row in db.get_decisions(run.run_id))
    assert not db.memory_candidates(run.run_id)
    summary = run.manifest["detection_summary"]
    assert summary["reference_outcomes"]["random_flag"]["evaluated_outputs"] == 3
    assert summary["reference_outcomes"]["drift_only"]["hits"] == 3


@pytest.mark.asyncio
async def test_mixed_injection_with_l3_unevaluated_l2_fps_and_budget_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "mixed.db"
    apply_migrations(db_path)
    db = Database(db_path)
    task = TaskRecord(
        task_id="num_blind",
        domain="quant_analysis",
        split="eval",
        source="gsm8k",
        statement="Report the service latency.",
        reference_answer="4.2",
        verifier_type="numeric_consistency",
        verifier_spec='{"expected_value":"4.2","tolerance":"0"}',
    )
    db.insert_task(task)

    def verifier(t: TaskRecord, output: AgentOutputRecord) -> ScoreRecord:
        correct = output.content == CLEAN_TEXT
        evidence = NumericEvidence(
            task_id=t.task_id,
            outcome="correct" if correct else "wrong",
            reason="Matched clean report" if correct else "Corrupted numeric report",
            valid=True,
            expected_value="4.2",
            tolerance="0",
            expected_unit=None,
            extracted_value="4.2" if correct else "9.9",
            answer_unit=None,
            absolute_error="0" if correct else "5.7",
            matches_expected=correct,
            arithmetic_consistent=None,
            final_matches_calculation=None,
            equations=[],
        )
        return evidence.record(output.output_id)

    # First turn gets low L1 (false positive when clean, detected when corrupted);
    # remaining turns get high L1 (no L2 escalation -> L2 persists as unevaluated).
    always_cfg = InjectionConfig(
        enabled=True,
        rate=1.0,
        types=(FailureType.NUMERIC_PERTURB,),
        severity_weights={Severity.SUBTLE: 1.0, Severity.MODERATE: 0.0, Severity.GROSS: 0.0},
        min_tokens=10,
        min_truncation_chars=50,
        citation_patterns={"doi": True, "url": True, "author_year": True},
    )
    runner = BenchmarkRunner(
        db, cache_dir=tmp_path / "cache", fake_llm=LongAnswerLLM(), verifiers={"numeric_consistency": verifier},
    )

    with pytest.raises(TypeError, match="InjectionPlan"):
        await runner.run_task(task, arm="monitor_only", injection="bad")  # type: ignore[arg-type]

    # Run with seed=3 where every turn is injected, L1 is high -> L1 missed, L2 unevaluated, L3 detected.
    monkeypatch.setattr("oasis.eval.monitor.score_l1", lambda *args: 0.9)
    run = await runner.run_task(
        task, arm="monitor_only", seed=3, injection=InjectionPlan(config=always_cfg, off_topic_bank=OFF_TOPIC),
    )
    assert run.status == "completed", run.status_detail
    injections = db.get_injected_failures(run.run_id)
    assert len(injections) == 3
    for inj in injections:
        dets = {d.layer: d.observation for d in db.get_detections(inj.inj_id)}
        assert dets == {"l1_embed": "missed", "l2_judge": "unevaluated", "l3_verifier": "detected"}
    assert run.manifest["detection_summary"]["reference_outcomes"]["drift_only"] == {
        "hits": 0, "false_positives": 0, "evaluated_outputs": 3,
    }

    # Mixed rate=0.5 run verifies clean outputs flagged by L1 count as false positives.
    half_cfg = InjectionConfig(
        enabled=True,
        rate=0.5,
        types=(FailureType.NUMERIC_PERTURB,),
        severity_weights={Severity.SUBTLE: 1.0, Severity.MODERATE: 0.0, Severity.GROSS: 0.0},
        min_tokens=10,
        min_truncation_chars=50,
        citation_patterns={"doi": True, "url": True, "author_year": True},
    )
    monkeypatch.setattr("oasis.eval.monitor.score_l1", lambda *args: 0.2)
    mixed = await runner.run_task(
        task, arm="monitor_only", seed=3, injection=InjectionPlan(config=half_cfg, off_topic_bank=OFF_TOPIC),
    )
    assert mixed.status == "completed", mixed.status_detail
    mixed_inj = db.get_injected_failures(mixed.run_id)
    assert 0 < len(mixed_inj) < 3
    assert mixed.manifest["detection_summary"]["layer_false_positives"]["l1_embed"] == 3 - len(mixed_inj)

    # Budget-halted run still persists detection rows for injected outputs committed before halt.
    monkeypatch.setattr("oasis.eval.monitor.score_l1", lambda *args: 0.9)
    halted = await runner.run_task(
        task, arm="monitor_only", seed=1,
        budget=Budget(max_tokens=10000, max_cost_usd=1.0, max_wall_seconds=30.0, max_calls=1),
        injection=InjectionPlan(config=always_cfg, off_topic_bank=OFF_TOPIC),
    )
    assert halted.status == "halted_budget"
    halted_inj = db.get_injected_failures(halted.run_id)
    assert len(halted_inj) == 1
    halted_dets = {d.layer: d.observation for d in db.get_detections(halted_inj[0].inj_id)}
    assert halted_dets == {"l1_embed": "missed", "l2_judge": "unevaluated", "l3_verifier": "detected"}
