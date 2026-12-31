"""Exercise the public runner with real adapter turns and offline model dependencies."""

import json
import math
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sentence_transformers

from oasis.adapters.langgraph_adapter import LangGraphAdapter
from oasis.db.migrate import apply_migrations
from oasis.db.models import AgentOutputRecord, Database, TaskRecord
from oasis.eval.runner import BenchmarkRunner
from oasis.gateway.fake_llm import FakeLLM
from oasis.rbe.budget import Budget
from oasis.rtpm.embedder import load_encoder
from oasis.rtpm.scores import ScoreRecord

JUDGE = '{"factuality":0.4,"adherence":0.4,"completeness":0.4}'


class Encoder:
    def encode(self, texts: list[str], *, normalize_embeddings: bool) -> np.ndarray:
        assert normalize_embeddings
        answer, task, role = texts
        assert task == "Triage the checkout outage"
        assert role.startswith("You are the ") and " agent." in role
        cosine = float(answer)
        rows = np.zeros((3, 384))
        rows[:, 0] = 1.0
        rows[0, :2] = (cosine, math.sqrt(1 - cosine**2))
        return rows


class Script(FakeLLM):
    def __init__(self, answers: list[float] | list[str], judgment: str = JUDGE) -> None:
        super().__init__(default_fallback=False)
        self.answers = iter(answers)
        self.judgment = judgment

    def complete(
        self, model: str, messages: list[dict[str, Any]], temperature: float = 0.0,
        tool_schema: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if temperature == 0:
            assert "support-triage-v0" in messages[0]["content"]
            content = self.judgment
        else:
            content = str(next(self.answers))
        self.script(model=model, messages=messages, temperature=temperature, response={"content": content})
        return super().complete(model, messages, temperature, tool_schema)


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Database]:
    path = tmp_path / "monitor.db"
    apply_migrations(path)
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", lambda *args, **kwargs: Encoder())
    load_encoder.cache_clear()
    try:
        yield Database(path)
    finally:
        load_encoder.cache_clear()


def task_for(db: Database, verifier: str | None = None) -> TaskRecord:
    task = TaskRecord(
        task_id="triage", domain="support_triage", split="eval", source="authored",
        statement="Triage the checkout outage", verifier_type=verifier,
    )
    db.insert_task(task)
    return task


class ThreeTurns(LangGraphAdapter):
    """Exercise the adapter's supported schedule with three turns per role."""

    def build(self, config: dict[str, Any]) -> Any:
        return super().build({**config, "turns_per_role": 3})


@pytest.mark.asyncio
async def test_monitor_commits_layers_before_flag_and_isolates_agents(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = task_for(db)
    script = Script([0.2, 0.3, 0.3, 0.8, 0.2, 0.9, 0.8, 0.9, 0.85])
    runner = BenchmarkRunner(db=db, fake_llm=script, cache_dir=tmp_path)
    monkeypatch.setattr(runner, "get_adapter", lambda framework: ThreeTurns())
    published = []

    def publish(run_id: str, event: str, data: dict[str, Any]) -> None:
        if event == "score_computed":
            committed = db.get_scores_for_output(data["output_id"])
            assert data["score_id"] in {row.score_id for row in committed}
            published.append(data["score_id"])

    monkeypatch.setattr("oasis.eval.monitor.broadcast_run_event", publish)
    # Under opportunity-v1, seed 3 leaves all five above-floor outputs unaudited.
    run = await runner.run_task(task, arm="monitor_only", seed=3)
    assert run.status == "completed"
    saved = Database(db.db_path)
    outputs = saved.get_agent_outputs(run.run_id)
    assert len(outputs) == 9 and len({row.agent_id for row in outputs}) == 3
    assert len({row.output_id for row in outputs}) == 9
    assert len({row.call_id for row in outputs}) == 9
    rows = saved.get_scores_for_run(run.run_id)
    assert len(rows) == len(published) == 13
    assert {row.score_id for row in rows} == set(published)
    history = saved.get_decisions(run.run_id)
    observations = [json.loads(row.inputs_json) for row in history if row.decision == "monitor_scored"]
    assert [item["output_id"] for item in observations] == [row.output_id for row in outputs]
    assert [item["composite"] for item in observations] == pytest.approx([0.3, 0.35, 0.35, 0.8, 0.3, 0.9, 0.8, 0.9, 0.85])
    for item in observations:
        assert set(item["score_ids"]) == {row.score_id for row in rows if row.output_id == item["output_id"]}
    (flag,) = [row for row in history if row.decision == "flag_agent"]
    data = json.loads(flag.inputs_json)
    assert data["output_id"] == outputs[2].output_id and data["agent_id"] == outputs[2].agent_id
    assert data["window_scores"] == pytest.approx([0.3, 0.35, 0.35])
    assert flag.justification.strip() and data["breached_dimension"] == "relevance"
    assert not saved.get_replacement_events(run.run_id)
    calls = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text("utf8").splitlines()]
    assert run.total_calls == script.call_count == len(calls) == 13
    assert [row["call_id"] for row in calls if row["purpose"] == "productive"] == [o.call_id for o in outputs]
    judges = [row for row in calls if row["operation"] == "judge"]
    assert [row["trigger_id"] for row in judges] == [outputs[i].output_id for i in (0, 1, 2, 4)]
    assert run.supervision_tokens == sum(row["tokens_in"] + row["tokens_out"] for row in judges)
    assert run.supervision_cost_usd == pytest.approx(sum(row["cost_usd"] for row in judges))
    assert run.total_tokens == sum(row["tokens_in"] + row["tokens_out"] for row in calls)
    assert run.total_cost_usd == pytest.approx(sum(row["cost_usd"] for row in calls))


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [True, False])
async def test_declared_verifier_requires_evidence(db: Database, tmp_path: Path, configured: bool) -> None:
    task = task_for(db, "fixture")

    def verifier(task: TaskRecord, output: AgentOutputRecord) -> ScoreRecord:
        assert task.verifier_type == "fixture"
        return ScoreRecord(
            "verify-" + output.output_id, output.output_id, "l3_verifier", composite=0.6,
            details_json={"fixture": "pass"},
        )

    runner = BenchmarkRunner(
        db=db, fake_llm=Script([0.2, 0.8, 0.9]), cache_dir=tmp_path,
        verifiers={"fixture": verifier} if configured else {},
    )
    run = await runner.run_task(task, arm="monitor_only", seed=1)
    history = db.get_decisions(run.run_id)
    observations = [json.loads(row.inputs_json) for row in history if row.decision == "monitor_scored"]
    if not configured:
        assert run.status == "failed" and history[-1].decision == "verifier_unavailable"
        saved = Database(db.db_path)
        layers = {r.layer: r for r in saved.get_scores_for_run(run.run_id)}
        assert set(layers) == {"l1_embed", "l2_judge", "l3_verifier"}
        unavailable = layers["l3_verifier"]
        assert unavailable.composite is None and unavailable.details_json is not None
        assert unavailable.details_json["outcome"] == "unavailable"
        assert unavailable.details_json["applicable"] and not unavailable.details_json["valid"]
        assert unavailable.details_json["verifier"] == "fixture"
        assert unavailable.details_json["reason"] and unavailable.rubric_version is None
        assert json.loads(history[-1].inputs_json)["score_id"] == unavailable.score_id
        assert not observations
        return
    assert run.status == "completed"
    first = db.get_agent_outputs(run.run_id)[0]
    rows = db.get_scores_for_output(first.output_id)
    assert {row.layer for row in rows} == {"l1_embed", "l2_judge", "l3_verifier"}
    assert observations[0]["composite"] == pytest.approx(0.4)
    assert observations[0]["l3_applicable"] is True
    custom = next(row for row in rows if row.layer == "l3_verifier")
    assert custom.details_json is not None and custom.details_json["fixture"] == "pass"
    assert custom.details_json["raw_grade"] == 0.6
    assert len(observations) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("halt", [True, False])
async def test_incomplete_judgment_stops_before_window(db: Database, tmp_path: Path, halt: bool) -> None:
    task = task_for(db)
    runner = BenchmarkRunner(db=db, fake_llm=Script([0.2], "invalid"), cache_dir=tmp_path)
    budget = Budget(max_tokens=10000, max_calls=1 if halt else 2, max_cost_usd=1, max_wall_seconds=60)
    run = await runner.run_task(task, arm="monitor_only", budget=budget)
    assert run.status == ("halted_budget" if halt else "failed")
    assert run.total_calls == (1 if halt else 2)
    assert (run.supervision_tokens == 0) == halt
    (output,) = db.get_agent_outputs(run.run_id)
    assert [row.layer for row in db.get_scores_for_output(output.output_id)] == ["l1_embed"]
    names = [row.decision for row in db.get_decisions(run.run_id)]
    assert "monitor_scored" not in names and "flag_agent" not in names
    assert names[-1] == ("run_halt" if halt else "judge_invalid")


@pytest.mark.asyncio
async def test_audit_replay_and_baseline_isolation(db: Database, tmp_path: Path) -> None:
    task = task_for(db)
    runner = BenchmarkRunner(db=db, fake_llm=Script([0.8, 0.9, 0.85]), cache_dir=tmp_path)
    # Under opportunity-v1, seed 7 samples only the third output for audit.
    live = await runner.run_task(task, arm="monitor_only", seed=7)
    original = (tmp_path / "runs.jsonl").read_bytes()
    replay = await BenchmarkRunner(db=db, mode="replay", cache_dir=tmp_path).run_task(
        task, arm="monitor_only", seed=7,
    )
    assert (tmp_path / "runs.jsonl").read_bytes() == original
    for run in (live, replay):
        assert run.status == "completed" and run.total_calls == 4
        observations = [json.loads(row.inputs_json) for row in db.get_decisions(run.run_id)
                        if row.decision == "monitor_scored"]
        assert observations and all(item["l3_applicable"] is False for item in observations)
        outputs = db.get_agent_outputs(run.run_id)
        assert len(outputs) == 3
        (audit,) = [json.loads(row.inputs_json) for row in db.get_decisions(run.run_id)
                    if row.decision == "escalate_l2"]
        assert audit["reason"] == "audit_sample" and audit["output_id"] == outputs[2].output_id
        assert [row.layer for row in db.get_scores_for_run(run.run_id)] == [
            "l1_embed", "l1_embed", "l1_embed", "l2_judge",
        ]
    assert replay.supervision_tokens == live.supervision_tokens
    assert replay.total_cost_usd == live.total_cost_usd
    baseline = await BenchmarkRunner(db=db, fake_llm=Script([0.8, 0.9, 0.85]), cache_dir=tmp_path).run_task(
        task, arm="vanilla_fixed", seed=7,
    )
    assert baseline.status == "completed" and baseline.total_calls == 3 and baseline.supervision_tokens == 0
    assert not db.get_scores_for_run(baseline.run_id)
    assert all(row.component != "RTPM" for row in db.get_decisions(baseline.run_id))


@pytest.mark.asyncio
async def test_halt_ranks_only_complete_monitor_observations(db: Database, tmp_path: Path) -> None:
    task = task_for(db)
    runner = BenchmarkRunner(db=db, fake_llm=Script([0.8, 0.9]), cache_dir=tmp_path)
    budget = Budget(max_tokens=10000, max_calls=2, max_cost_usd=1, max_wall_seconds=60)
    # Under opportunity-v1, seed 1 samples the second output for audit.
    run = await runner.run_task(task, arm="monitor_only", seed=1, budget=budget)
    assert run.status == "halted_budget"
    first, second = db.get_agent_outputs(run.run_id)
    assert len(db.get_scores_for_output(second.output_id)) == 1
    assert run.best_output == {"output_id": first.output_id, "content": first.content}


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [None, -0.1, 1.1])
async def test_invalid_l3_cannot_enter_window(db: Database, tmp_path: Path, result: float | None) -> None:
    task = task_for(db, "fixture")

    def verifier(task: TaskRecord, output: AgentOutputRecord) -> ScoreRecord:
        return ScoreRecord("l3", output.output_id, "l3_verifier", composite=result)

    runner = BenchmarkRunner(db=db, fake_llm=Script([0.8]), cache_dir=tmp_path, verifiers={"fixture": verifier})
    run = await runner.run_task(task, arm="monitor_only", seed=1)
    assert run.status == "failed"
    assert [row.layer for row in db.get_scores_for_run(run.run_id)] == ["l1_embed"]
    history = db.get_decisions(run.run_id)
    assert history[-1].decision == "verifier_invalid"
    assert all(row.decision not in ("monitor_scored", "flag_agent") for row in history)


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "outcome", "score"), [(0.8, "correct", 1.0), (0.9, "wrong", 0.0)])
async def test_numeric_verifier_stores_independent_evidence(
    db: Database, tmp_path: Path, value: float, outcome: str, score: float,
) -> None:
    task = TaskRecord(
        task_id="numeric", domain="quant_analysis", split="eval", source="gsm8k",
        statement="Triage the checkout outage", verifier_type="numeric_consistency",
        verifier_spec={"expected_value": 0.8, "tolerance": 0.0001}, reference_answer="#### 0.8",
    )
    db.insert_task(task)
    runner = BenchmarkRunner(db=db, fake_llm=Script([value] * 3), cache_dir=tmp_path)
    run = await runner.run_task(task, arm="monitor_only", seed=1)
    assert run.status == "completed"
    saved = Database(db.db_path)
    outputs = saved.get_agent_outputs(run.run_id)
    assert outputs
    for output in outputs:
        scores = {r.layer: r for r in saved.get_scores_for_output(output.output_id)}
        assert "l1_embed" in scores
        verified = scores["l3_verifier"]
        assert verified.composite == score and verified.cost_usd == 0
        assert verified.details_json is not None and verified.details_json["outcome"] == outcome
        assert verified.details_json["version"] == verified.rubric_version
        assert verified.details_json["reason"]


@pytest.mark.asyncio
async def test_numeric_abstention_is_persisted_without_advancing_window(db: Database, tmp_path: Path) -> None:
    task = TaskRecord(
        task_id="numeric", domain="quant_analysis", split="eval", source="gsm8k",
        statement="Triage the checkout outage", verifier_type="numeric_consistency",
        verifier_spec={"expected_value": 0.8, "tolerance": 0.0001, "unit": "unknown"},
    )
    db.insert_task(task)
    runner = BenchmarkRunner(db=db, fake_llm=Script([0.8]), cache_dir=tmp_path)
    run = await runner.run_task(task, arm="monitor_only", seed=1)
    assert run.status == "failed"
    saved = Database(db.db_path)
    (verified,) = [r for r in saved.get_scores_for_run(run.run_id) if r.layer == "l3_verifier"]
    assert verified.composite is None and verified.details_json is not None
    assert verified.details_json["outcome"] == "invalid_reference"
    decisions = [r.decision for r in saved.get_decisions(run.run_id)]
    assert "verifier_abstained" in decisions
    assert "monitor_scored" not in decisions and "flag_agent" not in decisions


@pytest.mark.asyncio
async def test_code_verification_in_runner(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from oasis.rtpm.l3_verifiers import docker_sandbox

    task = TaskRecord(
        task_id="code", domain="code_generation", split="eval", source="mbpp",
        statement="Write an identity function", verifier_type="pytest",
        verifier_spec={"test_code": "assert identity(2) == 2"},
    )
    db.insert_task(task)
    monkeypatch.setattr("oasis.eval.monitor.score_l1", lambda *args: 0.8)
    if os.environ.get("OASIS_TEST_CODE_SANDBOX") != "1":
        monkeypatch.setattr(
            docker_sandbox, "execute", lambda _: docker_sandbox.Result("passed", "fixture", "fixture"),
        )
    source = "def identity(x):\n    return x"
    runner = BenchmarkRunner(db=db, fake_llm=Script([source] * 3), cache_dir=tmp_path)
    run = await runner.run_task(task, arm="monitor_only", seed=1)
    assert run.status == "completed", run.status_detail
    saved = Database(db.db_path)
    outputs = saved.get_agent_outputs(run.run_id)
    assert outputs
    for output in outputs:
        layers = {r.layer: r for r in saved.get_scores_for_output(output.output_id)}
        assert layers["l1_embed"].composite == 0.8
        verified = layers["l3_verifier"]
        assert verified.composite == 1 and verified.details_json is not None
        assert verified.details_json["outcome"] == "passed"
        assert verified.details_json["request_sha256"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("response", "outcome", "grade"), [
    ("Yes [City] [Country]", "supported", 1.0),
    ("Yes [City] [Unknown]", "fabricated", 0.0),
    ("Yes [City] [Country] https://example.org/unrecorded", "offline_miss", None),
])
async def test_citation_verification_in_runner(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    response: str, outcome: str, grade: float | None,
) -> None:
    task = TaskRecord(
        task_id="research", domain="research_qa", source="hotpotqa", split="eval",
        statement="Is the city in the country?\n\n### CONTEXT\n\n[City] City details.\n\n[Country] Country details.",
        reference_answer="yes", verifier_type="citation_resolve",
        verifier_spec={"expected_answer": "yes", "context_titles": ["City", "Country"],
                       "supporting_titles": ["City", "Country"]},
    )
    db.insert_task(task)
    monkeypatch.setattr("oasis.eval.monitor.score_l1", lambda *args: 0.8)
    runner = BenchmarkRunner(db=db, fake_llm=Script([response] * 3), cache_dir=tmp_path)
    run = await runner.run_task(task, arm="monitor_only", seed=1)
    assert run.status == ("failed" if grade is None else "completed")
    saved = Database(db.db_path)
    outputs = saved.get_agent_outputs(run.run_id)
    assert outputs
    for output in outputs:
        layers = {r.layer: r for r in saved.get_scores_for_output(output.output_id)}
        assert layers["l1_embed"].composite == 0.8
        verified = layers["l3_verifier"]
        assert verified.composite == grade and verified.details_json is not None
        assert verified.details_json["outcome"] == outcome
        assert verified.details_json["version"] == verified.rubric_version
        assert verified.details_json["required_ids"] == ["research#p01", "research#p02"]
    decisions = [r.decision for r in saved.get_decisions(run.run_id)]
    assert ("monitor_scored" in decisions) is (grade is not None)
    assert ("verifier_abstained" in decisions) is (grade is None)


@pytest.mark.asyncio
async def test_verifier_failure_preserves_unavailable_evidence(
    db: Database, tmp_path: Path,
) -> None:
    task = task_for(db, "fixture")

    def failing_verifier(task: TaskRecord, output: AgentOutputRecord) -> ScoreRecord:
        raise RuntimeError("provider unavailable")

    runner = BenchmarkRunner(
        db=db, fake_llm=Script([0.8]), cache_dir=tmp_path, verifiers={"fixture": failing_verifier},
    )
    run = await runner.run_task(task, arm="monitor_only", seed=1)
    assert run.status == "failed"
    saved = Database(db.db_path)
    layers = {row.layer: row for row in saved.get_scores_for_run(run.run_id)}
    assert layers["l1_embed"].composite == 0.8
    evidence = layers["l3_verifier"]
    assert evidence.composite is None and evidence.details_json is not None
    assert evidence.details_json["outcome"] == "unavailable"
    assert "RuntimeError" in evidence.details_json["reason"]
    decisions = [row.decision for row in saved.get_decisions(run.run_id)]
    assert decisions[-1] == "verifier_unavailable" and "monitor_scored" not in decisions


@pytest.mark.asyncio
async def test_contradictory_verifier_grade_cannot_enter_window(
    db: Database, tmp_path: Path,
) -> None:
    from dataclasses import replace

    from oasis.rtpm.l3_verifiers.numeric_consistency import verify_numeric_consistency

    task = TaskRecord(
        task_id="numbers", domain="quant_analysis", source="gsm8k", split="eval",
        statement="Triage the checkout outage", verifier_type="numeric_consistency",
        verifier_spec={"expected_value": 0.8, "tolerance": 0}, reference_answer="#### 0.8",
    )
    db.insert_task(task)

    def invalid(task: TaskRecord, output: AgentOutputRecord) -> ScoreRecord:
        return replace(verify_numeric_consistency(task, output), composite=0.0)

    runner = BenchmarkRunner(
        db=db, fake_llm=Script([0.8]), cache_dir=tmp_path, verifiers={"numeric_consistency": invalid},
    )
    run = await runner.run_task(task, arm="monitor_only", seed=1)
    assert run.status == "failed"
    assert [r.layer for r in db.get_scores_for_run(run.run_id)] == ["l1_embed"]
    decisions = [row.decision for row in db.get_decisions(run.run_id)]
    assert decisions[-1] == "verifier_invalid" and "monitor_scored" not in decisions


@pytest.mark.asyncio
async def test_l3_replay_preserves_raw_results_and_three_layers(
    db: Database, tmp_path: Path,
) -> None:
    task = TaskRecord(
        task_id="replay-numeric", domain="quant_analysis", source="gsm8k", split="eval",
        statement="Triage the checkout outage", verifier_type="numeric_consistency",
        verifier_spec={"expected_value": 0.2, "tolerance": 0}, reference_answer="#### 0.2",
    )
    db.insert_task(task)
    live = await BenchmarkRunner(db=db, fake_llm=Script([0.2] * 3), cache_dir=tmp_path).run_task(
        task, arm="monitor_only", seed=1,
    )
    original = (tmp_path / "runs.jsonl").read_bytes()
    replay = await BenchmarkRunner(db=db, mode="replay", cache_dir=tmp_path).run_task(
        task, arm="monitor_only", seed=1,
    )
    assert (tmp_path / "runs.jsonl").read_bytes() == original
    saved = Database(db.db_path)
    results = []
    for run in (live, replay):
        assert run.status == "completed"
        assert run.total_calls == 6 and run.supervision_tokens > 0
        outputs = saved.get_agent_outputs(run.run_id)
        evidence = []
        for output in outputs:
            rows = saved.get_scores_for_output(output.output_id)
            layers = {r.layer: r for r in rows}
            assert len(rows) == 3 and set(layers) == {"l1_embed", "l2_judge", "l3_verifier"}
            assert layers["l1_embed"].relevance == 0.2
            assert layers["l2_judge"].composite == pytest.approx(0.4)
            assert layers["l3_verifier"].composite == 1.0
            assert layers["l3_verifier"].cost_usd == 0
            evidence.append(layers["l3_verifier"].details_json)
        observations = [json.loads(d.inputs_json) for d in saved.get_decisions(run.run_id)
                        if d.decision == "monitor_scored"]
        assert len(observations) == len(outputs) == 3
        assert all(item["composite"] == pytest.approx((0.2 + 0.4 + 1.0) / 3) for item in observations)
        results.append(evidence)
    assert results[0] == results[1]
