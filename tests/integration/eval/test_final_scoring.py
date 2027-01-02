"""Final quality and accounting through the normal runner with offline backends."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from oasis.bench.authored import load_authored_tasks
from oasis.bench.models import TaskRecord as BenchmarkTask
from oasis.db.migrate import apply_migrations
from oasis.db.models import AgentOutputRecord, Database, TaskRecord
from oasis.eval.final_scoring import JUDGE_MODEL, POLICY, benchmark_task, evaluate
from oasis.eval.runner import BenchmarkRunner
from oasis.gateway.fake_llm import FakeLLM
from oasis.opportunities import Opportunity
from oasis.rtpm.l3_verifiers.docker_sandbox import Result
from oasis.rtpm.rubric_r3 import Stimulus, research_messages

ANSWER = "Escalate the incident and inform the affected team."
GRADES = '{"factuality":4,"adherence":2,"completeness":3}'


class Answers(FakeLLM):
    def complete(
        self, model: str, messages: list[dict[str, Any]], temperature: float = 0.0,
        tool_schema: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if temperature:
            self.script(model=model, messages=messages, temperature=temperature, response={"content": ANSWER})
        elif "support-triage-v0" in messages[0]["content"]:
            self.script(
                model=model, messages=messages,
                response={"content": '{"factuality":0.1,"adherence":0.1,"completeness":0.1}'},
            )
        return super().complete(model, messages, temperature, tool_schema)


@pytest.fixture
def db(tmp_path: Path) -> Database:
    path = tmp_path / "scores.db"
    apply_migrations(path)
    return Database(path)


def authored(db: Database, domain: str) -> TaskRecord:
    rows = load_authored_tasks(Path(__file__).resolve().parents[3] / "src/oasis/bench/authored")
    task = next(row for row in rows if row.domain == domain and row.split == "eval")
    stored = TaskRecord.model_validate(task.model_dump())
    db.insert_task(stored)
    return stored


def fake(task: TaskRecord, response: str = GRADES) -> Answers:
    llm = Answers(default_fallback=False)
    messages = research_messages(Stimulus(
        task=task.statement, domain=task.domain, answer=ANSWER, reference=task.reference_answer,
    ))
    llm.script(model=JUDGE_MODEL, messages=messages, response={"content": response, "cost_usd": 0.023})
    return llm


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["support_triage", "content_generation"])
async def test_same_answer_across_arms_and_replay(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, domain: str,
) -> None:
    task = authored(db, domain)
    llm = fake(task)
    runner = BenchmarkRunner(db, cache_dir=tmp_path, fake_llm=llm)
    monkeypatch.setattr("oasis.eval.monitor.score_l1", lambda *args: 0.1)
    results = []
    for arm in ("single_agent", "vanilla_fixed", "monitor_only"):
        run = await runner.run_task(task, arm=arm)
        assert run.status == "completed" and run.quality_composite == 0.75
        result = run.manifest["final_evaluation"]
        assert result["policy"] == POLICY and result["scorer"] == "r3"
        assert result["output_id"] == db.get_agent_outputs(run.run_id)[-1].output_id
        assert result["grades"] == {"factuality": 4, "adherence": 2, "completeness": 3}
        evaluation = db.get_run(result["evaluation_run_id"])
        assert evaluation is not None and evaluation.manifest["source_run_id"] == run.run_id
        assert evaluation.total_calls == 1
        assert evaluation.total_cost_usd == evaluation.supervision_cost_usd == 0.023
        assert evaluation.total_tokens == evaluation.supervision_tokens > 0
        event, = db.get_budget_events(evaluation.run_id)
        assert event.call_id == result["call_id"] and event.action == "allow"
        assert len(db.get_budget_events(run.run_id)) == run.total_calls
        assert (run.supervision_cost_usd > 0) == (arm == "monitor_only")
        assert bool(db.get_scores_for_run(run.run_id)) == (arm == "monitor_only")
        results.append(result["prompt_sha"])
    assert len(set(results)) == 1
    final_judges = [
        json.loads(line)
        for line in (tmp_path / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        if '"final_judge"' in line
    ]
    assert len(final_judges) == 3
    assert all(
        row["seed_control"]["requested"] == Opportunity(1, task.task_id, "final_judge", 1).provider_seed("final_judge")
        for row in final_judges
    )
    assert len(db.list_runs()) == len(db.list_runs(arm="final_evaluation")) == 3
    assert llm.call_count == sum(run.total_calls for run in db.list_runs()) + 3
    assert db.get_cumulative_spend() == pytest.approx(sum(run.total_cost_usd for run in db.list_runs()) + 0.069)
    before = db.get_cumulative_spend()
    replay = await BenchmarkRunner(db, mode="replay", cache_dir=tmp_path).run_task(task, arm="single_agent")
    assert replay.quality_composite == 0.75
    assert replay.manifest["final_evaluation"]["prompt_sha"] == results[0]
    assert db.get_cumulative_spend() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("response, expected", [
    ("{}", None), ('{"factuality":0,"adherence":0,"completeness":0}', 0.0),
])
async def test_invalid_grade_and_valid_zero_remain_distinct(
    db: Database, tmp_path: Path, response: str, expected: float | None,
) -> None:
    task = authored(db, "support_triage")
    run = await BenchmarkRunner(db, cache_dir=tmp_path, fake_llm=fake(task, response)).run_task(
        task, arm="single_agent",
    )
    assert run.status == "completed" and run.quality_composite == expected
    result = run.manifest["final_evaluation"]
    assert ("missing" in result) == (expected is None)
    evaluation = db.get_run(result["evaluation_run_id"])
    assert evaluation is not None and evaluation.total_calls == 1 and evaluation.total_cost_usd == 0.023


@pytest.mark.asyncio
async def test_global_ceiling_stops_judge_before_dispatch(db: Database, tmp_path: Path) -> None:
    task = authored(db, "content_generation")
    llm = fake(task)
    runner = BenchmarkRunner(db, cache_dir=tmp_path, fake_llm=llm, spend_ceiling_usd=0.01)
    run = await runner.run_task(task, arm="single_agent")
    assert run.status == "completed" and run.quality_composite is None
    result = run.manifest["final_evaluation"]
    assert result["missing"] == "evaluation_budget_denied"
    evaluation = db.get_run(result["evaluation_run_id"])
    assert evaluation is not None and evaluation.total_calls == 0 and evaluation.total_cost_usd == 0
    assert db.get_budget_events(evaluation.run_id)[0].action == "halt"
    assert llm.call_count == run.total_calls == 1


def test_changed_reference_rejected(db: Database) -> None:
    task = authored(db, "support_triage")
    with pytest.raises(ValueError, match="approved population"):
        benchmark_task(task.model_copy(update={"reference_answer": "changed"}))


def output(answer: str, step: int = 1) -> AgentOutputRecord:
    return AgentOutputRecord(
        run_id="r", agent_id="a", step=step, content=answer,
        content_sha=hashlib.sha256(answer.encode()).hexdigest(), prompt_sha="p",
    )


@pytest.mark.parametrize("answer, expected", [("12", 1.0), ("5", 0.0), ("unknown", None), (" ", None)])
def test_numeric_uses_only_last_productive_answer(answer: str, expected: float | None) -> None:
    task = BenchmarkTask(
        task_id="number", domain="quant_analysis", split="eval", source="gsm8k",
        statement="What is six plus six?", reference_answer="12", created_at="2026-01-01",
        verifier_type="numeric_consistency", verifier_spec='{"expected_value":12,"tolerance":0.0001}',
    )
    rows = [output("12"), output(answer, 2), output("12", 3).model_copy(update={"purpose": "supervision"})]
    result = evaluate(task, rows, lambda *_: pytest.fail("Unexpected judge call"))
    assert result.quality == expected
    assert ("missing" in result.details) == (expected is None)
    assert evaluate(task, [], lambda *_: pytest.fail("Unexpected judge call")).quality is None


@pytest.mark.parametrize("outcome, expected", [("passed", 1.0), ("failed", 0.0), ("timeout", None)])
def test_code_scoring_uses_sandbox_evidence(
    monkeypatch: pytest.MonkeyPatch, outcome: str, expected: float | None,
) -> None:
    task = BenchmarkTask(
        task_id="code", domain="code_generation", split="eval", source="mbpp",
        statement="Return a constant.", reference_answer="def f(): return 1", created_at="2026-01-01",
        verifier_type="pytest", verifier_spec='{"test_code":"assert f() == 1"}',
    )
    monkeypatch.setattr(
        "oasis.rtpm.l3_verifiers.docker_sandbox.execute",
        lambda payload: Result(outcome, "Sandbox test result", image_id="test-image"),
    )
    result = evaluate(task, [output("def f(): return 1")], lambda *_: pytest.fail("Unexpected judge call"))
    assert result.quality == expected
    assert result.details["evidence"]["outcome"] == outcome
    assert result.details["scorer"] == "pytest-verifier-v1"


@pytest.mark.parametrize("answer, expected", [("Paris [City]", 1.0), ("Paris", 0.0)])
def test_citation_requires_answer_and_evidence(answer: str, expected: float) -> None:
    task = BenchmarkTask(
        task_id="qa", domain="research_qa", split="eval", source="hotpotqa",
        statement="Where?\n\n### CONTEXT\n\n[City] Paris.", reference_answer="Paris", created_at="2026-01-01",
        verifier_type="citation_resolve",
        verifier_spec='{"expected_answer":"Paris","context_titles":["City"],"supporting_titles":["City"]}',
    )
    result = evaluate(task, [output(answer)], lambda *_: pytest.fail("Unexpected judge call"))
    assert result.quality == expected
    assert result.details["scorer"] == "citation-resolve-v1"


@pytest.mark.asyncio
@pytest.mark.parametrize("dimension, value", [("cost", 0.6), ("tokens", 29000.0)])
async def test_judge_refuses_changed_model_or_context(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dimension: str, value: float,
) -> None:
    from oasis.rbe.admission import project_call_cost

    def project(request: dict[str, Any]) -> dict[str, float]:
        projected = project_call_cost(request)
        if request.get("operation") == "final_judge":
            projected[dimension] = value
        return projected

    monkeypatch.setattr("oasis.rbe.admission.project_call_cost", project)
    task = authored(db, "support_triage")
    llm = fake(task)
    run = await BenchmarkRunner(db, cache_dir=tmp_path, fake_llm=llm).run_task(task, arm="single_agent")
    assert run.quality_composite is None
    result = run.manifest["final_evaluation"]
    assert result["missing"] == "evaluation_budget_denied"
    event, = db.get_budget_events(result["evaluation_run_id"])
    assert event.action == "halt" and event.model_before == event.model_after == JUDGE_MODEL
    assert llm.call_count == 1


def test_resolve_judge_model_honors_pinned_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from oasis.eval.final_scoring import resolve_judge_model

    monkeypatch.delenv("OASIS_MODEL_JUDGE", raising=False)
    assert resolve_judge_model() == JUDGE_MODEL
    monkeypatch.setenv("OASIS_MODEL_JUDGE", "gemini/gemini-3.5-flash-lite")
    assert resolve_judge_model() == "gemini/gemini-3.5-flash-lite"
    monkeypatch.setenv("OASIS_MODEL_JUDGE", "gpt-4o-latest")
    with pytest.raises(ValueError):
        resolve_judge_model()


def test_response_model_matches_gemini_prefix_stripped_only() -> None:
    from oasis.eval.final_scoring import _response_model_matches

    assert _response_model_matches("gemini/gemini-3.5-flash-lite", "gemini/gemini-3.5-flash-lite")
    assert _response_model_matches("gemini-3.5-flash-lite", "gemini/gemini-3.5-flash-lite")
    assert not _response_model_matches("gemini-2.5-flash", "gemini/gemini-3.5-flash-lite")
    assert not _response_model_matches("gpt-4o-mini-2024-07-18", "gpt-4o-2024-11-20")
    assert not _response_model_matches(None, "gemini/gemini-3.5-flash-lite")
