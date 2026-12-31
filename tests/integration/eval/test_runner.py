"""Integration tests for BenchmarkRunner matrix execution and ablation integrity (FR-26, TESTING.md)."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from oasis.api.routes_runs import _execute_single_run, cancel_run
from oasis.api.schemas import RunCreateRequest
from oasis.db.migrate import apply_migrations
from oasis.db.models import Database, RunRecord, ScoreRecord, TaskRecord
from oasis.eval.runner import (
    BenchmarkRunner,
    ReplayCacheMissError,
    RunContext,
    _LiteLLMBackend,
    _ReplayLLMBackend,
)
from oasis.gateway._hash import hash_request
from oasis.gateway.fake_llm import FakeLLM
from oasis.gateway.jsonl_sink import JSONLSink
from oasis.gateway.litellm_hooks import Gateway
from oasis.rbe.budget import Budget
from oasis.tce.types import Estimate, SubScores
from oasis.xai.decision_log import DecisionLog


@pytest.fixture
def runner_env(tmp_path: Path) -> tuple[Database, BenchmarkRunner]:
    """Fixture providing an isolated database and BenchmarkRunner."""
    db_file = tmp_path / "runner_test.db"
    apply_migrations(db_file)
    db = Database(db_file)
    runner = BenchmarkRunner(
        db=db,
        concurrency=4,
        mode="live",
        cache_dir=tmp_path / "cache",
        fake_llm=FakeLLM(),
    )
    return db, runner


@pytest.mark.asyncio
@pytest.mark.parametrize("framework", ["langgraph", "autogen"])
async def test_runner_persists_the_adapter_message_once(
    runner_env: tuple[Database, BenchmarkRunner], monkeypatch: pytest.MonkeyPatch, framework: str,
) -> None:
    db, runner = runner_env
    task = TaskRecord(
        task_id="output", domain="code_generation", source="mbpp",
        statement="Write a parser", split="eval",
    )
    db.insert_task(task)
    adapter = runner.get_adapter(framework)
    original_run = adapter.run
    messages = []

    def observe(runnable, prompt):
        for event in original_run(runnable, prompt):
            if event["agent"] != "supervisor":
                messages.append((event["agent_id"], event["content"], event["prompt_sha"]))
            yield event

    monkeypatch.setattr(adapter, "run", observe)
    monkeypatch.setattr(runner, "get_adapter", lambda name: adapter)
    result = await runner.run_task(task, arm="vanilla_fixed", framework=framework)
    stored = sorted(db.get_agent_outputs(result.run_id), key=lambda row: row.step)
    assert result.status == "completed"
    assert len(messages) == result.total_calls == runner.fake_llm.call_count > 0
    assert messages == [(row.agent_id, row.content, row.prompt_sha) for row in stored]


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["admission", "in_flight"])
async def test_cancellation_closes_dispatch_and_waits_for_accounting(
    runner_env: tuple[Database, BenchmarkRunner], monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    db, runner = runner_env
    monkeypatch.setenv("OASIS_DB_PATH", str(db.db_path))
    task = TaskRecord(
        task_id="cancel", domain="code_generation", source="mbpp",
        statement="Write a parser", split="eval",
    )
    db.insert_task(task)
    entered = threading.Event()
    release = threading.Event()
    terminal = []

    def observe(run_id, kind, payload):
        if kind == "run_completed":
            terminal.append(payload["status"])

    monkeypatch.setattr("oasis.eval.runner.broadcast_run_event", observe)
    monkeypatch.setattr("oasis.api.routes_runs.broadcast_run_event", observe)
    target, name = (Gateway, "pre_call_hook") if phase == "admission" else (FakeLLM, "complete")
    original = getattr(target, name)

    def pause(*args, **kwargs):
        result = original(*args, **kwargs)
        entered.set()
        assert release.wait(timeout=10)
        return result

    monkeypatch.setattr(target, name, pause)
    worker = asyncio.create_task(runner.run_task(task, arm="vanilla_fixed", run_id="running"))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        first = asyncio.create_task(cancel_run("running"))
        second = asyncio.create_task(cancel_run("running"))
        await asyncio.sleep(0)
        assert not first.done() and not second.done()
        assert not terminal
    finally:
        release.set()

    result, response, repeated = await asyncio.gather(worker, first, second)
    assert result.status == response.status == repeated.status == "cancelled"
    assert result.ended_at is not None
    expected_calls = int(phase == "in_flight")
    assert runner.fake_llm.call_count == result.total_calls == expected_calls
    outputs = db.get_agent_outputs("running")
    assert len(outputs) == expected_calls
    assert result.total_tokens == sum(row.tokens_in + row.tokens_out for row in outputs)
    assert (await cancel_run("running")).status == "cancelled"
    assert terminal == ["cancelled"]
    assert runner.spend.snapshot().held == 0
    assert runner.spend.snapshot().actual / 1_000_000_000 == pytest.approx(result.total_cost_usd)
    with db.get_connection() as conn:
        (reservation,) = conn.execute("SELECT status FROM spend_reservation WHERE run_id = 'running'").fetchall()
    assert reservation[0] == ("settled" if phase == "in_flight" else "cancelled")
    assert db.get_run("running") == result


@pytest.mark.asyncio
async def test_cancelled_runner_task_drains_the_in_flight_call(
    runner_env: tuple[Database, BenchmarkRunner], monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, runner = runner_env
    task = TaskRecord(
        task_id="drain", domain="code_generation", source="mbpp",
        statement="Write a parser", split="eval",
    )
    db.insert_task(task)
    entered = threading.Event()
    release = threading.Event()
    complete = runner.fake_llm.complete

    def pause(**kwargs):
        entered.set()
        assert release.wait(timeout=10)
        return complete(**kwargs)

    monkeypatch.setattr(runner.fake_llm, "complete", pause)
    worker = asyncio.create_task(runner.run_task(task, arm="vanilla_fixed", run_id="drain"))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        for _ in range(2):
            worker.cancel()
            await asyncio.sleep(0)
        assert not worker.done()
        assert db.get_run("drain").status == "running"
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await worker
    result = db.get_run("drain")
    assert result is not None and result.status == "cancelled"
    assert result.total_calls == runner.fake_llm.call_count == 1
    assert len(db.get_agent_outputs("drain")) == 1


@pytest.mark.asyncio
async def test_cancel_queued_run_prevents_start_and_late_writes(
    runner_env: tuple[Database, BenchmarkRunner], monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, runner = runner_env
    monkeypatch.setenv("OASIS_DB_PATH", str(db.db_path))
    task = TaskRecord(
        task_id="queued", domain="code_generation", source="mbpp",
        statement="Write a parser", split="eval",
    )
    db.insert_task(task)
    db.create_run(RunRecord(
        run_id="queued", task_id=task.task_id, arm="vanilla_fixed", seed=1,
        framework="langgraph", mode="live", budget_json={},
    ))
    assert (await cancel_run("queued")).status == "cancelled"
    result = await runner.run_task(task, arm="vanilla_fixed", run_id="queued")
    assert result.status == "cancelled" and result.ended_at is not None
    assert runner.fake_llm.call_count == 0
    db.finalize_run("queued", totals={"calls": 5}, compliant_all=True)
    assert db.get_run("queued") == result


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [False, True])
async def test_runner_shares_decision_log_for_planning_and_execution(
    runner_env: tuple[Database, BenchmarkRunner], queued: bool,
) -> None:
    db, runner = runner_env
    task = TaskRecord(
        task_id="shared_log", domain="code_generation", source="mbpp",
        statement="Write a parser", split="eval",
    )
    db.insert_task(task)
    budget = Budget(max_tokens=40000, max_cost_usd=1, max_wall_seconds=120, max_calls=20)
    if queued:
        db.create_run(RunRecord(
            run_id="queued", task_id=task.task_id, arm="rbe_only", seed=1,
            framework="langgraph", mode="live", budget_json=budget.model_dump(),
        ))
    result = await runner.run_task(
        task, arm="rbe_only", seed=1, budget=budget, run_id="queued" if queued else None,
    )
    assert result.status == "completed"
    reopened = Database(db.db_path)
    records = reopened.get_decisions(result.run_id)
    assert all(record.run_id == result.run_id and record.justification.strip() for record in records)
    manifest = json.loads(str(result.manifest_json))
    assert manifest["seed"] == 1 and manifest["attempt_id"] == result.attempt_id
    assert manifest["library_versions"] and manifest["config_sha256"] and manifest["uv_lock_sha256"]
    assert manifest["model_identifiers"]["observed"]
    assert manifest["budget_json"] == budget.model_dump()
    assert manifest["agent_temperatures"] == {
        agent.agent_id: agent.temperature for agent in reopened.get_agent_instances(result.run_id)
    }
    names = [record.decision for record in records]
    assert "reduce_merge" in names
    assert "admit_allow" in names
    assert names.index("reduce_merge") < names.index("admit_allow")


@pytest.mark.asyncio
async def test_smoke_matrix_execution(runner_env: tuple[Database, BenchmarkRunner]) -> None:
    """FR-26: Execute matrix across tasks and arms with bounded concurrency."""
    db, runner = runner_env

    # Seed 2 tasks
    tasks = [
        TaskRecord(task_id="task_1", domain="code_generation", source="mbpp", statement="Write fibonacci function", split="eval"),
        TaskRecord(task_id="task_2", domain="research_qa", source="hotpotqa", statement="Summarize multi-agent consensus", split="eval"),
    ]
    for t in tasks:
        db.insert_task(t)

    arms = ["vanilla_fixed", "rbe_only"]
    seeds = [1]

    results = await runner.run_matrix(tasks=tasks, arms=arms, seeds=seeds, job_id="smoke_job", concurrency=2)
    assert len(results) == 4  # 2 tasks * 2 arms * 1 seed

    for r in results:
        assert r.status in ("completed", "halted_budget")
        assert r.total_tokens > 0
        assert r.wall_ms is not None

    all_calls: set[str] = set()
    reopened = Database(db.db_path)
    for run in results:
        history = reopened.get_decisions(run.run_id)
        admissions = [row for row in history if row.decision.startswith("admit_")]
        calls = [json.loads(row.inputs_json)["call_id"] for row in admissions]
        events = reopened.get_budget_events(run.run_id)
        assert calls and calls == [event.call_id for event in events]
        assert all(row.run_id == run.run_id and row.justification.strip() for row in history)
        assert len(set(calls)) == len(calls) and not all_calls.intersection(calls)
        all_calls.update(calls)
        assert db.get_replacement_events(run.run_id) == []
        assert run.quality_composite is None


@pytest.mark.asyncio
async def test_unimplemented_arms_are_rejected_before_run_creation(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    """Do not include hard-coded monitor/replacement behavior in experiment results."""
    db, runner = runner_env
    task = TaskRecord(
        task_id="task_captain",
        domain="code_generation",
        source="mbpp",
        statement="Write a sorting function",
        split="eval",
    )
    db.insert_task(task)

    with pytest.raises(NotImplementedError, match="CaptainAgent"):
        await runner.run_task(task, arm="captainagent", seed=1)
    with pytest.raises(NotImplementedError, match="CaptainAgent"):
        await runner.run_matrix([task], arms=["vanilla_fixed", "captainagent"])
    with pytest.raises(NotImplementedError, match="requires LangGraph"):
        await runner.run_task(task, arm="full", framework="crewai")

    assert db.list_runs() == []
    assert runner.fake_llm is not None
    assert runner.fake_llm.call_count == 0


@pytest.mark.asyncio
async def test_unknown_and_oracle_arms_are_rejected(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    db, runner = runner_env
    task = TaskRecord(
        task_id="task_unknown_arm",
        domain="code_generation",
        source="mbpp",
        statement="Write a sorting function",
        split="eval",
    )
    db.insert_task(task)

    with pytest.raises(ValueError, match="Unsupported benchmark arm"):
        await runner.run_task(task, arm="unknown_arm")
    with pytest.raises(ValueError, match="oracle_k must be an integer between 1 and 5"):
        await runner.run_task(task, arm="oracle")

    assert db.list_runs() == []


@pytest.mark.asyncio
async def test_matrix_rejects_calibration_tasks_before_creating_runs(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    """Calibration examples must never enter evaluation-arm runs."""
    db, runner = runner_env
    calibration_task = TaskRecord(
        task_id="calibration_only",
        domain="code_generation",
        source="mbpp",
        statement="Return the input unchanged",
        split="calibration",
    )
    db.insert_task(calibration_task)

    with pytest.raises(ValueError, match="evaluation-split"):
        await runner.run_matrix([calibration_task], arms=["single_agent"], seeds=[1])

    assert db.list_runs() == []
    assert runner.fake_llm is not None
    assert runner.fake_llm.call_count == 0


@pytest.mark.asyncio
async def test_matrix_rejects_invalid_execution_bounds(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    _, runner = runner_env
    task = TaskRecord(
        task_id="bounded_task",
        domain="code_generation",
        source="mbpp",
        statement="Return the input unchanged",
        split="eval",
    )

    with pytest.raises(ValueError, match="tranche_size"):
        await runner.run_matrix([task], arms=["single_agent"], tranche_size=0)
    with pytest.raises(ValueError, match="concurrency"):
        await runner.run_matrix([task], arms=["single_agent"], concurrency=0)


@pytest.mark.asyncio
async def test_tce_arm_uses_configured_estimator_and_persists_run_decision(
    runner_env: tuple[Database, BenchmarkRunner],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, runner = runner_env
    task = TaskRecord(
        task_id="tce_task",
        domain="code_generation",
        source="mbpp",
        statement="Design, implement, and test a parser.",
        split="eval",
    )
    db.insert_task(task)

    def estimate(statement: str, domain: str, *, decision_log: DecisionLog) -> Estimate:
        assert statement == task.statement
        assert domain == task.domain
        result = Estimate(
            mvts=8,
            subscores=SubScores(subtask_count=3, skill_clusters=2, dep_density=0.5),
            weights={"subtask_count": 0.4, "skill_clusters": 0.4, "dep_density": 0.2},
            contributions={
                "subtask_count": 0.2,
                "skill_clusters": 0.1,
                "dep_density": 0.1,
            },
            subtasks=["Design", "implement", "test"],
            justification="MVTS=8 from the configured estimator",
            latency_ms=1.0,
        )

        decision_log.record("TCE", "estimate_mvts", result.model_dump(mode="json"), result.justification)
        return result

    monkeypatch.setattr("oasis.eval.runner.estimate_complexity", estimate)

    result = await runner.run_task(task, arm="tce_only", seed=1)

    team = db.get_team_config(result.run_id)
    assert team is not None
    assert team.team_size == team.mvts_proposed == 8
    assert json.loads(str(team.subscores_json))["contributions"]["subtask_count"] == 0.2
    roles = (
        json.loads(team.roles_json)
        if isinstance(team.roles_json, str)
        else team.roles_json
    )
    role_names = [role["role"] for role in roles]
    assert len(set(role_names)) == 8
    decisions = db.get_decisions(result.run_id)
    assert sum(d.decision == "estimate_mvts" for d in decisions) == 1
    assert decisions[0].component == "TCE"
    assert decisions[0].decision == "estimate_mvts"
    assert decisions[0].justification == "MVTS=8 from the configured estimator"


@pytest.mark.asyncio
async def test_matrix_calls_are_concurrent_but_bounded(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    """The matrix semaphore allows parallel provider waits without exceeding its limit."""
    db, runner = runner_env

    class SlowFakeLLM(FakeLLM):
        def __init__(self) -> None:
            super().__init__()
            self._lock = threading.Lock()
            self.pair = threading.Barrier(2, timeout=10)
            self.active_calls = 0
            self.max_active_calls = 0

        def complete(
            self,
            model: str,
            messages: list[dict[str, Any]],
            temperature: float = 0.0,
            tool_schema: list[dict[str, Any]] | None = None,
        ) -> dict[str, Any]:
            with self._lock:
                self.active_calls += 1
                self.max_active_calls = max(self.max_active_calls, self.active_calls)
            try:
                self.pair.wait()
                return super().complete(model, messages, temperature, tool_schema)
            finally:
                with self._lock:
                    self.active_calls -= 1

    fake_llm = SlowFakeLLM()
    runner.fake_llm = fake_llm
    tasks = [
        TaskRecord(
            task_id=f"parallel_{idx}",
            domain="code_generation",
            source="mbpp",
            statement=f"Write function {idx}",
            split="eval",
        )
        for idx in range(4)
    ]
    for task in tasks:
        db.insert_task(task)

    results = await runner.run_matrix(
        tasks=tasks,
        arms=["single_agent"],
        seeds=[1],
        job_id="parallel_job",
        concurrency=2,
    )

    assert all(result.status == "completed" for result in results)
    assert fake_llm.max_active_calls == 2


def test_litellm_backend_normalizes_provider_response(
    monkeypatch: pytest.MonkeyPatch, runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    """Live provider responses are adapted to the gateway accounting shape."""
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2, total_tokens=7),
        model="gpt-4o-mini-2024-07-18",
    )
    def completion(**kwargs: Any) -> Any:
        assert kwargs["num_retries"] == 0
        return response

    provider = SimpleNamespace(completion=completion, completion_cost=lambda *, completion_response: 0.001)
    monkeypatch.setitem(sys.modules, "litellm", provider)

    db, runner = runner_env
    db.insert_task(TaskRecord(task_id="t", domain="code_generation", source="mbpp", statement="hello", split="eval"))
    budget = Budget(max_tokens=10000, max_cost_usd=1, max_wall_seconds=60, max_calls=2)
    db.create_run(RunRecord(
        run_id="r", task_id="t", arm="single_agent", seed=1, framework="langgraph", mode="live",
        status="running", budget_json=budget.model_dump(),
    ))
    for key, value in {
        "OASIS_MODE": "live", "OASIS_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "fake",
        "OASIS_SPEND_CEILING_USD": "250", "OASIS_PER_RUN_MAX_COST_USD": "2",
        "OASIS_LIVE_MAX_OUTPUT_TOKENS": "100", "OASIS_LIVE_MAX_USD_PER_MILLION_TOKENS": "10",
    }.items():
        monkeypatch.setenv(key, value)
    from oasis.rbe.budget import BudgetState
    from oasis.xai.decision_log import InMemorySink

    gateway = Gateway(
        JSONLSink(runner.cache_dir / "stub.jsonl"), _LiteLLMBackend(runner.spend),
        decision_log=DecisionLog("r", InMemorySink()), budget_state=BudgetState(budget), spend=runner.spend,
    )
    result = gateway.call(model="gpt-4o-mini-2024-07-18", messages=[{"role": "user", "content": "hello"}])

    assert result["content"] == "answer"
    assert result["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
    }
    assert result["cost_usd"] == 0.001


def test_replay_backend_uses_prompt_hash_and_reports_cache_miss(tmp_path: Path) -> None:
    """Replay returns recorded responses and makes a cache miss explicit."""
    model = "gpt-4o-mini-2024-07-18"
    messages = [{"role": "user", "content": "hello"}]
    response = {
        "content": "cached answer",
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        "cost_usd": 0.00004,
        "latency_ms": 3.0,
    }
    sink = JSONLSink(tmp_path / "cache.jsonl")
    sink.write(
        prompt_sha=hash_request(model, messages, 0.0, None),
        model=model,
        messages=messages,
        temperature=0.0,
        tool_schema=None,
        response=response,
        tokens_in=2,
        tokens_out=2,
        cost_usd=0.00004,
        latency_ms=3.0,
    )
    backend = _ReplayLLMBackend(sink)

    assert backend.complete(model, messages) == response
    with pytest.raises(ReplayCacheMissError, match="No cached response"):
        backend.complete(model, [{"role": "user", "content": "uncached"}])


@pytest.mark.asyncio
async def test_replay_run_reads_cache_without_overwriting_it(tmp_path: Path) -> None:
    """A replay run reads the live cache and writes its audit log separately."""
    db_file = tmp_path / "replay_test.db"
    apply_migrations(db_file)
    db = Database(db_file)
    cache_dir = tmp_path / "cache"
    task = TaskRecord(
        task_id="task_replay",
        domain="code_generation",
        source="mbpp",
        statement="Write fibonacci function",
        split="eval",
    )
    db.insert_task(task)

    model = "gpt-4o-mini-2024-07-18"
    messages = [
        {
            "role": "system",
            "content": "You are the generalist agent. Work on the task and use prior agent output where helpful.",
        },
        {"role": "user", "content": "Task:\nWrite fibonacci function"},
    ]
    response = {
        "content": "cached fibonacci implementation",
        "model": model,
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "cost_usd": 0.00015,
        "latency_ms": 4.0,
    }
    source_sink = JSONLSink(cache_dir / "replay-job.jsonl")
    source_sink.write(
        prompt_sha=hash_request(model, messages, 0.2, None),
        model=model,
        messages=messages,
        temperature=0.2,
        tool_schema=None,
        response=response,
        tokens_in=10,
        tokens_out=5,
        cost_usd=0.00015,
        latency_ms=4.0,
    )

    runner = BenchmarkRunner(db=db, mode="replay", cache_dir=cache_dir)
    result = await runner.run_task(
        task,
        arm="single_agent",
        seed=1,
        job_id="replay-job",
    )

    assert result.status == "completed"
    assert result.total_calls == 1
    assert source_sink.all_hashes() == [hash_request(model, messages, 0.2, None)]
    stored = db.get_agent_outputs(result.run_id)
    assert len(stored) == 1
    assert stored[0].content == response["content"]
    audit = json.loads((cache_dir / "replay" / "replay-job.jsonl").read_text("utf8"))
    assert stored[0].call_id == audit["call_id"]
    assert stored[0].call_id is not None
    assert db.get_budget_events(result.run_id)[0].call_id == stored[0].call_id
    assert result.replay_session_id == result.run_id


@pytest.mark.asyncio
async def test_replay_cache_miss_is_recorded_as_failed_run(tmp_path: Path) -> None:
    """A missing replay entry is surfaced in persisted run status, not left running."""
    db_file = tmp_path / "replay_miss_test.db"
    apply_migrations(db_file)
    db = Database(db_file)
    task = TaskRecord(
        task_id="task_replay_miss",
        domain="code_generation",
        source="mbpp",
        statement="Write a binary search function",
        split="eval",
    )
    db.insert_task(task)
    runner = BenchmarkRunner(
        db=db,
        mode="replay",
        cache_dir=tmp_path / "empty_cache",
    )

    result = await runner.run_task(
        task,
        arm="single_agent",
        seed=1,
        job_id="missing-job",
    )

    assert result.status == "failed"
    assert result.status_detail is not None
    assert result.status_detail.startswith("cache_miss_in_replay:")


@pytest.mark.asyncio
async def test_tiny_budget_halt_behavior(runner_env: tuple[Database, BenchmarkRunner]) -> None:
    """FR-8: Deliberately tiny budget terminates with status halted_budget without raising."""
    db, runner = runner_env

    task = TaskRecord(task_id="task_tiny", domain="quant_analysis", source="gsm8k", statement="Calculate prime factors", split="eval")
    db.insert_task(task)

    tiny_budget = Budget(max_tokens=10, max_cost_usd=0.00001, max_wall_seconds=1.0, max_calls=1)

    result = await runner.run_task(task, arm="rbe_only", seed=1, budget=tiny_budget)
    assert result.status == "halted_budget"
    assert result.status_detail is not None
    assert "infeasible" in result.status_detail
    assert result.best_output is None
    assert db.get_team_config(result.run_id) is None
    assert not db.get_agent_instances(result.run_id)
    assert not db.get_budget_events(result.run_id)
    assert [row.decision for row in db.get_decisions(result.run_id)] == [
        "reduce_merge", "reduce_merge", "reduce_infeasible",
    ]


@pytest.mark.asyncio
async def test_budget_halt_links_to_refused_call_once(runner_env: tuple[Database, BenchmarkRunner]) -> None:
    db, runner = runner_env
    task = TaskRecord(task_id="halt", domain="quant_analysis", source="gsm8k", statement="Add 1 and 2", split="eval")
    db.insert_task(task)
    budget = Budget(max_tokens=10000, max_cost_usd=1, max_wall_seconds=120, max_calls=1)
    result = await runner.run_task(task, arm="vanilla_fixed", budget=budget)
    assert result.status == "halted_budget"
    history = db.get_decisions(result.run_id)
    assert [row.decision for row in history] == ["admit_allow", "admit_halt", "run_halt"]
    allowed, refused = db.get_budget_events(result.run_id)
    (output,) = db.get_agent_outputs(result.run_id)
    assert output.call_id == allowed.call_id != refused.call_id
    assert result.best_output == {"output_id": output.output_id, "content": output.content}
    assert Database(db.db_path).get_run(result.run_id).best_output == result.best_output
    for row in history[-2:]:
        inputs = json.loads(row.inputs_json)
        assert inputs["call_id"] == refused.call_id
        assert inputs["event_id"] == refused.event_id
        assert row.justification.strip()
    assert json.loads(history[-1].inputs_json)["outputs_count"] == 1


@pytest.mark.asyncio
async def test_queued_identity_checked_before_claim(runner_env: tuple[Database, BenchmarkRunner]) -> None:
    db, runner = runner_env
    task = TaskRecord(task_id="A", domain="code_generation", source="mbpp", statement="Task A", split="eval")
    other = task.model_copy(update={"task_id": "B", "statement": "Task B"})
    db.insert_task(task)
    db.insert_task(other)
    budget = Budget(max_tokens=10000, max_cost_usd=1, max_wall_seconds=120, max_calls=1)
    queued = RunRecord(
        task_id="A", arm="single_agent", seed=1, framework="langgraph", mode="live",
        budget_json=budget.model_dump(),
    )
    db.create_run(queued)
    initial = db.get_run(queued.run_id)
    for override in (
        {"task": other}, {"task": task.model_copy(update={"statement": "Task B"})},
        {"arm": "vanilla_fixed"}, {"seed": 2}, {"framework": "autogen"}, {"job_id": "other"},
        {"budget": budget.model_copy(update={"max_calls": 2})}, {"retry_of_run_id": "other"},
    ):
        params = {"task": task, "arm": "single_agent", "run_id": queued.run_id, **override}
        with pytest.raises(ValueError, match="match"):
            await runner.run_task(**params)
    runner.mode = "replay"
    with pytest.raises(ValueError, match="mode"):
        await runner.run_task(task, arm="single_agent", run_id=queued.run_id)
    runner.mode = "live"
    assert runner.fake_llm is not None and runner.fake_llm.call_count == 0
    assert db.get_run(queued.run_id) == initial
    assert not db.get_agent_instances(queued.run_id)
    assert not db.get_agent_outputs(queued.run_id)
    assert not db.get_decisions(queued.run_id)
    assert not db.get_budget_events(queued.run_id)
    assert not list(runner.cache_dir.glob("*.jsonl"))
    result = await runner.run_task(task, arm="single_agent", run_id=queued.run_id)
    assert result.status == "completed" and result.attempt_id == queued.attempt_id
    assert result.total_calls == 1 and result.task_id == "A"
    assert result.started_at and result.ended_at


@pytest.mark.asyncio
async def test_concurrent_contexts_finalize_once(
    runner_env: tuple[Database, BenchmarkRunner], monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, runner = runner_env
    contexts: list[RunContext] = []
    finalized: list[str] = []
    published: list[str] = []
    execute = runner._execute_run
    finalize = db.finalize_run

    async def observe(context: RunContext) -> RunRecord:
        contexts.append(context)
        return await execute(context)

    def finish(**kwargs: Any) -> bool:
        finalized.append(kwargs["run_id"])
        return finalize(**kwargs)

    def publish(run_id: str, kind: str, payload: dict[str, Any]) -> None:
        if kind == "run_completed":
            assert db.get_run(run_id).status == payload["status"]
            published.append(run_id)

    monkeypatch.setattr(runner, "_execute_run", observe)
    monkeypatch.setattr(db, "finalize_run", finish)
    monkeypatch.setattr("oasis.eval.runner.broadcast_run_event", publish)
    tasks = [TaskRecord(task_id=key, domain="code_generation", source="mbpp", statement=key, split="eval")
             for key in ("A", "B")]
    for task in tasks:
        db.insert_task(task)
    results = await asyncio.gather(*(
        runner.run_task(task, arm="vanilla_fixed", budget=Budget(
            max_tokens=40000, max_cost_usd=1, max_wall_seconds=120, max_calls=limit,
        )) for task, limit in zip(tasks, (1, 5), strict=True)
    ))
    assert [r.status for r in results] == ["halted_budget", "completed"]
    assert [r.total_calls for r in results] == [1, 3]
    ids = sorted(r.run_id for r in results)
    assert sorted(finalized) == sorted(published) == ids
    assert len({r.attempt_id for r in results}) == 2
    first, second = contexts
    for key in ("adapter", "budget_state", "decision_log", "scores", "injections", "memory", "control", "gateway"):
        assert getattr(first, key) is not getattr(second, key)
    for ctx in contexts:
        run_id = ctx.run.run_id
        assert ctx.scores.run_id == ctx.memory.run_id == ctx.injections.run_id == run_id
        assert ctx.decision_log.sealed
        assert not finalize(run_id=run_id, totals={}, compliant_all=False)
        assert not db.update_run_status(run_id, "running")
        assert db.get_run(run_id) in results


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["planning", "build", "teardown"])
async def test_cleanup_on_error(
    runner_env: tuple[Database, BenchmarkRunner], monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    db, runner = runner_env
    task = TaskRecord(task_id="fail", domain="code_generation", source="mbpp", statement="Task", split="eval")
    db.insert_task(task)
    adapter = runner.get_adapter("langgraph")
    monkeypatch.setattr(runner, "get_adapter", lambda framework: adapter)
    calls = []

    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("failure")

    def teardown() -> None:
        calls.append("teardown")
        if failure == "teardown":
            fail()

    monkeypatch.setattr(adapter, "teardown", teardown)
    if failure == "planning":
        monkeypatch.setattr(runner, "prepare_team_roles", fail)
    elif failure == "build":
        monkeypatch.setattr(adapter, "build", fail)
    result = await runner.run_task(task, arm="single_agent")
    assert calls == ["teardown"]
    assert result.status == "failed" and result.ended_at
    assert result.total_calls == int(failure == "teardown")
    assert result.status_detail == (
        "adapter_teardown_error: RuntimeError" if failure == "teardown" else "execution_error: RuntimeError"
    )


@pytest.mark.asyncio
async def test_retry_must_reference_same_finished_condition(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    db, runner = runner_env
    first = TaskRecord(task_id="A", domain="code_generation", source="mbpp", statement="A", split="eval")
    other = first.model_copy(update={"task_id": "B", "statement": "B"})
    db.insert_task(first)
    db.insert_task(other)
    prior = await runner.run_task(first, arm="single_agent")
    with pytest.raises(ValueError, match="task_id"):
        await runner.run_task(other, arm="single_agent", retry_of_run_id=prior.run_id)
    with pytest.raises(ValueError, match="seed"):
        await runner.run_task(first, arm="single_agent", seed=2, retry_of_run_id=prior.run_id)
    assert runner.fake_llm.call_count == 1
    assert db.list_runs() == [prior]
    retry = await runner.run_task(first, arm="single_agent", retry_of_run_id=prior.run_id)
    assert retry.retry_of_run_id == prior.run_id
    assert retry.status == "completed" and retry.attempt_id != prior.attempt_id
    assert db.get_run(prior.run_id) == prior


@pytest.mark.asyncio
async def test_stale_api_worker_cannot_fail_claimed_attempt(
    runner_env: tuple[Database, BenchmarkRunner], monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, _ = runner_env
    monkeypatch.setenv("OASIS_DB_PATH", str(db.db_path))
    task = TaskRecord(task_id="A", domain="code_generation", source="mbpp", statement="A", split="eval")
    db.insert_task(task)
    request = RunCreateRequest(
        task_id="A", arm="single_agent",
        budget={"max_tokens": 10000, "max_cost_usd": 1, "max_wall_seconds": 120, "max_calls": 5},
    )
    db.create_run(RunRecord(
        run_id="claimed", task_id="A", arm=request.arm, seed=request.seed, framework=request.framework,
        mode=request.mode, budget_json=request.budget.model_dump(),
    ))

    async def lose_claim(*args: Any, **kwargs: Any) -> None:
        assert db.update_run_status("claimed", "running")
        raise ValueError("Another worker won the claim")

    monkeypatch.setattr(BenchmarkRunner, "run_task", lose_claim)
    await _execute_single_run("claimed", request)
    active = db.get_run("claimed")
    assert active.status == "running" and active.ended_at is None
    assert db.finalize_run("claimed", totals={"calls": 1}, compliant_all=True)
    assert db.get_run("claimed").total_calls == 1


@pytest.mark.asyncio
async def test_backend_is_bound_before_planning(
    runner_env: tuple[Database, BenchmarkRunner], monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, runner = runner_env
    task = TaskRecord(task_id="A", domain="code_generation", source="mbpp", statement="A", split="eval")
    db.insert_task(task)
    runner.mode = "replay"
    runner.fake_llm = None
    prepare = runner.prepare_team_roles
    replacement = FakeLLM()

    def change_runner(*args: Any, **kwargs: Any) -> Any:
        runner.mode = "live"
        runner.fake_llm = replacement
        return prepare(*args, **kwargs)

    monkeypatch.setattr(runner, "prepare_team_roles", change_runner)
    result = await runner.run_task(task, arm="single_agent")
    assert result.mode == "replay"
    assert result.status == "failed" and result.status_detail.startswith("cache_miss_in_replay")
    assert replacement.call_count == 0


@pytest.mark.asyncio
async def test_supervision_and_productive_calls_reconcile(
    runner_env: tuple[Database, BenchmarkRunner], monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, runner = runner_env
    task = TaskRecord(task_id="mixed", domain="code_generation", source="mbpp", statement="Task", split="eval")
    db.insert_task(task)
    budget = Budget(max_tokens=40000, max_cost_usd=1, max_wall_seconds=120, max_calls=4)
    model = "gpt-4o-mini-2024-07-18"
    original = runner._run_turns

    async def supervise(context: RunContext, gw: Gateway, *args: Any) -> None:
        assert gw is context.gateway
        await original(context, gw, *args)
        output = db.get_agent_outputs(context.run.run_id)[0]
        for operation in ("planning", "judge", "handoff", "judge"):
            gw.call_supervision(
                operation, model=model, messages=[{"role": "user", "content": operation}],
                trigger_id=output.output_id, agent_id=output.agent_id,
            )

    monkeypatch.setattr(runner, "_run_turns", supervise)
    result = await runner.run_task(task, arm="single_agent", budget=budget)
    assert result.status == "halted_budget"
    events = db.get_budget_events(result.run_id)
    decisions = [json.loads(row.inputs_json) for row in db.get_decisions(result.run_id)
                 if row.decision.startswith("admit_")]
    raw = [json.loads(line) for line in (runner.cache_dir / "runs.jsonl").read_text("utf8").splitlines()]
    assert [event.action for event in events] == ["allow", "allow", "allow", "allow", "halt"]
    assert [row["event_id"] for row in decisions] == [e.event_id for e in events]
    assert [row["call_id"] for row in decisions] == [e.call_id for e in events]
    assert [row["call_id"] for row in raw] == [e.call_id for e in events[:-1]]
    assert len({e.call_id for e in events}) == 5
    assert result.total_calls == runner.fake_llm.call_count == len(raw) == 4
    (output,) = db.get_agent_outputs(result.run_id)
    assert raw[0]["call_id"] == output.call_id and raw[0]["purpose"] == "productive"
    assert output.cost_usd == raw[0]["cost_usd"]
    assert [row["operation"] for row in raw[1:]] == ["planning", "judge", "handoff"]
    assert all(row["purpose"] == "supervision" and row["trigger_id"] == output.output_id for row in raw[1:])
    assert result.supervision_tokens == sum(row["tokens_in"] + row["tokens_out"] for row in raw[1:])
    assert result.supervision_cost_usd == pytest.approx(sum(row["cost_usd"] for row in raw[1:]))
    assert result.total_tokens == result.supervision_tokens + output.tokens_in + output.tokens_out
    assert result.total_cost_usd == pytest.approx(result.supervision_cost_usd + output.cost_usd)


@pytest.mark.asyncio
@pytest.mark.parametrize("scored", [True, False])
async def test_halt_selects_scored_answer_or_latest_turn(
    runner_env: tuple[Database, BenchmarkRunner], monkeypatch: pytest.MonkeyPatch, scored: bool,
) -> None:
    from oasis.api.routes_runs import get_run

    db, runner = runner_env
    task = TaskRecord(task_id="best", domain="quant_analysis", source="gsm8k", statement="Add 1 and 2", split="eval")
    db.insert_task(task)
    insert = db.insert_agent_output

    def save(output: Any) -> None:
        insert(output)
        if scored:
            db.insert_score(ScoreRecord(output_id=output.output_id, layer="l1_embed", composite=1 / output.step))

    monkeypatch.setattr(db, "insert_agent_output", save)
    budget = Budget(max_tokens=10000, max_cost_usd=1, max_wall_seconds=120, max_calls=2)
    result = await runner.run_task(task, arm="vanilla_fixed", budget=budget)
    assert result.status == "halted_budget"
    first, second = db.get_agent_outputs(result.run_id)
    selected = first if scored else second
    assert result.best_output == {"output_id": selected.output_id, "content": selected.content}
    assert json.loads(db.get_decisions(result.run_id)[-1].inputs_json)["best_output_id"] == selected.output_id
    monkeypatch.setattr("oasis.api.routes_runs.Database", lambda: Database(db.db_path))
    assert get_run(result.run_id).best_output == result.best_output


@pytest.mark.asyncio
async def test_memory_miss_persists_real_sizing_before_reduction(
    runner_env: tuple[Database, BenchmarkRunner],
) -> None:
    db, runner = runner_env
    task = TaskRecord(
        task_id="cold-sizing", domain="support_triage", source="authored", split="eval",
        statement="1. Classify the outage.\n2. Check the SLA deadline.\n3. Notify on-call engineering.\n4. Publish a customer update.",
    )
    db.insert_task(task)
    assert db.list_config_memory() == []
    budget = Budget(max_tokens=40000, max_cost_usd=1, max_wall_seconds=120, max_calls=20)
    result = await runner.run_task(task, arm="tce_rbe", use_memory=True, budget=budget)
    assert result.status == "completed"
    saved = Database(db.db_path)
    history = saved.get_decisions(result.run_id)
    assert [(row.component, row.decision) for row in history[:2]] == [
        ("CM", "retrieve_miss"), ("TCE", "estimate_mvts"),
    ]
    assert all(row.run_id == result.run_id for row in history)
    miss, sizing = (json.loads(str(row.inputs_json)) for row in history[:2])
    assert miss["store_size"] == miss["candidate_count"] == 0
    assert miss["embed_model"] == sizing["embed_model"]
    assert sum(row.decision == "estimate_mvts" for row in history) == 1
    team = saved.get_team_config(result.run_id)
    assert team is not None and team.origin == "estimator" and team.memory_mem_id is None
    assert team.mvts_proposed == sizing["mvts"] > team.team_size
    assert len(saved.get_agent_instances(result.run_id)) == team.team_size
    assert history[2].decision == "reduce_merge"
    stored = Estimate.model_validate_json(str(team.subscores_json))
    assert stored.mvts == team.mvts_proposed
    assert stored.subscores.model_dump() == sizing["subscores"]
    assert stored.contributions.model_dump() == sizing["contributions"]
    assert stored.weights == sizing["weights"]
    assert all(value > 0 for value in sizing["contributions"].values())
    assert sum(sizing["contributions"].values()) == pytest.approx(sizing["composite_score"])
    assert json.loads(str(result.manifest_json))["use_memory"] is True
    with pytest.raises(ValueError, match="use_memory"):
        await runner.run_task(task, arm="tce_rbe", retry_of_run_id=result.run_id, budget=budget)
    assert saved.list_runs() == [result]
